import {
  getOpenDrtDisplayMeta,
  getOpenDrtInputSync,
  IDT_COMPUTE_WGSL,
  packIdtUniforms,
  packWorkingSpaceUniforms,
  WORKING_SPACE_COMPUTE_WGSL,
  type DisplayTrcMode,
  type WorkingSpaceId,
} from '@primera/color';
import {
  compileDctl,
  type DctlCompileResult,
  type DctlDiagnostic,
} from '@primera/dctl-wgsl';
import {
  Rgba32FloatTexturePool,
  type PooledTexture,
} from '../gpu/texturePool.ts';
import type { DecodedImage } from '../io/types.ts';
import {
  topologicalSortGraph,
  type DctlNode,
  type DisplayTransformNode,
  type GraphDocument,
  type GraphNode,
  type SourceNode,
} from './types.ts';

const TEX_USAGE_IO: GPUTextureUsageFlags =
  GPUTextureUsage.TEXTURE_BINDING |
  GPUTextureUsage.STORAGE_BINDING |
  GPUTextureUsage.COPY_SRC;

const DISPLAY_TRC_COMPUTE_WGSL = `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba32float, write>;

struct TrcUniforms {
  width: i32,
  height: i32,
  open_drt_gamma: f32,
  _pad: i32,
}
@group(0) @binding(2) var<uniform> params: TrcUniforms;

fn linear_to_srgb_ch(x: f32) -> f32 {
  let c = clamp(x, 0.0, 1.0);
  if (c <= 0.0031308) {
    return c * 12.92;
  }
  return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= params.width || y >= params.height) {
    return;
  }
  let px = textureLoad(src_tex, vec2<i32>(x, y), 0);
  let lin = vec3<f32>(
    pow(clamp(px.x, 0.0, 1.0), params.open_drt_gamma),
    pow(clamp(px.y, 0.0, 1.0), params.open_drt_gamma),
    pow(clamp(px.z, 0.0, 1.0), params.open_drt_gamma),
  );
  let enc = vec3<f32>(
    linear_to_srgb_ch(lin.x),
    linear_to_srgb_ch(lin.y),
    linear_to_srgb_ch(lin.z),
  );
  textureStore(dst_tex, vec2<i32>(x, y), vec4<f32>(enc, px.w));
}
`.trim();

interface CompiledDctlProgram {
  sourceHash: string;
  compileResult: DctlCompileResult;
  pipeline: GPUComputePipeline | null;
  bindGroupLayout: GPUBindGroupLayout | null;
  shaderErrors: DctlDiagnostic[];
}

interface NodeCacheEntry {
  cacheKey: string;
  space: WorkingSpaceId;
  texture: PooledTexture;
}

export interface ExecutionResult {
  /** Final display-ready rgba32float texture (post-OpenDRT + optional ColorSync TRC) */
  displayTexture: PooledTexture;
  /** Optional ungraded display texture (source -> IDT -> OpenDRT) for A/B split wipe */
  ungradedDisplayTexture: PooledTexture | null;
  /** Scene-referred pre-DRT texture (linear ACEScg or DWG Linear) for probing & 32f export */
  sceneLinearTexture: PooledTexture;
  /** Log-space working texture right after the active grading node (for probing) */
  gradingSpaceTexture: PooledTexture;
  /** Active display canvas colorSpace derived from OpenDRT Display Encoding Preset */
  canvasColorSpace: PredefinedColorSpace;
  /** Recommended PNG color profile metadata for export */
  exportProfile: 'srgb' | 'display-p3' | 'none';
  width: number;
  height: number;
  /** Per-node compiler/shader diagnostics */
  diagnosticsByNode: Record<string, DctlDiagnostic[]>;
  /** Number of GPU passes actually dispatched (for dirty-subtree verification) */
  dispatchedPasses: number;
}

export interface PixelProbeResult {
  x: number;
  y: number;
  sceneLinear: readonly [number, number, number];
  displayRgb: readonly [number, number, number];
}

function hashString(str: string): string {
  // Fast FNV-1a 64-bit-like dual 32-bit hash
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch ^ (i & 0xff);
    h2 = Math.imul(h2, 0x01000193);
  }
  return `${(h1 >>> 0).toString(16)}_${(h2 >>> 0).toString(16)}_${str.length}`;
}

function stableParamsKey(params: Record<string, number>): string {
  const keys = Object.keys(params).sort();
  let s = '';
  for (const k of keys) {
    s += `${k}=${params[k]};`;
  }
  return s;
}

/**
 * WebGPU `rgba32float` DAG executor with dirty-subtree caching, reference-counted
 * texture pooling, automatic working-space framing, and OpenDRT picture formation.
 */
export class DagExecutor {
  public readonly device: GPUDevice;
  public readonly pool: Rgba32FloatTexturePool;

  private readonly sharedBindGroupLayout: GPUBindGroupLayout;
  private readonly idtPipeline: GPUComputePipeline;
  private readonly spacePipeline: GPUComputePipeline;
  private readonly trcPipeline: GPUComputePipeline;

  private readonly programCache = new Map<string, CompiledDctlProgram>();
  private readonly nodeCache = new Map<string, NodeCacheEntry>();
  private readonly nodeUniformBuffers = new Map<string, { buffer: GPUBuffer; staging: ArrayBuffer }>();

  private sourceTexture: PooledTexture | null = null;
  private sourceVersion = 0;
  private sourceWidth = 0;
  private sourceHeight = 0;

  constructor(device: GPUDevice) {
    this.device = device;
    this.pool = new Rgba32FloatTexturePool(device);

    this.sharedBindGroupLayout = device.createBindGroupLayout({
      label: 'primera-compute-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba32float',
            viewDimension: '2d',
          },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const sharedLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.sharedBindGroupLayout],
    });

    this.idtPipeline = device.createComputePipeline({
      label: 'primera-idt-pipeline',
      layout: sharedLayout,
      compute: {
        module: device.createShaderModule({ label: 'primera-idt', code: IDT_COMPUTE_WGSL }),
        entryPoint: 'main',
      },
    });

    this.spacePipeline = device.createComputePipeline({
      label: 'primera-working-space-pipeline',
      layout: sharedLayout,
      compute: {
        module: device.createShaderModule({
          label: 'primera-working-space',
          code: WORKING_SPACE_COMPUTE_WGSL,
        }),
        entryPoint: 'main',
      },
    });

    this.trcPipeline = device.createComputePipeline({
      label: 'primera-display-trc-pipeline',
      layout: sharedLayout,
      compute: {
        module: device.createShaderModule({
          label: 'primera-display-trc',
          code: DISPLAY_TRC_COMPUTE_WGSL,
        }),
        entryPoint: 'main',
      },
    });
  }

  /**
   * Upload a decoded high-bit-depth still image directly into a `rgba32float` GPU texture.
   */
  public uploadSourceImage(image: DecodedImage): void {
    const prev = this.sourceTexture;
    this.clearNodeCache();

    const usage =
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.COPY_SRC;

    const tex = this.pool.acquire(image.width, image.height, usage);
    this.device.queue.writeTexture(
      { texture: tex.texture },
      image.data.buffer as ArrayBuffer,
      {
        offset: image.data.byteOffset,
        bytesPerRow: image.width * 16,
        rowsPerImage: image.height,
      },
      { width: image.width, height: image.height, depthOrArrayLayers: 1 },
    );

    if (prev) {
      this.pool.release(prev);
    }
    this.pool.pruneOtherDimensions(image.width, image.height);

    this.sourceTexture = tex;
    this.sourceWidth = image.width;
    this.sourceHeight = image.height;
    this.sourceVersion++;
  }

  public hasSourceImage(): boolean {
    return this.sourceTexture !== null;
  }

  public getSourceDimensions(): { width: number; height: number } {
    return { width: this.sourceWidth, height: this.sourceHeight };
  }

  /**
   * Compile and cache a DCTL program + WebGPU compute pipeline, collecting both
   * DCTL compiler diagnostics and real WebGPU shader validation messages.
   */
  public async ensureDctlProgram(
    source: string,
    label = 'dctl',
  ): Promise<CompiledDctlProgram> {
    const sourceHash = hashString(source);
    const cached = this.programCache.get(sourceHash);
    if (cached) return cached;

    const compileResult = compileDctl(source);
    if (!compileResult.ok) {
      const entry: CompiledDctlProgram = {
        sourceHash,
        compileResult,
        pipeline: null,
        bindGroupLayout: null,
        shaderErrors: compileResult.diagnostics,
      };
      this.programCache.set(sourceHash, entry);
      return entry;
    }

    const module = this.device.createShaderModule({
      label: `primera-dctl-${label}`,
      code: compileResult.wgsl,
    });

    const info = await module.getCompilationInfo();
    const shaderErrors: DctlDiagnostic[] = [];
    for (const msg of info.messages) {
      if (msg.type === 'error' || msg.type === 'warning') {
        shaderErrors.push({
          severity: msg.type,
          line: msg.lineNum,
          column: msg.linePos,
          message: `[WGSL] ${msg.message}`,
        });
      }
    }

    const hasWgslError = shaderErrors.some((d) => d.severity === 'error');
    if (hasWgslError) {
      const entry: CompiledDctlProgram = {
        sourceHash,
        compileResult,
        pipeline: null,
        bindGroupLayout: null,
        shaderErrors: [...compileResult.diagnostics, ...shaderErrors],
      };
      this.programCache.set(sourceHash, entry);
      return entry;
    }

    const pipelineLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.sharedBindGroupLayout],
    });
    const pipeline = await this.device.createComputePipelineAsync({
      label: `primera-dctl-pipe-${label}`,
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });

    const entry: CompiledDctlProgram = {
      sourceHash,
      compileResult,
      pipeline,
      bindGroupLayout: this.sharedBindGroupLayout,
      shaderErrors: [...compileResult.diagnostics, ...shaderErrors],
    };
    this.programCache.set(sourceHash, entry);
    return entry;
  }

  private getOrCreateUniformBuffer(
    slotKey: string,
    byteSize: number,
  ): { buffer: GPUBuffer; staging: ArrayBuffer } {
    const existing = this.nodeUniformBuffers.get(slotKey);
    if (existing && existing.staging.byteLength >= byteSize) {
      return existing;
    }
    if (existing) {
      existing.buffer.destroy();
    }
    const aligned = Math.max(16, Math.ceil(byteSize / 16) * 16);
    const buffer = this.device.createBuffer({
      label: `primera-ubo-${slotKey}`,
      size: aligned,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const entry = { buffer, staging: new ArrayBuffer(aligned) };
    this.nodeUniformBuffers.set(slotKey, entry);
    return entry;
  }

  private dispatchPass(
    encoder: GPUCommandEncoder,
    pipeline: GPUComputePipeline,
    srcTex: PooledTexture,
    dstTex: PooledTexture,
    uniformBuffer: GPUBuffer,
    width: number,
    height: number,
  ): void {
    const bindGroup = this.device.createBindGroup({
      layout: this.sharedBindGroupLayout,
      entries: [
        { binding: 0, resource: srcTex.view },
        { binding: 1, resource: dstTex.view },
        { binding: 2, resource: { buffer: uniformBuffer } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));
    pass.end();
  }

  private setCache(
    cacheSlot: string,
    cacheKey: string,
    space: WorkingSpaceId,
    texture: PooledTexture,
  ): void {
    const prev = this.nodeCache.get(cacheSlot);
    if (prev && prev.texture.id !== texture.id) {
      this.pool.release(prev.texture);
    }
    if (!prev || prev.texture.id !== texture.id) {
      this.pool.retain(texture);
    }
    this.nodeCache.set(cacheSlot, { cacheKey, space, texture });
  }

  public clearNodeCache(): void {
    for (const entry of this.nodeCache.values()) {
      this.pool.release(entry.texture);
    }
    this.nodeCache.clear();
  }

  /**
   * Execute the grading DAG on the GPU with dirty-subtree caching.
   * All intermediate `rgba32float` textures are managed via the ref-counted pool.
   */
  public async execute(
    doc: GraphDocument,
    options: { includeUngradedComparison?: boolean } = {},
  ): Promise<ExecutionResult> {
    if (!this.sourceTexture) {
      throw new Error('No source image uploaded to DagExecutor');
    }

    const width = this.sourceWidth;
    const height = this.sourceHeight;
    const ordered = topologicalSortGraph(doc);
    const diagnosticsByNode: Record<string, DctlDiagnostic[]> = {};

    // Pre-compile any DCTL programs needed before recording commands
    const programs = new Map<string, CompiledDctlProgram>();
    for (const node of ordered) {
      if (node.type === 'dctl' || (node.type === 'display_transform' && node.drtKind === 'dctl')) {
        const prog = await this.ensureDctlProgram(node.source, node.label);
        programs.set(node.id, prog);
        if (prog.shaderErrors.length > 0) {
          diagnosticsByNode[node.id] = prog.shaderErrors;
        }
      }
    }

    const encoder = this.device.createCommandEncoder({ label: 'primera-dag-exec' });
    let dispatchedPasses = 0;

    // Track per-node output (borrowed reference held by cache or source)
    const nodeOutputs = new Map<string, { texture: PooledTexture; space: WorkingSpaceId; key: string }>();

    const findUpstream = (nodeId: string): { texture: PooledTexture; space: WorkingSpaceId; key: string } | null => {
      const edge = doc.edges.find((e) => e.target === nodeId);
      if (!edge) return null;
      return nodeOutputs.get(edge.source) ?? null;
    };

    const runSpaceConvert = (
      slotId: string,
      input: { texture: PooledTexture; space: WorkingSpaceId; key: string },
      targetSpace: WorkingSpaceId,
    ): { texture: PooledTexture; space: WorkingSpaceId; key: string } => {
      if (input.space === targetSpace) return input;
      const cacheKey = `space:${input.key}:${input.space}->${targetSpace}`;
      const cached = this.nodeCache.get(slotId);
      if (cached && cached.cacheKey === cacheKey) {
        return { texture: cached.texture, space: cached.space, key: cacheKey };
      }

      const ubo = this.getOrCreateUniformBuffer(slotId, 64);
      const data = packWorkingSpaceUniforms(input.space, targetSpace, width, height);
      this.device.queue.writeBuffer(ubo.buffer, 0, data);

      const outTex = this.pool.acquire(width, height, TEX_USAGE_IO);
      this.dispatchPass(encoder, this.spacePipeline, input.texture, outTex, ubo.buffer, width, height);
      dispatchedPasses++;

      this.setCache(slotId, cacheKey, targetSpace, outTex);
      // Cache now retains `outTex`, release local acquire handle
      this.pool.release(outTex);
      return { texture: outTex, space: targetSpace, key: cacheKey };
    };

    const runOpenDrtAndTrc = (
      slotPrefix: string,
      node: DisplayTransformNode,
      input: { texture: PooledTexture; space: WorkingSpaceId; key: string },
    ): { texture: PooledTexture; key: string; canvasColorSpace: PredefinedColorSpace; exportProfile: 'srgb' | 'display-p3' | 'none' } => {
      const displayPresetIdx = Math.trunc(node.params['display_encoding_preset'] ?? 1);
      const displayMeta = getOpenDrtDisplayMeta(displayPresetIdx);

      if (node.bypass) {
        return {
          texture: input.texture,
          key: `${input.key}:bypass`,
          canvasColorSpace: 'srgb',
          exportProfile: 'srgb',
        };
      }

      const prog = programs.get(node.id);
      if (!prog || !prog.pipeline) {
        return {
          texture: input.texture,
          key: `${input.key}:compile_err`,
          canvasColorSpace: displayMeta.canvasColorSpace,
          exportProfile: displayMeta.exportProfile,
        };
      }

      // Sync OpenDRT's in_gamut and in_oetf directly to the incoming scene-referred working space
      const sync = getOpenDrtInputSync(input.space);
      const mergedParams: Record<string, number> = {
        ...node.params,
        in_gamut: sync.in_gamut,
        in_oetf: sync.in_oetf,
      };

      const drtSlot = `${slotPrefix}_drt`;
      const drtKey = `drt:${input.key}:${prog.sourceHash}:${stableParamsKey(mergedParams)}`;
      let drtTex: PooledTexture;
      const drtCached = this.nodeCache.get(drtSlot);
      if (drtCached && drtCached.cacheKey === drtKey) {
        drtTex = drtCached.texture;
      } else {
        const ubo = this.getOrCreateUniformBuffer(
          drtSlot,
          prog.compileResult.uniformLayout.byteSize,
        );
        prog.compileResult.packUniforms(mergedParams, width, height, ubo.staging);
        this.device.queue.writeBuffer(
          ubo.buffer,
          0,
          ubo.staging,
          0,
          prog.compileResult.uniformLayout.byteSize,
        );

        drtTex = this.pool.acquire(width, height, TEX_USAGE_IO);
        this.dispatchPass(encoder, prog.pipeline, input.texture, drtTex, ubo.buffer, width, height);
        dispatchedPasses++;

        this.setCache(drtSlot, drtKey, input.space, drtTex);
        this.pool.release(drtTex);
      }

      // Optional ColorSync piece-wise sRGB TRC remap (default for sRGB Display / Display P3 / Rec.1886)
      const shouldRemapTrc =
        node.trcMode === 'colorsync_srgb' && displayMeta.openDrtPowerGamma !== null;
      if (!shouldRemapTrc) {
        return {
          texture: drtTex,
          key: drtKey,
          canvasColorSpace: displayMeta.canvasColorSpace,
          exportProfile: displayMeta.exportProfile,
        };
      }

      const trcSlot = `${slotPrefix}_trc`;
      const trcKey = `trc:${drtKey}:${displayMeta.openDrtPowerGamma}`;
      const trcCached = this.nodeCache.get(trcSlot);
      if (trcCached && trcCached.cacheKey === trcKey) {
        return {
          texture: trcCached.texture,
          key: trcKey,
          canvasColorSpace: displayMeta.canvasColorSpace,
          exportProfile: displayMeta.exportProfile,
        };
      }

      const trcUbo = this.getOrCreateUniformBuffer(trcSlot, 16);
      const view = new DataView(trcUbo.staging);
      view.setInt32(0, width, true);
      view.setInt32(4, height, true);
      view.setFloat32(8, displayMeta.openDrtPowerGamma!, true);
      view.setInt32(12, 0, true);
      this.device.queue.writeBuffer(trcUbo.buffer, 0, trcUbo.staging, 0, 16);

      const trcTex = this.pool.acquire(width, height, TEX_USAGE_IO);
      this.dispatchPass(encoder, this.trcPipeline, drtTex, trcTex, trcUbo.buffer, width, height);
      dispatchedPasses++;

      this.setCache(trcSlot, trcKey, input.space, trcTex);
      this.pool.release(trcTex);
      return {
        texture: trcTex,
        key: trcKey,
        canvasColorSpace: displayMeta.canvasColorSpace,
        exportProfile: displayMeta.exportProfile,
      };
    };

    let idtOutput: { texture: PooledTexture; space: WorkingSpaceId; key: string } | null = null;
    let sceneLinearOutput: { texture: PooledTexture; space: WorkingSpaceId; key: string } | null = null;
    let gradingSpaceOutput: { texture: PooledTexture; space: WorkingSpaceId; key: string } | null = null;
    let finalDisplayOutput: {
      texture: PooledTexture;
      canvasColorSpace: PredefinedColorSpace;
      exportProfile: 'srgb' | 'display-p3' | 'none';
    } | null = null;
    let displayNode: DisplayTransformNode | null = null;

    for (const node of ordered) {
      if (node.type === 'source') {
        const srcNode = node as SourceNode;
        const cacheKey = `idt:src${this.sourceVersion}:${srcNode.idt}:${doc.workingSpace}`;
        const cached = this.nodeCache.get(srcNode.id);
        let outTex: PooledTexture;
        if (cached && cached.cacheKey === cacheKey) {
          outTex = cached.texture;
        } else {
          const ubo = this.getOrCreateUniformBuffer(srcNode.id, 64);
          const data = packIdtUniforms(srcNode.idt, width, height, doc.workingSpace);
          this.device.queue.writeBuffer(ubo.buffer, 0, data);

          outTex = this.pool.acquire(width, height, TEX_USAGE_IO);
          this.dispatchPass(
            encoder,
            this.idtPipeline,
            this.sourceTexture,
            outTex,
            ubo.buffer,
            width,
            height,
          );
          dispatchedPasses++;

          this.setCache(srcNode.id, cacheKey, doc.workingSpace, outTex);
          this.pool.release(outTex);
        }
        const entry = { texture: outTex, space: doc.workingSpace, key: cacheKey };
        nodeOutputs.set(srcNode.id, entry);
        idtOutput = entry;
        sceneLinearOutput = entry;
        gradingSpaceOutput = entry;
      } else if (node.type === 'dctl') {
        const dctlNode = node as DctlNode;
        const upstream = findUpstream(dctlNode.id);
        if (!upstream) continue;

        if (dctlNode.bypass) {
          nodeOutputs.set(dctlNode.id, upstream);
          gradingSpaceOutput = upstream;
          continue;
        }

        const prog = programs.get(dctlNode.id);
        if (!prog || !prog.pipeline) {
          nodeOutputs.set(dctlNode.id, upstream);
          continue;
        }

        // Automatic working-space framing (e.g., ACEScg -> ACEScct)
        const framedInput = runSpaceConvert(
          `${dctlNode.id}_frame_in`,
          upstream,
          dctlNode.workingSpace,
        );

        const cacheKey = `dctl:${framedInput.key}:${prog.sourceHash}:${stableParamsKey(dctlNode.params)}`;
        const cached = this.nodeCache.get(dctlNode.id);
        let outTex: PooledTexture;
        if (cached && cached.cacheKey === cacheKey) {
          outTex = cached.texture;
        } else {
          const ubo = this.getOrCreateUniformBuffer(
            dctlNode.id,
            prog.compileResult.uniformLayout.byteSize,
          );
          prog.compileResult.packUniforms(dctlNode.params, width, height, ubo.staging);
          this.device.queue.writeBuffer(
            ubo.buffer,
            0,
            ubo.staging,
            0,
            prog.compileResult.uniformLayout.byteSize,
          );

          outTex = this.pool.acquire(width, height, TEX_USAGE_IO);
          this.dispatchPass(
            encoder,
            prog.pipeline,
            framedInput.texture,
            outTex,
            ubo.buffer,
            width,
            height,
          );
          dispatchedPasses++;

          this.setCache(dctlNode.id, cacheKey, dctlNode.workingSpace, outTex);
          this.pool.release(outTex);
        }

        const outEntry = { texture: outTex, space: dctlNode.workingSpace, key: cacheKey };
        nodeOutputs.set(dctlNode.id, outEntry);
        gradingSpaceOutput = outEntry;
      } else if (node.type === 'display_transform') {
        displayNode = node as DisplayTransformNode;
        const upstream = findUpstream(displayNode.id);
        if (!upstream) continue;

        // Frame back to linear working space before DRT so scene-referred linear export/probe is always clean
        const linearEntry = runSpaceConvert(
          `${displayNode.id}_frame_lin`,
          upstream,
          doc.workingSpace,
        );
        sceneLinearOutput = linearEntry;

        const out = runOpenDrtAndTrc(displayNode.id, displayNode, linearEntry);
        nodeOutputs.set(displayNode.id, {
          texture: out.texture,
          space: linearEntry.space,
          key: out.key,
        });
        finalDisplayOutput = out;
      }
    }

    // Optional ungraded display render for A/B split wipe
    let ungradedDisplayTexture: PooledTexture | null = null;
    if (options.includeUngradedComparison && displayNode && idtOutput) {
      const ungraded = runOpenDrtAndTrc(
        `${displayNode.id}_ab_ungraded`,
        displayNode,
        idtOutput,
      );
      ungradedDisplayTexture = ungraded.texture;
    }

    this.device.queue.submit([encoder.finish()]);

    const fallback = idtOutput?.texture ?? this.sourceTexture;
    return {
      displayTexture: finalDisplayOutput?.texture ?? fallback,
      ungradedDisplayTexture,
      sceneLinearTexture: sceneLinearOutput?.texture ?? fallback,
      gradingSpaceTexture: gradingSpaceOutput?.texture ?? fallback,
      canvasColorSpace: finalDisplayOutput?.canvasColorSpace ?? 'srgb',
      exportProfile: finalDisplayOutput?.exportProfile ?? 'srgb',
      width,
      height,
      diagnosticsByNode,
      dispatchedPasses,
    };
  }

  /**
   * Read back a full-resolution `rgba32float` texture to CPU `Float32Array` RGBA
   * (used for 16-bit PNG / 16b & 32f TIFF exports and GPU parity tests).
   */
  public async readbackTexture(
    texture: PooledTexture,
    spaceConvertTo?: { from: WorkingSpaceId; to: WorkingSpaceId },
  ): Promise<Float32Array> {
    let target = texture;
    let tempTex: PooledTexture | null = null;

    if (spaceConvertTo && spaceConvertTo.from !== spaceConvertTo.to) {
      const ubo = this.getOrCreateUniformBuffer('__export_space', 64);
      const data = packWorkingSpaceUniforms(
        spaceConvertTo.from,
        spaceConvertTo.to,
        texture.width,
        texture.height,
      );
      this.device.queue.writeBuffer(ubo.buffer, 0, data);

      tempTex = this.pool.acquire(texture.width, texture.height, TEX_USAGE_IO);
      const convEnc = this.device.createCommandEncoder({ label: 'primera-export-space' });
      this.dispatchPass(
        convEnc,
        this.spacePipeline,
        texture,
        tempTex,
        ubo.buffer,
        texture.width,
        texture.height,
      );
      this.device.queue.submit([convEnc.finish()]);
      target = tempTex;
    }

    const { width, height } = target;
    const rawRowBytes = width * 16;
    const alignedRowBytes = Math.ceil(rawRowBytes / 256) * 256;
    const totalBytes = alignedRowBytes * height;

    const readBuffer = this.device.createBuffer({
      label: 'primera-readback',
      size: totalBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const enc = this.device.createCommandEncoder({ label: 'primera-readback-copy' });
    enc.copyTextureToBuffer(
      { texture: target.texture },
      { buffer: readBuffer, bytesPerRow: alignedRowBytes, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    this.device.queue.submit([enc.finish()]);

    await readBuffer.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(readBuffer.getMappedRange());
    const out = new Float32Array(width * height * 4);

    for (let y = 0; y < height; y++) {
      const rowSlice = new Float32Array(
        mapped.buffer,
        mapped.byteOffset + y * alignedRowBytes,
        width * 4,
      );
      out.set(rowSlice, y * width * 4);
    }

    readBuffer.unmap();
    readBuffer.destroy();
    if (tempTex) {
      this.pool.release(tempTex);
    }
    return out;
  }

  /**
   * Read a single pixel (1x1 copy) from both scene-linear and display textures
   * for cursor hover readouts.
   */
  public async probePixel(
    x: number,
    y: number,
    sceneLinearTex: PooledTexture,
    displayTex: PooledTexture,
  ): Promise<PixelProbeResult> {
    const cx = Math.max(0, Math.min(sceneLinearTex.width - 1, Math.floor(x)));
    const cy = Math.max(0, Math.min(sceneLinearTex.height - 1, Math.floor(y)));

    const readBuf = this.device.createBuffer({
      size: 512, // 256 bytes per 1x1 copy (WebGPU alignment) * 2
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const enc = this.device.createCommandEncoder({ label: 'primera-probe' });
    enc.copyTextureToBuffer(
      { texture: sceneLinearTex.texture, origin: { x: cx, y: cy, z: 0 } },
      { buffer: readBuf, offset: 0, bytesPerRow: 256, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    enc.copyTextureToBuffer(
      { texture: displayTex.texture, origin: { x: cx, y: cy, z: 0 } },
      { buffer: readBuf, offset: 256, bytesPerRow: 256, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    this.device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const range = readBuf.getMappedRange();
    const lin = new Float32Array(range, 0, 4);
    const disp = new Float32Array(range, 256, 4);
    const res: PixelProbeResult = {
      x: cx,
      y: cy,
      sceneLinear: [lin[0]!, lin[1]!, lin[2]!],
      displayRgb: [disp[0]!, disp[1]!, disp[2]!],
    };
    readBuf.unmap();
    readBuf.destroy();
    return res;
  }

  public destroy(): void {
    this.clearNodeCache();
    if (this.sourceTexture) {
      this.pool.release(this.sourceTexture);
      this.sourceTexture = null;
    }
    for (const u of this.nodeUniformBuffers.values()) {
      u.buffer.destroy();
    }
    this.nodeUniformBuffers.clear();
    this.pool.destroyAll();
  }
}

export type { DisplayTrcMode };
