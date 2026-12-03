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
  type DctlCompileStats,
  type DctlCompileTimings,
  type DctlDiagnostic,
  type DctlEntryKind,
  type UniformLayout,
} from '@primera/dctl-wgsl';
import {
  Rgba32FloatTexturePool,
  type PooledTexture,
} from '../gpu/texturePool.ts';
import {
  encodeCubeLut,
  generateIdentityLatticeRgba,
  packCubeLutVec4,
  parseCubeLut,
  type ParsedCubeLut,
} from '../io/cube.ts';
import type { DecodedImage } from '../io/types.ts';
import {
  topologicalSortGraph,
  type DctlNode,
  type DisplayTransformNode,
  type GraphDocument,
  type GraphNode,
  type Lut3dNode,
  type LutInterpolationMode,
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

/**
 * WGSL compute shader for 1D and 3D `.cube` LUT evaluation in `rgba32float`
 * with exact 6-tetrahedra (Resolve/OCIO) and trilinear interpolation.
 * Uses a `read`-only storage buffer so it works cleanly on 100% of WebGPU devices
 * without requiring `float32-filterable` or hitting 3D texture dimension limits on 1D LUTs.
 */
const LUT_COMPUTE_WGSL = `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba32float, write>;

struct LutUniforms {
  width: i32,
  height: i32,
  lut_size: i32,
  kind: i32,        // 0 = 3D, 1 = 1D
  interp_mode: i32, // 0 = tetrahedral, 1 = trilinear
  intensity: f32,
  _pad0: i32,
  _pad1: i32,
  domain_min: vec4<f32>,
  domain_max: vec4<f32>,
}
@group(0) @binding(2) var<uniform> params: LutUniforms;
@group(0) @binding(3) var<storage, read> lut_data: array<vec4<f32>>;

fn load_lut3d(r: i32, g: i32, b: i32, size: i32) -> vec3<f32> {
  let idx = (b * size + g) * size + r;
  return lut_data[idx].rgb;
}

fn eval_lut1d(u: vec3<f32>, size: i32) -> vec3<f32> {
  let max_i = size - 1;
  let max_f = f32(max_i);

  let sr = u.x * max_f;
  let r0 = min(max_i, i32(floor(sr)));
  let r1 = min(max_i, r0 + 1);
  let out_r = mix(lut_data[r0].x, lut_data[r1].x, sr - f32(r0));

  let sg = u.y * max_f;
  let g0 = min(max_i, i32(floor(sg)));
  let g1 = min(max_i, g0 + 1);
  let out_g = mix(lut_data[g0].y, lut_data[g1].y, sg - f32(g0));

  let sb = u.z * max_f;
  let b0 = min(max_i, i32(floor(sb)));
  let b1 = min(max_i, b0 + 1);
  let out_b = mix(lut_data[b0].z, lut_data[b1].z, sb - f32(b0));

  return vec3<f32>(out_r, out_g, out_b);
}

fn eval_lut3d_tetrahedral(u: vec3<f32>, size: i32) -> vec3<f32> {
  let max_i = size - 1;
  let s = u * f32(max_i);
  let p0 = min(vec3<i32>(floor(s)), vec3<i32>(max_i));
  let p1 = min(p0 + vec3<i32>(1), vec3<i32>(max_i));
  let f = s - vec3<f32>(p0);

  let c000 = load_lut3d(p0.x, p0.y, p0.z, size);
  let c111 = load_lut3d(p1.x, p1.y, p1.z, size);

  if (f.x >= f.y) {
    if (f.y >= f.z) {
      let c100 = load_lut3d(p1.x, p0.y, p0.z, size);
      let c110 = load_lut3d(p1.x, p1.y, p0.z, size);
      return (1.0 - f.x) * c000 + (f.x - f.y) * c100 + (f.y - f.z) * c110 + f.z * c111;
    } else if (f.x >= f.z) {
      let c100 = load_lut3d(p1.x, p0.y, p0.z, size);
      let c101 = load_lut3d(p1.x, p0.y, p1.z, size);
      return (1.0 - f.x) * c000 + (f.x - f.z) * c100 + (f.z - f.y) * c101 + f.y * c111;
    } else {
      let c001 = load_lut3d(p0.x, p0.y, p1.z, size);
      let c101 = load_lut3d(p1.x, p0.y, p1.z, size);
      return (1.0 - f.z) * c000 + (f.z - f.x) * c001 + (f.x - f.y) * c101 + f.y * c111;
    }
  } else {
    if (f.x >= f.z) {
      let c010 = load_lut3d(p0.x, p1.y, p0.z, size);
      let c110 = load_lut3d(p1.x, p1.y, p0.z, size);
      return (1.0 - f.y) * c000 + (f.y - f.x) * c010 + (f.x - f.z) * c110 + f.z * c111;
    } else if (f.y >= f.z) {
      let c010 = load_lut3d(p0.x, p1.y, p0.z, size);
      let c011 = load_lut3d(p0.x, p1.y, p1.z, size);
      return (1.0 - f.y) * c000 + (f.y - f.z) * c010 + (f.z - f.x) * c011 + f.x * c111;
    } else {
      let c001 = load_lut3d(p0.x, p0.y, p1.z, size);
      let c011 = load_lut3d(p0.x, p1.y, p1.z, size);
      return (1.0 - f.z) * c000 + (f.z - f.y) * c001 + (f.y - f.x) * c011 + f.x * c111;
    }
  }
}

fn eval_lut3d_trilinear(u: vec3<f32>, size: i32) -> vec3<f32> {
  let max_i = size - 1;
  let s = u * f32(max_i);
  let p0 = min(vec3<i32>(floor(s)), vec3<i32>(max_i));
  let p1 = min(p0 + vec3<i32>(1), vec3<i32>(max_i));
  let f = s - vec3<f32>(p0);

  let c00 = mix(load_lut3d(p0.x, p0.y, p0.z, size), load_lut3d(p1.x, p0.y, p0.z, size), f.x);
  let c10 = mix(load_lut3d(p0.x, p1.y, p0.z, size), load_lut3d(p1.x, p1.y, p0.z, size), f.x);
  let c01 = mix(load_lut3d(p0.x, p0.y, p1.z, size), load_lut3d(p1.x, p0.y, p1.z, size), f.x);
  let c11 = mix(load_lut3d(p0.x, p1.y, p1.z, size), load_lut3d(p1.x, p1.y, p1.z, size), f.x);
  return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= params.width || y >= params.height) {
    return;
  }
  let px = textureLoad(src_tex, vec2<i32>(x, y), 0);
  let span = max(params.domain_max.xyz - params.domain_min.xyz, vec3<f32>(1e-7));
  let u = clamp((px.rgb - params.domain_min.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));

  var lut_rgb: vec3<f32>;
  if (params.kind == 1) {
    lut_rgb = eval_lut1d(u, params.lut_size);
  } else if (params.interp_mode == 1) {
    lut_rgb = eval_lut3d_trilinear(u, params.lut_size);
  } else {
    lut_rgb = eval_lut3d_tetrahedral(u, params.lut_size);
  }

  let blended = mix(px.rgb, lut_rgb, clamp(params.intensity, 0.0, 1.0));
  textureStore(dst_tex, vec2<i32>(x, y), vec4<f32>(blended, px.w));
}
`.trim();

function packLutUniforms(
  width: number,
  height: number,
  lut: ParsedCubeLut,
  interpolation: LutInterpolationMode,
  intensity: number,
  target?: ArrayBuffer,
): ArrayBuffer {
  const buf = target ?? new ArrayBuffer(64);
  const view = new DataView(buf);
  view.setInt32(0, Math.trunc(width), true);
  view.setInt32(4, Math.trunc(height), true);
  view.setInt32(8, Math.trunc(lut.size), true);
  view.setInt32(12, lut.kind === '1d' ? 1 : 0, true);
  view.setInt32(16, interpolation === 'trilinear' ? 1 : 0, true);
  view.setFloat32(20, intensity, true);
  view.setInt32(24, 0, true);
  view.setInt32(28, 0, true);
  view.setFloat32(32, lut.domainMin[0], true);
  view.setFloat32(36, lut.domainMin[1], true);
  view.setFloat32(40, lut.domainMin[2], true);
  view.setFloat32(44, 0, true);
  view.setFloat32(48, lut.domainMax[0], true);
  view.setFloat32(52, lut.domainMax[1], true);
  view.setFloat32(56, lut.domainMax[2], true);
  view.setFloat32(60, 0, true);
  return buf;
}

interface CompiledCubeLut {
  sourceHash: string;
  parsed: ParsedCubeLut | null;
  buffer: GPUBuffer | null;
  errors: DctlDiagnostic[];
}

export interface LutNodeMeta {
  title: string;
  kind: '3d' | '1d';
  size: number;
  domainMin: readonly [number, number, number];
  domainMax: readonly [number, number, number];
}

export interface BakeCubeLutOptions {
  /** Cube lattice dimension per axis: 17, 33 (standard), or 65 (mastering) */
  size: 17 | 33 | 65;
  /** Input color space represented by the `[0, 1]^3` LUT lattice */
  inputSpace: WorkingSpaceId;
  /**
   * When `false`, bakes a Creative Look LUT (`inputSpace -> inputSpace`, pre-DRT).
   * When `true`, bakes a Display/Show LUT including the DisplayTransform (OpenDRT + TRC).
   */
  includeDisplayTransform: boolean;
  /** Optional title written into the `.cube` `TITLE "..."` header */
  title?: string;
}

export interface BakeCubeLutResult {
  cubeText: string;
  size: number;
  inputSpace: WorkingSpaceId;
  includeDisplayTransform: boolean;
  /** True when an active spatial `__TEXTURE__` DCTL (e.g. PrimeraSkin) was encountered during bake */
  hasSpatialWarning: boolean;
}

/**
 * WGSL compute shader for zero-full-readback GPU pixel health analysis:
 * counts NaN, ±Inf, negative (<0), >1.0 pixels, and computes exact frame-wide
 * finite min/max RGB via IEEE-754 order-preserving uint32 atomics into a 48-byte buffer.
 */
const HEALTH_COMPUTE_WGSL = `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> stats: array<atomic<u32>, 12>;

struct HealthUniforms {
  width: u32,
  height: u32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(2) var<uniform> u: HealthUniforms;

fn is_nan_f32(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

fn is_inf_f32(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) == 0x7f800000u;
}

fn f32_to_ordered_u32(v: f32) -> u32 {
  let b = bitcast<u32>(v);
  if ((b & 0x80000000u) != 0u) {
    return ~b;
  }
  return b ^ 0x80000000u;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u.width || gid.y >= u.height) {
    return;
  }
  let px = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;

  let nan_px = is_nan_f32(px.r) || is_nan_f32(px.g) || is_nan_f32(px.b);
  let inf_px = is_inf_f32(px.r) || is_inf_f32(px.g) || is_inf_f32(px.b);

  if (nan_px) {
    atomicAdd(&stats[0], 1u);
    return;
  }
  if (inf_px) {
    atomicAdd(&stats[1], 1u);
    return;
  }

  if (px.r < -1e-6 || px.g < -1e-6 || px.b < -1e-6) {
    atomicAdd(&stats[2], 1u);
  }
  if (px.r > 1.000001 || px.g > 1.000001 || px.b > 1.000001) {
    atomicAdd(&stats[3], 1u);
  }

  let or_u = f32_to_ordered_u32(px.r);
  let og_u = f32_to_ordered_u32(px.g);
  let ob_u = f32_to_ordered_u32(px.b);

  atomicMin(&stats[4], or_u);
  atomicMin(&stats[5], og_u);
  atomicMin(&stats[6], ob_u);
  atomicMax(&stats[7], or_u);
  atomicMax(&stats[8], og_u);
  atomicMax(&stats[9], ob_u);
  atomicAdd(&stats[10], 1u);
}
`.trim();

const healthF32Scratch = new Float32Array(1);
const healthU32Scratch = new Uint32Array(healthF32Scratch.buffer);

function orderedU32ToF32(u: number): number {
  const bits = (u & 0x80000000) !== 0 ? (u ^ 0x80000000) >>> 0 : (~u) >>> 0;
  healthU32Scratch[0] = bits;
  return healthF32Scratch[0]!;
}

export interface TextureHealthStats {
  totalPixels: number;
  validPixels: number;
  nanCount: number;
  infCount: number;
  negCount: number;
  aboveOneCount: number;
  minRgb: readonly [number, number, number];
  maxRgb: readonly [number, number, number];
}

export interface DctlNodeDebugInfo {
  nodeId: string;
  label: string;
  ok: boolean;
  entryKind: DctlEntryKind;
  source: string;
  preprocessedCode: string;
  wgsl: string;
  uniformLayout: UniformLayout;
  diagnostics: DctlDiagnostic[];
  timings: DctlCompileTimings;
  stats: DctlCompileStats;
  /** Packed uniform field hex representations (4-byte LE uint32 per uniform slot) */
  packedUniformHex: string[];
}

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
  /** Direct raw output of the active DCTL grading node (before any downstream LUT clamping) */
  dctlOutputTexture: PooledTexture;
  /** Working space of `dctlOutputTexture` */
  dctlOutputSpace: WorkingSpaceId;
  /** Log-space working texture right after the active grading chain (for probing) */
  gradingSpaceTexture: PooledTexture;
  /** Active working space of `gradingSpaceTexture` */
  gradingSpaceName: WorkingSpaceId;
  /** Active display canvas colorSpace derived from OpenDRT Display Encoding Preset */
  canvasColorSpace: PredefinedColorSpace;
  /** Recommended PNG color profile metadata for export */
  exportProfile: 'srgb' | 'display-p3' | 'none';
  width: number;
  height: number;
  /** Per-node compiler/shader diagnostics */
  diagnosticsByNode: Record<string, DctlDiagnostic[]>;
  /** Full developer compiler telemetry for every DCTL node in the graph */
  dctlDebugByNode: Record<string, DctlNodeDebugInfo>;
  /** Parsed metadata for active `.cube` LUT nodes */
  lutMetaByNode: Record<string, LutNodeMeta>;
  /** Number of GPU passes actually dispatched (for dirty-subtree verification) */
  dispatchedPasses: number;
}

export interface PixelProbeResult {
  x: number;
  y: number;
  sceneLinear: readonly [number, number, number];
  gradingSpace: readonly [number, number, number];
  gradingSpaceName: WorkingSpaceId;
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
  private readonly lutBindGroupLayout: GPUBindGroupLayout;
  private readonly healthBindGroupLayout: GPUBindGroupLayout;
  private readonly idtPipeline: GPUComputePipeline;
  private readonly spacePipeline: GPUComputePipeline;
  private readonly trcPipeline: GPUComputePipeline;
  private readonly lutPipeline: GPUComputePipeline;
  private readonly healthPipeline: GPUComputePipeline;
  private readonly healthBuffer: GPUBuffer;
  private readonly healthReadbackBuffer: GPUBuffer;
  private readonly healthUbo: GPUBuffer;

  private readonly programCache = new Map<string, CompiledDctlProgram>();
  private readonly lutCache = new Map<string, CompiledCubeLut>();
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

    this.lutBindGroupLayout = device.createBindGroupLayout({
      label: 'primera-lut-bgl',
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
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage' },
        },
      ],
    });

    this.lutPipeline = device.createComputePipeline({
      label: 'primera-lut3d-pipeline',
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.lutBindGroupLayout],
      }),
      compute: {
        module: device.createShaderModule({
          label: 'primera-lut3d',
          code: LUT_COMPUTE_WGSL,
        }),
        entryPoint: 'main',
      },
    });

    this.healthBindGroupLayout = device.createBindGroupLayout({
      label: 'primera-health-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
      ],
    });

    this.healthPipeline = device.createComputePipeline({
      label: 'primera-health-pipeline',
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.healthBindGroupLayout],
      }),
      compute: {
        module: device.createShaderModule({
          label: 'primera-health',
          code: HEALTH_COMPUTE_WGSL,
        }),
        entryPoint: 'main',
      },
    });

    this.healthBuffer = device.createBuffer({
      label: 'primera-health-stats',
      size: 48,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    this.healthReadbackBuffer = device.createBuffer({
      label: 'primera-health-readback',
      size: 48,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    this.healthUbo = device.createBuffer({
      label: 'primera-health-ubo',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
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
          stage: 'wgsl',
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

  /**
   * Parse and upload a `.cube` 1D/3D LUT into a cached GPU storage buffer.
   */
  public ensureCubeLut(cubeText: string, label = 'lut'): CompiledCubeLut {
    const sourceHash = hashString(cubeText);
    const cached = this.lutCache.get(sourceHash);
    if (cached) return cached;

    try {
      const parsed = parseCubeLut(cubeText, label);
      const packed = packCubeLutVec4(parsed);
      const buffer = this.device.createBuffer({
        label: `primera-lut-${label}-${parsed.size}`,
        size: packed.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(
        buffer,
        0,
        packed.buffer as ArrayBuffer,
        packed.byteOffset,
        packed.byteLength,
      );
      const entry: CompiledCubeLut = {
        sourceHash,
        parsed,
        buffer,
        errors: [],
      };
      this.lutCache.set(sourceHash, entry);
      return entry;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const entry: CompiledCubeLut = {
        sourceHash,
        parsed: null,
        buffer: null,
        errors: [{ severity: 'error', line: 1, column: 1, message: `[.cube] ${msg}` }],
      };
      this.lutCache.set(sourceHash, entry);
      return entry;
    }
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

  private dispatchLutPass(
    encoder: GPUCommandEncoder,
    srcView: GPUTextureView,
    dstView: GPUTextureView,
    uniformBuffer: GPUBuffer,
    lutBuffer: GPUBuffer,
    width: number,
    height: number,
  ): void {
    const bindGroup = this.device.createBindGroup({
      layout: this.lutBindGroupLayout,
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: dstView },
        { binding: 2, resource: { buffer: uniformBuffer } },
        { binding: 3, resource: { buffer: lutBuffer } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.lutPipeline);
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
    const dctlDebugByNode: Record<string, DctlNodeDebugInfo> = {};
    const lutMetaByNode: Record<string, LutNodeMeta> = {};

    // Pre-compile any DCTL programs and parse/upload `.cube` LUTs before recording commands
    const programs = new Map<string, CompiledDctlProgram>();
    const luts = new Map<string, CompiledCubeLut>();
    for (const node of ordered) {
      if (node.type === 'dctl' || (node.type === 'display_transform' && node.drtKind === 'dctl')) {
        const prog = await this.ensureDctlProgram(node.source, node.label);
        programs.set(node.id, prog);
        if (prog.shaderErrors.length > 0) {
          diagnosticsByNode[node.id] = prog.shaderErrors;
        }
        const effectiveParams =
          node.type === 'display_transform'
            ? { ...node.params, ...getOpenDrtInputSync(doc.workingSpace) }
            : node.params;
        const packed = prog.compileResult.packUniforms(effectiveParams, width, height);
        const dv = new DataView(packed);
        const packedUniformHex: string[] = [];
        for (const f of prog.compileResult.uniformLayout.fields) {
          const u32 = dv.getUint32(f.offsetBytes, true);
          packedUniformHex.push(`0x${u32.toString(16).padStart(8, '0')}`);
        }
        dctlDebugByNode[node.id] = {
          nodeId: node.id,
          label: node.label,
          ok: prog.compileResult.ok && prog.pipeline !== null,
          entryKind: prog.compileResult.entryKind,
          source: node.source,
          preprocessedCode: prog.compileResult.preprocessedCode,
          wgsl: prog.compileResult.wgsl,
          uniformLayout: prog.compileResult.uniformLayout,
          diagnostics: prog.shaderErrors,
          timings: prog.compileResult.timings,
          stats: prog.compileResult.stats,
          packedUniformHex,
        };
      } else if (node.type === 'lut3d' && node.cubeText) {
        const compiled = this.ensureCubeLut(node.cubeText, node.fileName ?? node.label);
        luts.set(node.id, compiled);
        if (compiled.errors.length > 0) {
          diagnosticsByNode[node.id] = compiled.errors;
        }
        if (compiled.parsed) {
          lutMetaByNode[node.id] = {
            title: compiled.parsed.title,
            kind: compiled.parsed.kind,
            size: compiled.parsed.size,
            domainMin: compiled.parsed.domainMin,
            domainMax: compiled.parsed.domainMax,
          };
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
    let dctlDirectOutput: { texture: PooledTexture; space: WorkingSpaceId; key: string } | null = null;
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
        dctlDirectOutput = outEntry;
        gradingSpaceOutput = outEntry;
      } else if (node.type === 'lut3d') {
        const lutNode = node as Lut3dNode;
        const upstream = findUpstream(lutNode.id);
        if (!upstream) continue;

        if (lutNode.bypass || !lutNode.cubeText || lutNode.intensity <= 0) {
          nodeOutputs.set(lutNode.id, upstream);
          gradingSpaceOutput = upstream;
          continue;
        }

        const compiled = luts.get(lutNode.id);
        if (!compiled || !compiled.parsed || !compiled.buffer) {
          nodeOutputs.set(lutNode.id, upstream);
          continue;
        }

        const framedInput = runSpaceConvert(
          `${lutNode.id}_frame_in`,
          upstream,
          lutNode.workingSpace,
        );

        const cacheKey = `lut:${framedInput.key}:${compiled.sourceHash}:${lutNode.interpolation}:${lutNode.intensity}`;
        const cached = this.nodeCache.get(lutNode.id);
        let outTex: PooledTexture;
        if (cached && cached.cacheKey === cacheKey) {
          outTex = cached.texture;
        } else {
          const ubo = this.getOrCreateUniformBuffer(lutNode.id, 64);
          packLutUniforms(
            width,
            height,
            compiled.parsed,
            lutNode.interpolation,
            lutNode.intensity,
            ubo.staging,
          );
          this.device.queue.writeBuffer(ubo.buffer, 0, ubo.staging, 0, 64);

          outTex = this.pool.acquire(width, height, TEX_USAGE_IO);
          this.dispatchLutPass(
            encoder,
            framedInput.texture.view,
            outTex.view,
            ubo.buffer,
            compiled.buffer,
            width,
            height,
          );
          dispatchedPasses++;

          this.setCache(lutNode.id, cacheKey, lutNode.workingSpace, outTex);
          this.pool.release(outTex);
        }

        const outEntry = { texture: outTex, space: lutNode.workingSpace, key: cacheKey };
        nodeOutputs.set(lutNode.id, outEntry);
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
      dctlOutputTexture: dctlDirectOutput?.texture ?? gradingSpaceOutput?.texture ?? fallback,
      dctlOutputSpace: dctlDirectOutput?.space ?? gradingSpaceOutput?.space ?? doc.workingSpace,
      gradingSpaceTexture: gradingSpaceOutput?.texture ?? fallback,
      gradingSpaceName: gradingSpaceOutput?.space ?? doc.workingSpace,
      canvasColorSpace: finalDisplayOutput?.canvasColorSpace ?? 'srgb',
      exportProfile: finalDisplayOutput?.exportProfile ?? 'srgb',
      width,
      height,
      diagnosticsByNode,
      dctlDebugByNode,
      lutMetaByNode,
      dispatchedPasses,
    };
  }

  /**
   * Bake the active grading DAG into a standard Adobe / DaVinci Resolve 3D `.cube` LUT
   * by evaluating an isolated `(size * size) x size` identity lattice on the GPU in `rgba32float`.
   * Leaves the active still image, texture pool, and node caches completely untouched.
   */
  public async bakeCubeLut(
    doc: GraphDocument,
    options: BakeCubeLutOptions,
  ): Promise<BakeCubeLutResult> {
    const { size, inputSpace, includeDisplayTransform, title } = options;
    const lattice = generateIdentityLatticeRgba(size);
    const { width, height } = lattice;
    const ordered = topologicalSortGraph(doc);

    // Pre-compile active DCTL programs and upload any active LUTs
    const programs = new Map<string, CompiledDctlProgram>();
    const luts = new Map<string, CompiledCubeLut>();
    let hasSpatialWarning = false;

    for (const node of ordered) {
      if (node.type === 'dctl' && !node.bypass) {
        const prog = await this.ensureDctlProgram(node.source, node.label);
        programs.set(node.id, prog);
        if (prog.compileResult.entryKind === 'texture') {
          hasSpatialWarning = true;
        }
      } else if (
        node.type === 'display_transform' &&
        includeDisplayTransform &&
        !node.bypass &&
        node.drtKind === 'dctl'
      ) {
        const prog = await this.ensureDctlProgram(node.source, node.label);
        programs.set(node.id, prog);
      } else if (node.type === 'lut3d' && !node.bypass && node.cubeText && node.intensity > 0) {
        luts.set(node.id, this.ensureCubeLut(node.cubeText, node.fileName ?? node.label));
      }
    }

    const tempTextures: GPUTexture[] = [];
    const tempBuffers: GPUBuffer[] = [];

    const makeTempTex = (extraUsage: GPUTextureUsageFlags = 0): { texture: GPUTexture; view: GPUTextureView } => {
      const texture = this.device.createTexture({
        label: `primera-bake-lut-${tempTextures.length}`,
        size: { width, height, depthOrArrayLayers: 1 },
        format: 'rgba32float',
        usage: TEX_USAGE_IO | extraUsage,
      });
      tempTextures.push(texture);
      return { texture, view: texture.createView() };
    };

    const makeTempUbo = (bytes: ArrayBuffer): GPUBuffer => {
      const aligned = Math.max(16, Math.ceil(bytes.byteLength / 16) * 16);
      const buffer = this.device.createBuffer({
        label: `primera-bake-ubo-${tempBuffers.length}`,
        size: aligned,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      tempBuffers.push(buffer);
      this.device.queue.writeBuffer(buffer, 0, bytes, 0, bytes.byteLength);
      return buffer;
    };

    try {
      const initTex = makeTempTex(GPUTextureUsage.COPY_DST);
      this.device.queue.writeTexture(
        { texture: initTex.texture },
        lattice.data.buffer as ArrayBuffer,
        {
          offset: lattice.data.byteOffset,
          bytesPerRow: width * 16,
          rowsPerImage: height,
        },
        { width, height, depthOrArrayLayers: 1 },
      );

      const encoder = this.device.createCommandEncoder({ label: 'primera-bake-cube-lut' });

      const dispatchShared = (
        pipeline: GPUComputePipeline,
        srcView: GPUTextureView,
        dstView: GPUTextureView,
        ubo: GPUBuffer,
      ) => {
        const bg = this.device.createBindGroup({
          layout: this.sharedBindGroupLayout,
          entries: [
            { binding: 0, resource: srcView },
            { binding: 1, resource: dstView },
            { binding: 2, resource: { buffer: ubo } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));
        pass.end();
      };

      let currentTex = initTex;
      let currentSpace: WorkingSpaceId = inputSpace;

      const convertSpace = (targetSpace: WorkingSpaceId) => {
        if (currentSpace === targetSpace) return;
        const ubo = makeTempUbo(packWorkingSpaceUniforms(currentSpace, targetSpace, width, height));
        const nextTex = makeTempTex();
        dispatchShared(this.spacePipeline, currentTex.view, nextTex.view, ubo);
        currentTex = nextTex;
        currentSpace = targetSpace;
      };

      for (const node of ordered) {
        if (node.type === 'source') {
          continue;
        } else if (node.type === 'dctl') {
          if (node.bypass) continue;
          const prog = programs.get(node.id);
          if (!prog || !prog.pipeline) continue;

          convertSpace(node.workingSpace);
          const uboBytes = prog.compileResult.packUniforms(node.params, width, height);
          const ubo = makeTempUbo(uboBytes);
          const nextTex = makeTempTex();
          dispatchShared(prog.pipeline, currentTex.view, nextTex.view, ubo);
          currentTex = nextTex;
        } else if (node.type === 'lut3d') {
          if (node.bypass || !node.cubeText || node.intensity <= 0) continue;
          const compiled = luts.get(node.id);
          if (!compiled || !compiled.parsed || !compiled.buffer) continue;

          convertSpace(node.workingSpace);
          const uboBytes = packLutUniforms(
            width,
            height,
            compiled.parsed,
            node.interpolation,
            node.intensity,
          );
          const ubo = makeTempUbo(uboBytes);
          const nextTex = makeTempTex();
          this.dispatchLutPass(
            encoder,
            currentTex.view,
            nextTex.view,
            ubo,
            compiled.buffer,
            width,
            height,
          );
          currentTex = nextTex;
        } else if (node.type === 'display_transform') {
          if (!includeDisplayTransform || node.bypass) continue;
          const prog = programs.get(node.id);
          if (!prog || !prog.pipeline) continue;

          convertSpace(doc.workingSpace);
          const sync = getOpenDrtInputSync(currentSpace);
          const mergedParams: Record<string, number> = {
            ...node.params,
            in_gamut: sync.in_gamut,
            in_oetf: sync.in_oetf,
          };
          const drtUbo = makeTempUbo(
            prog.compileResult.packUniforms(mergedParams, width, height),
          );
          const drtTex = makeTempTex();
          dispatchShared(prog.pipeline, currentTex.view, drtTex.view, drtUbo);
          currentTex = drtTex;

          const displayPresetIdx = Math.trunc(node.params['display_encoding_preset'] ?? 1);
          const displayMeta = getOpenDrtDisplayMeta(displayPresetIdx);
          if (node.trcMode === 'colorsync_srgb' && displayMeta.openDrtPowerGamma !== null) {
            const trcBytes = new ArrayBuffer(16);
            const trcView = new DataView(trcBytes);
            trcView.setInt32(0, width, true);
            trcView.setInt32(4, height, true);
            trcView.setFloat32(8, displayMeta.openDrtPowerGamma, true);
            trcView.setInt32(12, 0, true);
            const trcUbo = makeTempUbo(trcBytes);
            const trcTex = makeTempTex();
            dispatchShared(this.trcPipeline, currentTex.view, trcTex.view, trcUbo);
            currentTex = trcTex;
          }
        }
      }

      if (!includeDisplayTransform) {
        convertSpace(inputSpace);
      }

      // Copy baked lattice texture back to CPU
      const rawRowBytes = width * 16;
      const alignedRowBytes = Math.ceil(rawRowBytes / 256) * 256;
      const readBuffer = this.device.createBuffer({
        label: 'primera-bake-lut-readback',
        size: alignedRowBytes * height,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      tempBuffers.push(readBuffer);

      encoder.copyTextureToBuffer(
        { texture: currentTex.texture },
        { buffer: readBuffer, bytesPerRow: alignedRowBytes, rowsPerImage: height },
        { width, height, depthOrArrayLayers: 1 },
      );
      this.device.queue.submit([encoder.finish()]);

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

      const cubeText = encodeCubeLut({
        title: title ?? `Primera Web (${inputSpace})`,
        size,
        data: out,
        channels: 4,
      });

      return {
        cubeText,
        size,
        inputSpace,
        includeDisplayTransform,
        hasSpatialWarning,
      };
    } finally {
      for (const tex of tempTextures) {
        tex.destroy();
      }
      for (const buf of tempBuffers) {
        buf.destroy();
      }
    }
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
   * Run a fast GPU compute pass to count NaN, ±Inf, negative (<0), and >1.0 pixels
   * plus exact finite min/max RGB across the entire `rgba32float` texture (48-byte readback).
   */
  public async analyzeTextureHealth(
    texture: PooledTexture,
  ): Promise<TextureHealthStats> {
    const initData = new Uint32Array([
      0, 0, 0, 0,
      0xffffffff, 0xffffffff, 0xffffffff,
      0x00000000, 0x00000000, 0x00000000,
      0, 0,
    ]);
    this.device.queue.writeBuffer(this.healthBuffer, 0, initData);

    const uboData = new Uint32Array([texture.width, texture.height, 0, 0]);
    this.device.queue.writeBuffer(this.healthUbo, 0, uboData);

    const bg = this.device.createBindGroup({
      layout: this.healthBindGroupLayout,
      entries: [
        { binding: 0, resource: texture.view },
        { binding: 1, resource: { buffer: this.healthBuffer } },
        { binding: 2, resource: { buffer: this.healthUbo } },
      ],
    });

    const enc = this.device.createCommandEncoder({ label: 'primera-health-check' });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.healthPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(
      Math.ceil(texture.width / 16),
      Math.ceil(texture.height / 16),
    );
    pass.end();
    enc.copyBufferToBuffer(this.healthBuffer, 0, this.healthReadbackBuffer, 0, 48);
    this.device.queue.submit([enc.finish()]);

    await this.healthReadbackBuffer.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(this.healthReadbackBuffer.getMappedRange()).slice();
    this.healthReadbackBuffer.unmap();

    const validPixels = out[10]!;
    const hasValid = validPixels > 0;
    return {
      totalPixels: texture.width * texture.height,
      validPixels,
      nanCount: out[0]!,
      infCount: out[1]!,
      negCount: out[2]!,
      aboveOneCount: out[3]!,
      minRgb: hasValid
        ? [orderedU32ToF32(out[4]!), orderedU32ToF32(out[5]!), orderedU32ToF32(out[6]!)]
        : [0, 0, 0],
      maxRgb: hasValid
        ? [orderedU32ToF32(out[7]!), orderedU32ToF32(out[8]!), orderedU32ToF32(out[9]!)]
        : [0, 0, 0],
    };
  }

  /**
   * Read a single pixel (1x1 copy) from scene-linear, DCTL grading-space, and display textures
   * for cursor hover readouts and DCTL developer pipeline tracing.
   */
  public async probePixel(
    x: number,
    y: number,
    sceneLinearTex: PooledTexture,
    displayTex: PooledTexture,
    gradingSpaceTex: PooledTexture = sceneLinearTex,
    gradingSpaceName: WorkingSpaceId = 'acescct',
  ): Promise<PixelProbeResult> {
    const cx = Math.max(0, Math.min(sceneLinearTex.width - 1, Math.floor(x)));
    const cy = Math.max(0, Math.min(sceneLinearTex.height - 1, Math.floor(y)));

    const readBuf = this.device.createBuffer({
      size: 768, // 256 bytes per 1x1 copy (WebGPU alignment) * 3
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
    enc.copyTextureToBuffer(
      { texture: gradingSpaceTex.texture, origin: { x: cx, y: cy, z: 0 } },
      { buffer: readBuf, offset: 512, bytesPerRow: 256, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    this.device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const range = readBuf.getMappedRange();
    const lin = new Float32Array(range, 0, 4);
    const disp = new Float32Array(range, 256, 4);
    const grd = new Float32Array(range, 512, 4);
    const res: PixelProbeResult = {
      x: cx,
      y: cy,
      sceneLinear: [lin[0]!, lin[1]!, lin[2]!],
      gradingSpace: [grd[0]!, grd[1]!, grd[2]!],
      gradingSpaceName,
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
    for (const lut of this.lutCache.values()) {
      lut.buffer?.destroy();
    }
    this.lutCache.clear();
    this.healthBuffer.destroy();
    this.healthReadbackBuffer.destroy();
    this.healthUbo.destroy();
    this.pool.destroyAll();
  }
}

export type { DisplayTrcMode };
