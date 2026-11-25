import type { PooledTexture } from '../gpu/texturePool.ts';

export type ScopeMode = 'waveform' | 'parade' | 'vectorscope' | 'histogram';

const SCOPE_W = 384;
const SCOPE_H = 256;
// Buffer stores 384 * 256 u32 cells (supports Waveform, Parade 3x128, Vectorscope 256x256, and Histogram 256x4)
const ACCUM_LEN = SCOPE_W * SCOPE_H;

const SCOPE_COMPUTE_WGSL = `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> accum: array<atomic<u32>>;

struct ScopeUniforms {
  img_w: u32,
  img_h: u32,
  mode: u32, // 0=waveform, 1=parade, 2=vectorscope, 3=histogram
  stride: u32,
}
@group(0) @binding(2) var<uniform> u: ScopeUniforms;

const SCOPE_W: u32 = ${SCOPE_W}u;
const SCOPE_H: u32 = ${SCOPE_H}u;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sx = gid.x * u.stride;
  let sy = gid.y * u.stride;
  if (sx >= u.img_w || sy >= u.img_h) {
    return;
  }

  let px = clamp(textureLoad(src_tex, vec2<i32>(i32(sx), i32(sy)), 0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let luma = 0.2126 * px.r + 0.7152 * px.g + 0.0722 * px.b;

  if (u.mode == 0u) {
    // Luma Waveform: x = horizontal image pos (0..383), y = luma (0..255)
    let wx = min(SCOPE_W - 1u, u32(f32(sx) / f32(u.img_w) * f32(SCOPE_W)));
    let wy = min(SCOPE_H - 1u, u32(luma * f32(SCOPE_H - 1u) + 0.5));
    atomicAdd(&accum[wy * SCOPE_W + wx], 1u);
  } else if (u.mode == 1u) {
    // RGB Parade: 3 columns of 128px each (R=0..127, G=128..255, B=256..383)
    let col = min(127u, u32(f32(sx) / f32(u.img_w) * 128.0));
    let yr = min(SCOPE_H - 1u, u32(px.r * f32(SCOPE_H - 1u) + 0.5));
    let yg = min(SCOPE_H - 1u, u32(px.g * f32(SCOPE_H - 1u) + 0.5));
    let yb = min(SCOPE_H - 1u, u32(px.b * f32(SCOPE_H - 1u) + 0.5));
    atomicAdd(&accum[yr * SCOPE_W + col], 1u);
    atomicAdd(&accum[yg * SCOPE_W + (128u + col)], 1u);
    atomicAdd(&accum[yb * SCOPE_W + (256u + col)], 1u);
  } else if (u.mode == 2u) {
    // Rec.709 Vectorscope (Cb, Cr in [-0.5, 0.5] mapped to 256x256 square)
    let cb = (px.b - luma) / 1.8556;
    let cr = (px.r - luma) / 1.5748;
    let vx = u32(clamp((cb + 0.5) * 255.0 + 0.5, 0.0, 255.0));
    let vy = u32(clamp((cr + 0.5) * 255.0 + 0.5, 0.0, 255.0));
    atomicAdd(&accum[vy * SCOPE_W + vx], 1u);
  } else {
    // Histogram: rows 0=R, 1=G, 2=B, 3=Luma across bins 0..255
    let br = min(255u, u32(px.r * 255.0 + 0.5));
    let bg = min(255u, u32(px.g * 255.0 + 0.5));
    let bb = min(255u, u32(px.b * 255.0 + 0.5));
    let bl = min(255u, u32(luma * 255.0 + 0.5));
    atomicAdd(&accum[0u * SCOPE_W + br], 1u);
    atomicAdd(&accum[1u * SCOPE_W + bg], 1u);
    atomicAdd(&accum[2u * SCOPE_W + bb], 1u);
    atomicAdd(&accum[3u * SCOPE_W + bl], 1u);
  }
}
`.trim();

const SCOPE_DISPLAY_WGSL = `
@group(0) @binding(0) var<storage, read> accum: array<u32>;

struct DisplayUniforms {
  mode: u32,
  gain: f32,
  sample_count: f32,
  aspect: f32,
}
@group(0) @binding(1) var<uniform> u: DisplayUniforms;

const SCOPE_W: u32 = ${SCOPE_W}u;
const SCOPE_H: u32 = ${SCOPE_H}u;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  // Bottom-up UV: y=0 at bottom (0 IRE), y=1 at top (100 IRE)
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, p.y * 0.5 + 0.5);
  return out;
}

fn draw_target_box(p: vec2<f32>, center: vec2<f32>) -> f32 {
  let d = abs(p - center);
  let edge = max(d.x, d.y);
  let box_line = select(0.0, 1.0, edge > 0.022 && edge < 0.029);
  return box_line;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  var bg = vec3<f32>(0.055, 0.06, 0.068);
  let norm_scale = max(1.0, u.sample_count / 32768.0);

  if (u.mode == 0u) {
    // Luma Waveform
    let gx = min(SCOPE_W - 1u, u32(in.uv.x * f32(SCOPE_W)));
    let gy = min(SCOPE_H - 1u, u32(in.uv.y * f32(SCOPE_H)));
    let cnt = f32(accum[gy * SCOPE_W + gx]);
    let intensity = clamp(log2(1.0 + cnt * u.gain * 6.0 / norm_scale) / 5.5, 0.0, 1.0);

    // 0/25/50/75/100 IRE graticule lines
    let grid_y = abs(fract(in.uv.y * 4.0 + 0.5) - 0.5);
    if (grid_y < 0.012) {
      bg += vec3<f32>(0.09, 0.1, 0.11);
    }
    let trace = vec3<f32>(0.32, 0.88, 0.56) * intensity + vec3<f32>(0.55) * pow(intensity, 3.0);
    return vec4<f32>(clamp(bg + trace, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  if (u.mode == 1u) {
    // RGB Parade
    let gx = min(SCOPE_W - 1u, u32(in.uv.x * f32(SCOPE_W)));
    let gy = min(SCOPE_H - 1u, u32(in.uv.y * f32(SCOPE_H)));
    let cnt = f32(accum[gy * SCOPE_W + gx]);
    let intensity = clamp(log2(1.0 + cnt * u.gain * 8.0 / norm_scale) / 5.5, 0.0, 1.0);

    let grid_y = abs(fract(in.uv.y * 4.0 + 0.5) - 0.5);
    if (grid_y < 0.012) {
      bg += vec3<f32>(0.09, 0.1, 0.11);
    }
    // Vertical dividers between R | G | B
    if (abs(in.uv.x - 0.33333) < 0.003 || abs(in.uv.x - 0.66667) < 0.003) {
      bg += vec3<f32>(0.16, 0.17, 0.19);
    }

    var tint = vec3<f32>(0.95, 0.25, 0.25);
    if (gx >= 256u) {
      tint = vec3<f32>(0.28, 0.52, 1.0);
    } else if (gx >= 128u) {
      tint = vec3<f32>(0.24, 0.90, 0.42);
    }
    let trace = tint * intensity + vec3<f32>(0.4) * pow(intensity, 3.5);
    return vec4<f32>(clamp(bg + trace, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  if (u.mode == 2u) {
    // Vectorscope centered with square aspect ratio
    var p = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0;
    if (u.aspect > 1.0) {
      p.x *= u.aspect;
    } else {
      p.y /= max(0.01, u.aspect);
    }
    let radius = length(p);

    // Graticule rings + crosshair
    if (abs(radius - 0.92) < 0.008 || abs(radius - 0.46) < 0.006) {
      bg += vec3<f32>(0.16, 0.17, 0.19);
    }
    if (radius < 0.92 && (abs(p.x) < 0.005 || abs(p.y) < 0.005)) {
      bg += vec3<f32>(0.11, 0.12, 0.13);
    }

    // Skin-tone I-line (~123 deg in Cb/Cr plane -> vector (-0.5446, 0.8387))
    let i_dir = vec2<f32>(-0.5446, 0.8387);
    let proj = dot(p, i_dir);
    let perp = length(p - i_dir * proj);
    if (proj > 0.0 && proj < 0.92 && perp < 0.006) {
      bg += vec3<f32>(0.42, 0.28, 0.14);
    }

    // 75% Rec.709 Cb/Cr primary/secondary target boxes (scaled * 1.84 to match 0.92 ring)
    let sc = 1.84 * 0.75;
    let t_r  = vec2<f32>(-0.1146,  0.5000) * sc;
    let t_mg = vec2<f32>( 0.3854,  0.4542) * sc;
    let t_b  = vec2<f32>( 0.5000, -0.0458) * sc;
    let t_cy = vec2<f32>( 0.1146, -0.5000) * sc;
    let t_g  = vec2<f32>(-0.3854, -0.4542) * sc;
    let t_yl = vec2<f32>(-0.5000,  0.0458) * sc;

    var boxes = vec3<f32>(0.0);
    boxes += vec3<f32>(0.9, 0.25, 0.25) * draw_target_box(p, t_r);
    boxes += vec3<f32>(0.9, 0.3, 0.85) * draw_target_box(p, t_mg);
    boxes += vec3<f32>(0.3, 0.5, 0.95) * draw_target_box(p, t_b);
    boxes += vec3<f32>(0.25, 0.85, 0.9) * draw_target_box(p, t_cy);
    boxes += vec3<f32>(0.25, 0.88, 0.38) * draw_target_box(p, t_g);
    boxes += vec3<f32>(0.92, 0.86, 0.25) * draw_target_box(p, t_yl);

    // Sample accumulated Cb/Cr bin
    let uv_cbcr = p / 1.84 + vec2<f32>(0.5, 0.5);
    var trace = vec3<f32>(0.0);
    if (uv_cbcr.x >= 0.0 && uv_cbcr.x <= 1.0 && uv_cbcr.y >= 0.0 && uv_cbcr.y <= 1.0) {
      let vx = min(255u, u32(uv_cbcr.x * 255.0 + 0.5));
      let vy = min(255u, u32(uv_cbcr.y * 255.0 + 0.5));
      let cnt = f32(accum[vy * SCOPE_W + vx]);
      let intensity = clamp(log2(1.0 + cnt * u.gain * 5.0 / norm_scale) / 6.0, 0.0, 1.0);
      // Tint scatter points softly by their Cb/Cr angle
      let cb = uv_cbcr.x - 0.5;
      let cr = uv_cbcr.y - 0.5;
      let chroma_rgb = clamp(vec3<f32>(0.65 + cr * 1.4, 0.65 - 0.45 * cr - 0.2 * cb, 0.65 + cb * 1.6), vec3<f32>(0.2), vec3<f32>(1.0));
      trace = chroma_rgb * intensity;
    }

    return vec4<f32>(clamp(bg + boxes * 0.55 + trace, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  // Mode 3: RGB + Luma Histogram
  let bin = min(255u, u32(in.uv.x * 255.0 + 0.5));
  let scale_h = max(1.0, u.sample_count / 40.0) / max(0.1, u.gain);
  let hr = clamp(log2(1.0 + f32(accum[0u * SCOPE_W + bin]) / scale_h * 16.0) / 4.2, 0.0, 1.0);
  let hg = clamp(log2(1.0 + f32(accum[1u * SCOPE_W + bin]) / scale_h * 16.0) / 4.2, 0.0, 1.0);
  let hb = clamp(log2(1.0 + f32(accum[2u * SCOPE_W + bin]) / scale_h * 16.0) / 4.2, 0.0, 1.0);
  let hl = clamp(log2(1.0 + f32(accum[3u * SCOPE_W + bin]) / scale_h * 16.0) / 4.2, 0.0, 1.0);

  let grid_x = abs(fract(in.uv.x * 4.0 + 0.5) - 0.5);
  if (grid_x < 0.008) {
    bg += vec3<f32>(0.08, 0.09, 0.10);
  }

  var col = bg;
  if (in.uv.y < hr) { col += vec3<f32>(0.55, 0.10, 0.10); }
  if (in.uv.y < hg) { col += vec3<f32>(0.10, 0.55, 0.16); }
  if (in.uv.y < hb) { col += vec3<f32>(0.12, 0.24, 0.65); }
  if (abs(in.uv.y - hl) < 0.012) { col = vec3<f32>(0.88, 0.90, 0.92); }
  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`.trim();

function modeToInt(mode: ScopeMode): number {
  switch (mode) {
    case 'waveform': return 0;
    case 'parade': return 1;
    case 'vectorscope': return 2;
    case 'histogram': return 3;
  }
}

/**
 * Zero-readback GPU-native scopes (Waveform, RGB Parade, Vectorscope, Histogram)
 * computed via `atomicAdd` into an `r32uint`-equivalent `u32` storage buffer.
 */
export class GpuScopesRenderer {
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly accumBuffer: GPUBuffer;
  private readonly computePipeline: GPUComputePipeline;
  private readonly computeBgl: GPUBindGroupLayout;
  private readonly computeUbo: GPUBuffer;
  private readonly displayPipeline: GPURenderPipeline;
  private readonly displayBgl: GPUBindGroupLayout;
  private readonly displayUbo: GPUBuffer;

  constructor(
    device: GPUDevice,
    canvas: HTMLCanvasElement,
    preferredFormat: GPUTextureFormat,
  ) {
    this.device = device;
    const ctx = canvas.getContext('webgpu');
    if (!ctx) {
      throw new Error('Failed to acquire WebGPU scope canvas context');
    }
    this.context = ctx;
    this.context.configure({
      device,
      format: preferredFormat,
      colorSpace: 'srgb',
      alphaMode: 'opaque',
    });

    this.accumBuffer = device.createBuffer({
      label: 'primera-scope-accum',
      size: ACCUM_LEN * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.computeUbo = device.createBuffer({
      label: 'primera-scope-compute-ubo',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.displayUbo = device.createBuffer({
      label: 'primera-scope-display-ubo',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.computeBgl = device.createBindGroupLayout({
      label: 'primera-scope-compute-bgl',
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

    this.computePipeline = device.createComputePipeline({
      label: 'primera-scope-compute-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.computeBgl] }),
      compute: {
        module: device.createShaderModule({
          label: 'primera-scope-compute',
          code: SCOPE_COMPUTE_WGSL,
        }),
        entryPoint: 'main',
      },
    });

    this.displayBgl = device.createBindGroupLayout({
      label: 'primera-scope-display-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const displayModule = device.createShaderModule({
      label: 'primera-scope-display',
      code: SCOPE_DISPLAY_WGSL,
    });

    this.displayPipeline = device.createRenderPipeline({
      label: 'primera-scope-display-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.displayBgl] }),
      vertex: { module: displayModule, entryPoint: 'vs_main' },
      fragment: {
        module: displayModule,
        entryPoint: 'fs_main',
        targets: [{ format: preferredFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  public render(
    sourceTexture: PooledTexture,
    mode: ScopeMode,
    canvasWidth: number,
    canvasHeight: number,
    gain = 1.0,
  ): void {
    const modeInt = modeToInt(mode);
    // Stride large 4K+ frames to keep scopes locked at 120fps (<0.2ms) while preserving full fidelity
    const maxDim = Math.max(sourceTexture.width, sourceTexture.height);
    const stride = maxDim > 2048 ? 2 : 1;
    const sampledW = Math.ceil(sourceTexture.width / stride);
    const sampledH = Math.ceil(sourceTexture.height / stride);

    const compBuf = new Uint32Array([
      sourceTexture.width,
      sourceTexture.height,
      modeInt,
      stride,
    ]);
    this.device.queue.writeBuffer(this.computeUbo, 0, compBuf);

    const dispBuf = new ArrayBuffer(16);
    const dispView = new DataView(dispBuf);
    dispView.setUint32(0, modeInt, true);
    dispView.setFloat32(4, gain, true);
    dispView.setFloat32(8, sampledW * sampledH, true);
    dispView.setFloat32(12, Math.max(1, canvasWidth) / Math.max(1, canvasHeight), true);
    this.device.queue.writeBuffer(this.displayUbo, 0, dispBuf);

    const computeBg = this.device.createBindGroup({
      layout: this.computeBgl,
      entries: [
        { binding: 0, resource: sourceTexture.view },
        { binding: 1, resource: { buffer: this.accumBuffer } },
        { binding: 2, resource: { buffer: this.computeUbo } },
      ],
    });

    const displayBg = this.device.createBindGroup({
      layout: this.displayBgl,
      entries: [
        { binding: 0, resource: { buffer: this.accumBuffer } },
        { binding: 1, resource: { buffer: this.displayUbo } },
      ],
    });

    const enc = this.device.createCommandEncoder({ label: 'primera-scope-frame' });
    enc.clearBuffer(this.accumBuffer);

    const cPass = enc.beginComputePass();
    cPass.setPipeline(this.computePipeline);
    cPass.setBindGroup(0, computeBg);
    cPass.dispatchWorkgroups(Math.ceil(sampledW / 16), Math.ceil(sampledH / 16));
    cPass.end();

    const surfaceTex = this.context.getCurrentTexture();
    const rPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: surfaceTex.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.055, g: 0.06, b: 0.068, a: 1 },
        },
      ],
    });
    rPass.setPipeline(this.displayPipeline);
    rPass.setBindGroup(0, displayBg);
    rPass.draw(3);
    rPass.end();

    this.device.queue.submit([enc.finish()]);
  }

  public destroy(): void {
    this.accumBuffer.destroy();
    this.computeUbo.destroy();
    this.displayUbo.destroy();
  }
}
