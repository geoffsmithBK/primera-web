import type { PooledTexture } from './texturePool.ts';

export interface ViewportDrawOptions {
  /** Zoom multiplier (1.0 = fit-to-canvas) */
  zoom: number;
  /** Pan offset in normalized canvas coordinates (-1..+1) */
  panX: number;
  panY: number;
  /** Enable A/B split wipe comparing ungraded vs graded */
  splitEnabled: boolean;
  /** Split line position in normalized viewport X (0..1) */
  splitPosition: number;
  /** Enable TPDF blue-noise-like dithering for 8-bit SDR presentation surfaces */
  dither: boolean;
  /** Target WebGPU canvas color space synced to OpenDRT display encoding */
  canvasColorSpace: PredefinedColorSpace;
}

const VIEWPORT_SHADER_WGSL = `
struct ViewportUniforms {
  canvas_w: f32,
  canvas_h: f32,
  img_w: f32,
  img_h: f32,
  zoom: f32,
  pan_x: f32,
  pan_y: f32,
  split_enabled: f32,
  split_pos: f32,
  dither_enabled: f32,
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var graded_tex: texture_2d<f32>;
@group(0) @binding(1) var ungraded_tex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u: ViewportUniforms;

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
  // Top-down UV (0,0 top-left -> 1,1 bottom-right)
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn sample_bilinear(tex: texture_2d<f32>, uv: vec2<f32>, dims: vec2<f32>) -> vec4<f32> {
  let coord = uv * dims - vec2<f32>(0.5, 0.5);
  let base = vec2<i32>(floor(coord));
  let frac = fract(coord);
  let max_i = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);

  let p00 = textureLoad(tex, clamp(base, vec2<i32>(0), max_i), 0);
  let p10 = textureLoad(tex, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_i), 0);
  let p01 = textureLoad(tex, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_i), 0);
  let p11 = textureLoad(tex, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_i), 0);

  let top = mix(p00, p10, frac.x);
  let bot = mix(p01, p11, frac.x);
  return mix(top, bot, frac.y);
}

// Interleaved gradient noise -> triangular PDF dither (+/- 0.5 LSB @ 8-bit)
fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn tpdf_dither(pixel_pos: vec2<f32>) -> vec3<f32> {
  let n1 = ign(pixel_pos);
  let n2 = ign(pixel_pos + vec2<f32>(17.0, 31.0));
  let t = (n1 - n2) / 255.0;
  return vec3<f32>(t, t, t);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let canvas_aspect = u.canvas_w / max(1.0, u.canvas_h);
  let img_aspect = u.img_w / max(1.0, u.img_h);

  // Compute aspect-fit scale inside canvas
  var fit_scale = vec2<f32>(1.0, 1.0);
  if (img_aspect > canvas_aspect) {
    fit_scale = vec2<f32>(1.0, img_aspect / canvas_aspect);
  } else {
    fit_scale = vec2<f32>(canvas_aspect / img_aspect, 1.0);
  }

  let centered = (in.uv - vec2<f32>(0.5, 0.5)) - vec2<f32>(u.pan_x, u.pan_y);
  let img_uv = (centered * fit_scale) / max(0.05, u.zoom) + vec2<f32>(0.5, 0.5);

  // Letterbox / outside image bounds -> neutral grading dark surround (#111214)
  if (img_uv.x < 0.0 || img_uv.x > 1.0 || img_uv.y < 0.0 || img_uv.y > 1.0) {
    return vec4<f32>(0.067, 0.071, 0.078, 1.0);
  }

  let dims = vec2<f32>(u.img_w, u.img_h);
  let use_ungraded = u.split_enabled > 0.5 && in.uv.x < u.split_pos;
  var px: vec4<f32>;
  if (use_ungraded) {
    px = sample_bilinear(ungraded_tex, img_uv, dims);
  } else {
    px = sample_bilinear(graded_tex, img_uv, dims);
  }

  var rgb = clamp(px.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  if (u.dither_enabled > 0.5) {
    rgb = clamp(rgb + tpdf_dither(in.pos.xy), vec3<f32>(0.0), vec3<f32>(1.0));
  }

  // Crisp 1px split wipe divider line
  if (u.split_enabled > 0.5 && abs(in.uv.x - u.split_pos) * u.canvas_w < 1.0) {
    rgb = vec3<f32>(0.92, 0.72, 0.25);
  }

  return vec4<f32>(rgb, 1.0);
}
`.trim();

/**
 * Full-frame WebGPU viewport presenter.
 * Downcasts `rgba32float` only at presentation with optional TPDF dithering and
 * automatic `'srgb'` / `'display-p3'` canvas color-space synchronization.
 */
export class ViewportRenderer {
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly format: GPUTextureFormat;
  private readonly pipeline: GPURenderPipeline;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly uniformBuffer: GPUBuffer;
  private readonly uniformData = new Float32Array(12);
  private currentColorSpace: PredefinedColorSpace | null = null;

  constructor(
    device: GPUDevice,
    canvas: HTMLCanvasElement,
    preferredFormat: GPUTextureFormat,
  ) {
    this.device = device;
    this.format = preferredFormat;
    const ctx = canvas.getContext('webgpu');
    if (!ctx) {
      throw new Error('Failed to acquire WebGPU canvas context');
    }
    this.context = ctx;
    this.configureCanvas('srgb');

    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'primera-viewport-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const module = device.createShaderModule({
      label: 'primera-viewport-shader',
      code: VIEWPORT_SHADER_WGSL,
    });

    this.pipeline = device.createRenderPipeline({
      label: 'primera-viewport-pipeline',
      layout: device.createPipelineLayout({
        bindGroupLayouts: [this.bindGroupLayout],
      }),
      vertex: { module, entryPoint: 'vs_main' },
      fragment: {
        module,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.uniformBuffer = device.createBuffer({
      label: 'primera-viewport-ubo',
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  private configureCanvas(colorSpace: PredefinedColorSpace): void {
    if (this.currentColorSpace === colorSpace) return;
    this.context.configure({
      device: this.device,
      format: this.format,
      colorSpace,
      alphaMode: 'opaque',
    });
    this.currentColorSpace = colorSpace;
  }

  public render(
    gradedTexture: PooledTexture,
    ungradedTexture: PooledTexture | null,
    canvasWidth: number,
    canvasHeight: number,
    options: ViewportDrawOptions,
  ): void {
    this.configureCanvas(options.canvasColorSpace);

    const u = this.uniformData;
    u[0] = Math.max(1, canvasWidth);
    u[1] = Math.max(1, canvasHeight);
    u[2] = gradedTexture.width;
    u[3] = gradedTexture.height;
    u[4] = options.zoom;
    u[5] = options.panX;
    u[6] = options.panY;
    u[7] = options.splitEnabled && ungradedTexture ? 1.0 : 0.0;
    u[8] = options.splitPosition;
    u[9] = options.dither ? 1.0 : 0.0;
    u[10] = 0;
    u[11] = 0;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: gradedTexture.view },
        { binding: 1, resource: (ungradedTexture ?? gradedTexture).view },
        { binding: 2, resource: { buffer: this.uniformBuffer } },
      ],
    });

    const surfaceTex = this.context.getCurrentTexture();
    const enc = this.device.createCommandEncoder({ label: 'primera-viewport-draw' });
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: surfaceTex.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.067, g: 0.071, b: 0.078, a: 1 },
        },
      ],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /**
   * Map a normalized canvas pointer coordinate `(uvX, uvY)` in `0..1` back to
   * source image pixel coordinates `(imgX, imgY)`, or `null` if outside image bounds.
   */
  public canvasUvToImagePixel(
    uvX: number,
    uvY: number,
    canvasW: number,
    canvasH: number,
    imgW: number,
    imgH: number,
    zoom: number,
    panX: number,
    panY: number,
  ): { x: number; y: number } | null {
    const canvasAspect = canvasW / Math.max(1, canvasH);
    const imgAspect = imgW / Math.max(1, imgH);
    const fitX = imgAspect > canvasAspect ? 1.0 : canvasAspect / imgAspect;
    const fitY = imgAspect > canvasAspect ? imgAspect / canvasAspect : 1.0;

    const imgU = ((uvX - 0.5 - panX) * fitX) / Math.max(0.05, zoom) + 0.5;
    const imgV = ((uvY - 0.5 - panY) * fitY) / Math.max(0.05, zoom) + 0.5;
    if (imgU < 0 || imgU > 1 || imgV < 0 || imgV > 1) return null;
    return {
      x: Math.min(imgW - 1, Math.max(0, Math.floor(imgU * imgW))),
      y: Math.min(imgH - 1, Math.max(0, Math.floor(imgV * imgH))),
    };
  }

  public destroy(): void {
    this.uniformBuffer.destroy();
  }
}
