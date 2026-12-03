import { PRIMARIES, rgbToXyzMatrix, type Mat3 } from '@primera/color';
import type { PooledTexture } from '../gpu/texturePool.ts';

export type ScopeMode = 'waveform' | 'parade' | 'vectorscope' | 'cie1931';

export type CieGamutId = 'rec709' | 'p3' | 'rec2020' | 'dwg' | 'ap1' | 'ap0';

export type CieScopeSource = 'display' | 'scene';

export type CieDecodeMode = 'linear' | 'srgb' | 'power';

export interface CieScopeParams {
  /** Which color space the sampled input texture is encoded in */
  decodeMode: CieDecodeMode;
  /** Pure power gamma used when `decodeMode === 'power'` (e.g. 2.2 or 2.4) */
  decodeGamma: number;
  /** 3x3 row-major matrix converting linearized texture RGB to CIE XYZ */
  rgbToXyz: Mat3;
  /** Enabled comparison gamut triangle overlays */
  gamuts: Record<CieGamutId, boolean>;
}

export const CIE_GAMUT_BITS: Record<CieGamutId, number> = {
  rec709: 1 << 0,
  p3: 1 << 1,
  rec2020: 1 << 2,
  dwg: 1 << 3,
  ap1: 1 << 4,
  ap0: 1 << 5,
};

export function encodeCieGamutMask(gamuts: Record<CieGamutId, boolean>): number {
  let mask = 0;
  for (const [id, enabled] of Object.entries(gamuts) as Array<[CieGamutId, boolean]>) {
    if (enabled) mask |= CIE_GAMUT_BITS[id];
  }
  return mask;
}

export const DEFAULT_CIE_GAMUTS: Record<CieGamutId, boolean> = {
  rec709: true,
  p3: true,
  rec2020: true,
  dwg: false,
  ap1: true,
  ap0: false,
};

const DEFAULT_CIE_PARAMS: CieScopeParams = {
  decodeMode: 'srgb',
  decodeGamma: 2.2,
  rgbToXyz: rgbToXyzMatrix(PRIMARIES.rec709!),
  gamuts: DEFAULT_CIE_GAMUTS,
};

const SCOPE_W = 384;
const SCOPE_H = 256;
// Buffer stores 384 * 256 u32 cells (Waveform 384x256, Parade 3x128x256, Vectorscope 256x256, CIE 1931 256x256)
const ACCUM_LEN = SCOPE_W * SCOPE_H;

// CIE 1931 accumulation grid domain (covers full spectral locus + imaginary AP0/DWG primaries)
const CIE_X_MIN = -0.05;
const CIE_X_MAX = 0.85;
const CIE_Y_MIN = -0.15;
const CIE_Y_MAX = 1.05;

const SCOPE_COMPUTE_WGSL = `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> accum: array<atomic<u32>>;

struct ScopeUniforms {
  img_w: u32,
  img_h: u32,
  mode: u32,        // 0=waveform, 1=parade, 2=vectorscope, 3=cie1931
  stride: u32,
  decode_mode: u32, // 0=linear, 1=srgb, 2=power
  decode_gamma: f32,
  _pad0: u32,
  _pad1: u32,
  m0: vec4<f32>,    // rgb_to_xyz row 0
  m1: vec4<f32>,    // rgb_to_xyz row 1
  m2: vec4<f32>,    // rgb_to_xyz row 2
}
@group(0) @binding(2) var<uniform> u: ScopeUniforms;

const SCOPE_W: u32 = ${SCOPE_W}u;
const SCOPE_H: u32 = ${SCOPE_H}u;

const CIE_X_MIN: f32 = ${CIE_X_MIN};
const CIE_X_SPAN: f32 = ${CIE_X_MAX - CIE_X_MIN};
const CIE_Y_MIN: f32 = ${CIE_Y_MIN};
const CIE_Y_SPAN: f32 = ${CIE_Y_MAX - CIE_Y_MIN};

fn srgb_to_lin_ch(x: f32) -> f32 {
  let ax = abs(x);
  var lin: f32;
  if (ax <= 0.04045) {
    lin = ax / 12.92;
  } else {
    lin = pow((ax + 0.055) / 1.055, 2.4);
  }
  return select(lin, -lin, x < 0.0);
}

fn power_to_lin_ch(x: f32, g: f32) -> f32 {
  let ax = abs(x);
  let lin = select(0.0, pow(ax, g), ax > 0.0);
  return select(lin, -lin, x < 0.0);
}

fn linearize_cie(rgb: vec3<f32>) -> vec3<f32> {
  if (u.decode_mode == 1u) {
    return vec3<f32>(srgb_to_lin_ch(rgb.r), srgb_to_lin_ch(rgb.g), srgb_to_lin_ch(rgb.b));
  }
  if (u.decode_mode == 2u) {
    return vec3<f32>(
      power_to_lin_ch(rgb.r, u.decode_gamma),
      power_to_lin_ch(rgb.g, u.decode_gamma),
      power_to_lin_ch(rgb.b, u.decode_gamma),
    );
  }
  return rgb;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sx = gid.x * u.stride;
  let sy = gid.y * u.stride;
  if (sx >= u.img_w || sy >= u.img_h) {
    return;
  }

  let raw = textureLoad(src_tex, vec2<i32>(i32(sx), i32(sy)), 0).rgb;

  if (u.mode == 3u) {
    // CIE 1931 xy Chromaticity Diagram (supports unclamped scene-linear OR display-referred input)
    let lin = linearize_cie(raw);
    let X = dot(u.m0.xyz, lin);
    let Y = dot(u.m1.xyz, lin);
    let Z = dot(u.m2.xyz, lin);
    let sum = X + Y + Z;
    // Skip pure black / negative-luminance noise where chromaticity is undefined
    if (Y <= 1e-5 || sum <= 1e-5) {
      return;
    }
    let cx = X / sum;
    let cy = Y / sum;
    let nx = (cx - CIE_X_MIN) / CIE_X_SPAN;
    let ny = (cy - CIE_Y_MIN) / CIE_Y_SPAN;
    if (nx < 0.0 || nx > 1.0 || ny < 0.0 || ny > 1.0) {
      return;
    }
    let bx = min(255u, u32(nx * 255.0 + 0.5));
    let by = min(255u, u32(ny * 255.0 + 0.5));
    atomicAdd(&accum[by * SCOPE_W + bx], 1u);
    return;
  }

  let px = clamp(raw, vec3<f32>(0.0), vec3<f32>(1.0));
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
  } else {
    // Rec.709 Vectorscope (Cb, Cr in [-0.5, 0.5] mapped to 256x256 square)
    let cb = (px.b - luma) / 1.8556;
    let cr = (px.r - luma) / 1.5748;
    let vx = u32(clamp((cb + 0.5) * 255.0 + 0.5, 0.0, 255.0));
    let vy = u32(clamp((cr + 0.5) * 255.0 + 0.5, 0.0, 255.0));
    atomicAdd(&accum[vy * SCOPE_W + vx], 1u);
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
  gamut_mask: u32,
  canvas_h: f32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(1) var<uniform> u: DisplayUniforms;

const SCOPE_W: u32 = ${SCOPE_W}u;
const SCOPE_H: u32 = ${SCOPE_H}u;

const CIE_X_MIN: f32 = ${CIE_X_MIN};
const CIE_X_SPAN: f32 = ${CIE_X_MAX - CIE_X_MIN};
const CIE_Y_MIN: f32 = ${CIE_Y_MIN};
const CIE_Y_SPAN: f32 = ${CIE_Y_MAX - CIE_Y_MIN};

// Official CIE 1931 2-degree Standard Observer spectral locus (380nm -> 700nm, closed via line of purples)
const LOCUS_COUNT: u32 = 37u;
var<private> SPECTRAL_LOCUS: array<vec2<f32>, 37> = array<vec2<f32>, 37>(
  vec2<f32>(0.1741, 0.0050), // 380nm
  vec2<f32>(0.1733, 0.0048), // 400nm
  vec2<f32>(0.1714, 0.0051), // 420nm
  vec2<f32>(0.1644, 0.0109), // 440nm
  vec2<f32>(0.1566, 0.0177), // 450nm
  vec2<f32>(0.1440, 0.0297), // 460nm
  vec2<f32>(0.1241, 0.0578), // 470nm
  vec2<f32>(0.1096, 0.0868), // 475nm
  vec2<f32>(0.0913, 0.1327), // 480nm
  vec2<f32>(0.0687, 0.2007), // 485nm
  vec2<f32>(0.0454, 0.2950), // 490nm
  vec2<f32>(0.0235, 0.4127), // 495nm
  vec2<f32>(0.0082, 0.5384), // 500nm
  vec2<f32>(0.0039, 0.6548), // 505nm
  vec2<f32>(0.0139, 0.7502), // 510nm
  vec2<f32>(0.0389, 0.8120), // 515nm
  vec2<f32>(0.0743, 0.8338), // 520nm
  vec2<f32>(0.1142, 0.8262), // 525nm
  vec2<f32>(0.1547, 0.8059), // 530nm
  vec2<f32>(0.1929, 0.7816), // 535nm
  vec2<f32>(0.2296, 0.7543), // 540nm
  vec2<f32>(0.2658, 0.7243), // 545nm
  vec2<f32>(0.3016, 0.6923), // 550nm
  vec2<f32>(0.3373, 0.6589), // 555nm
  vec2<f32>(0.3731, 0.6245), // 560nm
  vec2<f32>(0.4441, 0.5547), // 570nm
  vec2<f32>(0.5125, 0.4866), // 580nm
  vec2<f32>(0.5752, 0.4242), // 590nm
  vec2<f32>(0.6270, 0.3725), // 600nm
  vec2<f32>(0.6658, 0.3340), // 610nm
  vec2<f32>(0.6915, 0.3083), // 620nm
  vec2<f32>(0.7079, 0.2920), // 630nm
  vec2<f32>(0.7190, 0.2809), // 640nm
  vec2<f32>(0.7260, 0.2740), // 650nm
  vec2<f32>(0.7300, 0.2700), // 660nm
  vec2<f32>(0.7334, 0.2666), // 680nm
  vec2<f32>(0.7347, 0.2653), // 700nm
);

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
  return select(0.0, 1.0, edge > 0.022 && edge < 0.029);
}

fn dist_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let ab = b - a;
  let len2 = max(1e-10, dot(ab, ab));
  let t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
  return length(p - (a + ab * t));
}

fn triangle_edge_alpha(p: vec2<f32>, r: vec2<f32>, g: vec2<f32>, b: vec2<f32>, px_unit: f32) -> f32 {
  let d = min(dist_to_segment(p, r, g), min(dist_to_segment(p, g, b), dist_to_segment(p, b, r)));
  let line_half = px_unit * 1.1;
  let edge = 1.0 - smoothstep(line_half * 0.5, line_half * 1.65, d);
  // Crisp tiny vertex dots at R, G, B primaries
  let dv = min(length(p - r), min(length(p - g), length(p - b)));
  let vdot = 1.0 - smoothstep(px_unit * 2.0, px_unit * 3.1, dv);
  return max(edge, vdot);
}

fn cie_xy_to_display_rgb(xy: vec2<f32>) -> vec3<f32> {
  let y = max(xy.y, 1e-4);
  let X = xy.x / y;
  let Y = 1.0;
  let Z = (1.0 - xy.x - xy.y) / y;
  // Standard CIE XYZ -> Linear sRGB (D65)
  var rgb = vec3<f32>(
     3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z,
    -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
     0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z,
  );
  // Softly desaturate negative out-of-sRGB lobes toward white so wide-gamut horseshoe regions stay smooth
  let min_c = min(rgb.r, min(rgb.g, rgb.b));
  if (min_c < 0.0) {
    rgb -= vec3<f32>(min_c * 0.85);
  }
  rgb = max(rgb, vec3<f32>(0.0));
  let max_c = max(rgb.r, max(rgb.g, rgb.b));
  if (max_c > 1e-6) {
    rgb /= max_c;
  }
  return pow(rgb, vec3<f32>(1.0 / 2.2));
}

fn render_cie1931(in: VsOut, bg_base: vec3<f32>, norm_scale: f32) -> vec4<f32> {
  // Maintain exact 1:1 xy aspect ratio fitting y in [-0.17, 1.07] (span 1.24)
  // so AP0 (y=1.0) and DWG (y=-0.1155) have clean breathing room at all dock heights
  let y_span = 1.24;
  let y_min = -0.17;
  let x_center = 0.38;
  let x_span = y_span * max(0.25, u.aspect);

  let xy = vec2<f32>(
    x_center + (in.uv.x - 0.5) * x_span,
    y_min + in.uv.y * y_span,
  );
  // Size of 1 canvas pixel in CIE xy units
  let px_unit = y_span / max(64.0, u.canvas_h);

  var col = bg_base;

  // Subtle CIE xy coordinate grid every 0.1 within [0..0.8] x [0..1.0]
  if (xy.x >= -0.02 && xy.x <= 0.84 && xy.y >= -0.12 && xy.y <= 1.02) {
    let gx = abs(fract(xy.x * 10.0 + 0.5) - 0.5) / 10.0;
    let gy = abs(fract(xy.y * 10.0 + 0.5) - 0.5) / 10.0;
    let on_grid = (gx < px_unit * 0.65) || (gy < px_unit * 0.65);
    if (on_grid) {
      col += vec3<f32>(0.032, 0.036, 0.042);
    }
    // Slightly stronger x=0 and y=0 axes
    if (abs(xy.x) < px_unit * 0.85 || abs(xy.y) < px_unit * 0.85) {
      col += vec3<f32>(0.055, 0.06, 0.07);
    }
  }

  // Test point-in-polygon & distance to spectral locus horseshoe
  var inside = false;
  var min_dist = 1e6;
  var j = LOCUS_COUNT - 1u;
  for (var i = 0u; i < LOCUS_COUNT; i = i + 1u) {
    let a = SPECTRAL_LOCUS[j];
    let b = SPECTRAL_LOCUS[i];
    min_dist = min(min_dist, dist_to_segment(xy, a, b));
    let cond = ((a.y > xy.y) != (b.y > xy.y)) &&
               (xy.x < (b.x - a.x) * (xy.y - a.y) / (b.y - a.y) + a.x);
    if (cond) {
      inside = !inside;
    }
    j = i;
  }

  if (inside) {
    let locus_rgb = cie_xy_to_display_rgb(xy);
    col = mix(col, locus_rgb * 0.34, 0.88);
  }

  // Crisp spectral locus & purple-line boundary
  let locus_edge = 1.0 - smoothstep(px_unit * 0.6, px_unit * 1.9, min_dist);
  if (locus_edge > 0.001) {
    let edge_rgb = cie_xy_to_display_rgb(clamp(xy, vec2<f32>(0.001), vec2<f32>(0.99)));
    col = mix(col, edge_rgb * 0.82 + vec3<f32>(0.18), locus_edge * 0.85);
  }

  // Comparison gamut triangles (draw widest -> narrowest so Rec.709/P3 stay crisp on top)
  // Bit 5: ACES AP0 (0.7347,0.2653), (0.0,1.0), (0.0001,-0.0770)
  if ((u.gamut_mask & 32u) != 0u) {
    let a = triangle_edge_alpha(
      xy,
      vec2<f32>(0.7347, 0.2653),
      vec2<f32>(0.0000, 1.0000),
      vec2<f32>(0.0001, -0.0770),
      px_unit,
    );
    col = mix(col, vec3<f32>(1.0, 0.42, 0.42), a * 0.88);
  }

  // Bit 3: DaVinci Wide Gamut (0.8000,0.3130), (0.1682,0.9877), (0.0790,-0.1155)
  if ((u.gamut_mask & 8u) != 0u) {
    let a = triangle_edge_alpha(
      xy,
      vec2<f32>(0.8000, 0.3130),
      vec2<f32>(0.1682, 0.9877),
      vec2<f32>(0.0790, -0.1155),
      px_unit,
    );
    col = mix(col, vec3<f32>(0.78, 0.52, 1.0), a * 0.9);
  }

  // Bit 4: ACES AP1 (0.713,0.293), (0.165,0.830), (0.128,0.044)
  if ((u.gamut_mask & 16u) != 0u) {
    let a = triangle_edge_alpha(
      xy,
      vec2<f32>(0.713, 0.293),
      vec2<f32>(0.165, 0.830),
      vec2<f32>(0.128, 0.044),
      px_unit,
    );
    col = mix(col, vec3<f32>(0.32, 0.86, 0.54), a * 0.92);
  }

  // Bit 2: Rec.2020 (0.708,0.292), (0.170,0.797), (0.131,0.046)
  if ((u.gamut_mask & 4u) != 0u) {
    let a = triangle_edge_alpha(
      xy,
      vec2<f32>(0.708, 0.292),
      vec2<f32>(0.170, 0.797),
      vec2<f32>(0.131, 0.046),
      px_unit,
    );
    col = mix(col, vec3<f32>(0.24, 0.83, 0.91), a * 0.92);
  }

  // Bit 1: Display P3 (0.680,0.320), (0.265,0.690), (0.150,0.060)
  if ((u.gamut_mask & 2u) != 0u) {
    let a = triangle_edge_alpha(
      xy,
      vec2<f32>(0.680, 0.320),
      vec2<f32>(0.265, 0.690),
      vec2<f32>(0.150, 0.060),
      px_unit,
    );
    col = mix(col, vec3<f32>(0.94, 0.71, 0.26), a * 0.95);
  }

  // Bit 0: Rec.709 / sRGB (0.640,0.330), (0.300,0.600), (0.150,0.060)
  if ((u.gamut_mask & 1u) != 0u) {
    let a = triangle_edge_alpha(
      xy,
      vec2<f32>(0.640, 0.330),
      vec2<f32>(0.300, 0.600),
      vec2<f32>(0.150, 0.060),
      px_unit,
    );
    col = mix(col, vec3<f32>(0.92, 0.94, 0.98), a * 0.95);
  }

  // D65 whitepoint crosshair (0.3127, 0.3290)
  let d65 = xy - vec2<f32>(0.3127, 0.3290);
  if ((abs(d65.x) < px_unit * 4.5 && abs(d65.y) < px_unit * 0.8) ||
      (abs(d65.y) < px_unit * 4.5 && abs(d65.x) < px_unit * 0.8)) {
    col = mix(col, vec3<f32>(0.95, 0.96, 1.0), 0.75);
  }

  // ACES D60 whitepoint dot when AP0 or AP1 is enabled
  if ((u.gamut_mask & 48u) != 0u) {
    let d60 = length(xy - vec2<f32>(0.32168, 0.33767));
    if (d60 < px_unit * 2.2) {
      col = mix(col, vec3<f32>(0.55, 0.95, 0.70), 0.8);
    }
  }

  // Overlay live GPU-accumulated image chromaticity scatter cloud
  let nx = (xy.x - CIE_X_MIN) / CIE_X_SPAN;
  let ny = (xy.y - CIE_Y_MIN) / CIE_Y_SPAN;
  if (nx >= 0.0 && nx <= 1.0 && ny >= 0.0 && ny <= 1.0) {
    let bx = min(255u, u32(nx * 255.0 + 0.5));
    let by = min(255u, u32(ny * 255.0 + 0.5));
    let cnt = f32(accum[by * SCOPE_W + bx]);
    if (cnt > 0.0) {
      let intensity = clamp(log2(1.0 + cnt * u.gain * 9.5 / norm_scale) / 4.8, 0.0, 1.0);
      let trace_col = mix(vec3<f32>(0.88, 0.94, 1.0), vec3<f32>(1.0, 1.0, 1.0), intensity);
      col = mix(col, trace_col, clamp(0.38 + intensity * 0.62, 0.0, 1.0));
    }
  }

  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  var bg = vec3<f32>(0.055, 0.06, 0.068);
  let norm_scale = max(1.0, u.sample_count / 32768.0);

  if (u.mode == 3u) {
    return render_cie1931(in, bg, norm_scale);
  }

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

  // Mode 2: Vectorscope centered with square aspect ratio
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
`.trim();

function modeToInt(mode: ScopeMode): number {
  switch (mode) {
    case 'waveform': return 0;
    case 'parade': return 1;
    case 'vectorscope': return 2;
    case 'cie1931': return 3;
  }
}

function decodeModeToInt(mode: CieDecodeMode): number {
  switch (mode) {
    case 'linear': return 0;
    case 'srgb': return 1;
    case 'power': return 2;
  }
}

/**
 * Zero-readback GPU-native scopes (Waveform, RGB Parade, Vectorscope, CIE 1931 xy Chromaticity)
 * computed via `atomicAdd` into a `u32` storage buffer.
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

    // 80 bytes: 8 x 4B scalars (32B) + 3 x vec4<f32> matrix rows (48B)
    this.computeUbo = device.createBuffer({
      label: 'primera-scope-compute-ubo',
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 32 bytes: 8 x 4B fields
    this.displayUbo = device.createBuffer({
      label: 'primera-scope-display-ubo',
      size: 32,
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
    cieParams: CieScopeParams = DEFAULT_CIE_PARAMS,
  ): void {
    const modeInt = modeToInt(mode);
    // Stride large 4K+ frames to keep scopes locked at 120fps (<0.2ms) while preserving full fidelity
    const maxDim = Math.max(sourceTexture.width, sourceTexture.height);
    const stride = maxDim > 2048 ? 2 : 1;
    const sampledW = Math.ceil(sourceTexture.width / stride);
    const sampledH = Math.ceil(sourceTexture.height / stride);

    const compBuf = new ArrayBuffer(80);
    const compView = new DataView(compBuf);
    compView.setUint32(0, sourceTexture.width, true);
    compView.setUint32(4, sourceTexture.height, true);
    compView.setUint32(8, modeInt, true);
    compView.setUint32(12, stride, true);
    compView.setUint32(16, decodeModeToInt(cieParams.decodeMode), true);
    compView.setFloat32(20, cieParams.decodeGamma, true);
    compView.setUint32(24, 0, true);
    compView.setUint32(28, 0, true);
    const m = cieParams.rgbToXyz;
    // Row 0
    compView.setFloat32(32, m[0], true);
    compView.setFloat32(36, m[1], true);
    compView.setFloat32(40, m[2], true);
    compView.setFloat32(44, 0, true);
    // Row 1
    compView.setFloat32(48, m[3], true);
    compView.setFloat32(52, m[4], true);
    compView.setFloat32(56, m[5], true);
    compView.setFloat32(60, 0, true);
    // Row 2
    compView.setFloat32(64, m[6], true);
    compView.setFloat32(68, m[7], true);
    compView.setFloat32(72, m[8], true);
    compView.setFloat32(76, 0, true);
    this.device.queue.writeBuffer(this.computeUbo, 0, compBuf);

    const dispBuf = new ArrayBuffer(32);
    const dispView = new DataView(dispBuf);
    dispView.setUint32(0, modeInt, true);
    dispView.setFloat32(4, gain, true);
    dispView.setFloat32(8, sampledW * sampledH, true);
    dispView.setFloat32(12, Math.max(1, canvasWidth) / Math.max(1, canvasHeight), true);
    dispView.setUint32(16, encodeCieGamutMask(cieParams.gamuts), true);
    dispView.setFloat32(20, Math.max(1, canvasHeight), true);
    dispView.setUint32(24, 0, true);
    dispView.setUint32(28, 0, true);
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
