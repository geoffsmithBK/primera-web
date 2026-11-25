import { IDT_MAP, INPUT_TRANSFER_IDS } from './idts.ts';
import {
  MAT_AP0_TO_AP1,
  MAT_AP0_TO_DWG,
  MAT_AP1_TO_AP0,
  MAT_AP1_TO_DWG,
  MAT_DWG_TO_AP0,
  MAT_DWG_TO_AP1,
  MAT3_IDENTITY,
} from './matrices.ts';
import type { IdtId, Mat3, WorkingSpaceId } from './types.ts';

/**
 * WGSL compute shader performing Input Device Transform (linearize + 3x3 gamut matrix)
 * from decoded `rgba32float` source pixels into scene-referred linear working space.
 */
export const IDT_COMPUTE_WGSL = `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba32float, write>;

struct IdtUniforms {
  width: i32,
  height: i32,
  transfer_id: i32,
  _pad: i32,
  m0: vec4<f32>,
  m1: vec4<f32>,
  m2: vec4<f32>,
}
@group(0) @binding(2) var<uniform> params: IdtUniforms;

fn srgb_to_lin(x: f32) -> f32 {
  let ax = abs(x);
  var lin: f32;
  if (ax <= 0.04045) {
    lin = ax / 12.92;
  } else {
    lin = pow((ax + 0.055) / 1.055, 2.4);
  }
  return select(lin, -lin, x < 0.0);
}

fn gamma24_to_lin(x: f32) -> f32 {
  let ax = abs(x);
  let lin = select(0.0, pow(ax, 2.4), ax > 0.0);
  return select(lin, -lin, x < 0.0);
}

fn acescct_to_lin(x: f32) -> f32 {
  if (x > 0.155251141552511) {
    return exp2(x * 17.52 - 9.72);
  }
  return (x - 0.0729055341958355) / 10.5402377416545;
}

fn di_to_lin(x: f32) -> f32 {
  if (x <= 0.02740668) {
    return x / 10.44426855;
  }
  return exp2(x / 0.07329248 - 7.0) - 0.0075;
}

fn exp10_f(x: f32) -> f32 {
  return exp2(x * 3.321928094887362);
}

fn logc3_to_lin(x: f32) -> f32 {
  let cut = 5.367655 * 0.010591 + 0.092809;
  if (x > cut) {
    return (exp10_f((x - 0.385537) / 0.247190) - 0.052272) / 5.555556;
  }
  return (x - 0.092809) / 5.367655;
}

fn logc4_to_lin(x: f32) -> f32 {
  let a = (262144.0 - 16.0) / 117.45;
  let b = (1023.0 - 95.0) / 1023.0;
  let c = 95.0 / 1023.0;
  let s = (7.0 * 0.6931471805599453 * exp2(7.0 - 14.0 * c / b)) / (a * b);
  let t = (exp2(14.0 * (-c / b) + 6.0) - 64.0) / a;
  if (x >= 0.0) {
    return (exp2(14.0 * ((x - c) / b) + 6.0) - 64.0) / a;
  }
  return x * s + t;
}

fn redlog3g10_to_lin(x: f32) -> f32 {
  if (x < 0.0) {
    return x / 15.1927 - 0.01;
  }
  return (exp10_f(x / 0.224282) - 1.0) / 155.975327 - 0.01;
}

fn slog3_to_lin(x: f32) -> f32 {
  let cut = 171.2102946929 / 1023.0;
  if (x >= cut) {
    return exp10_f((x * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01;
  }
  return (x * 1023.0 - 95.0) * 0.01125 / (171.2102946929 - 95.0);
}

fn vlog_to_lin(x: f32) -> f32 {
  if (x < 0.181) {
    return (x - 0.125) / 5.6;
  }
  return exp10_f((x - 0.598206) / 0.241514) - 0.00873;
}

fn apple_log_to_lin(p: f32) -> f32 {
  let r0 = -0.05641088;
  let rt = 0.01;
  let c = 47.28711236;
  let pt = c * (rt - r0) * (rt - r0);
  if (p >= pt) {
    return exp2((p - 0.69336945) / 0.08550479) - 0.00964052;
  }
  if (p >= 0.0) {
    return sqrt(p / c) + r0;
  }
  return r0;
}

fn linearize_ch(x: f32, tf: i32) -> f32 {
  switch (tf) {
    case 0: { return x; }
    case 1: { return srgb_to_lin(x); }
    case 2: { return gamma24_to_lin(x); }
    case 3: { return acescct_to_lin(x); }
    case 4: { return di_to_lin(x); }
    case 5: { return logc3_to_lin(x); }
    case 6: { return logc4_to_lin(x); }
    case 7: { return redlog3g10_to_lin(x); }
    case 8: { return slog3_to_lin(x); }
    case 9: { return vlog_to_lin(x); }
    case 10: { return apple_log_to_lin(x); }
    default: { return x; }
  }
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
    linearize_ch(px.x, params.transfer_id),
    linearize_ch(px.y, params.transfer_id),
    linearize_ch(px.z, params.transfer_id),
  );
  let out_rgb = vec3<f32>(
    dot(params.m0.xyz, lin),
    dot(params.m1.xyz, lin),
    dot(params.m2.xyz, lin),
  );
  textureStore(dst_tex, vec2<i32>(x, y), vec4<f32>(out_rgb, px.w));
}
`.trim();

/**
 * WGSL compute shader for exact analytical working-space conversions at node boundaries
 * (`ACES2065-1`, `ACEScg`, `ACEScct`, `DWG Linear`, `DaVinci Intermediate`).
 */
export const WORKING_SPACE_COMPUTE_WGSL = `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba32float, write>;

struct SpaceUniforms {
  width: i32,
  height: i32,
  decode_tf: i32, // 0=linear, 1=acescct, 2=di
  encode_tf: i32, // 0=linear, 1=acescct, 2=di
  m0: vec4<f32>,
  m1: vec4<f32>,
  m2: vec4<f32>,
}
@group(0) @binding(2) var<uniform> params: SpaceUniforms;

fn acescct_to_lin(x: f32) -> f32 {
  if (x > 0.155251141552511) {
    return exp2(x * 17.52 - 9.72);
  }
  return (x - 0.0729055341958355) / 10.5402377416545;
}

fn lin_to_acescct(x: f32) -> f32 {
  if (x > 0.0078125) {
    return (log2(x) + 9.72) / 17.52;
  }
  return 10.5402377416545 * x + 0.0729055341958355;
}

fn di_to_lin(x: f32) -> f32 {
  if (x <= 0.02740668) {
    return x / 10.44426855;
  }
  return exp2(x / 0.07329248 - 7.0) - 0.0075;
}

fn lin_to_di(x: f32) -> f32 {
  if (x <= 0.00262409) {
    return x * 10.44426855;
  }
  return 0.07329248 * (log2(x + 0.0075) + 7.0);
}

fn decode_ch(x: f32, tf: i32) -> f32 {
  switch (tf) {
    case 1: { return acescct_to_lin(x); }
    case 2: { return di_to_lin(x); }
    default: { return x; }
  }
}

fn encode_ch(x: f32, tf: i32) -> f32 {
  switch (tf) {
    case 1: { return lin_to_acescct(x); }
    case 2: { return lin_to_di(x); }
    default: { return x; }
  }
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
    decode_ch(px.x, params.decode_tf),
    decode_ch(px.y, params.decode_tf),
    decode_ch(px.z, params.decode_tf),
  );
  let conv = vec3<f32>(
    dot(params.m0.xyz, lin),
    dot(params.m1.xyz, lin),
    dot(params.m2.xyz, lin),
  );
  let enc = vec3<f32>(
    encode_ch(conv.x, params.encode_tf),
    encode_ch(conv.y, params.encode_tf),
    encode_ch(conv.z, params.encode_tf),
  );
  textureStore(dst_tex, vec2<i32>(x, y), vec4<f32>(enc, px.w));
}
`.trim();

/** 64 bytes: 4 i32s + 3 vec4<f32> rows */
export function packIdtUniforms(
  idtId: IdtId,
  width: number,
  height: number,
  targetSpace: 'acescg' | 'dwg_linear' = 'acescg',
): ArrayBuffer {
  const def = IDT_MAP[idtId];
  const mat = targetSpace === 'acescg' ? def.toAcescg : def.toDwgLinear;
  const buf = new ArrayBuffer(64);
  const view = new DataView(buf);
  view.setInt32(0, Math.trunc(width), true);
  view.setInt32(4, Math.trunc(height), true);
  view.setInt32(8, INPUT_TRANSFER_IDS[def.transfer], true);
  view.setInt32(12, 0, true);
  writeMat3Rows(view, 16, mat);
  return buf;
}

function spaceTfCode(space: WorkingSpaceId): number {
  if (space === 'acescct') return 1;
  if (space === 'dwg_intermediate') return 2;
  return 0;
}

function spaceGamut(space: WorkingSpaceId): 'ap0' | 'ap1' | 'dwg' {
  if (space === 'aces2065_1') return 'ap0';
  if (space === 'acescg' || space === 'acescct') return 'ap1';
  return 'dwg';
}

export function workingSpaceGamutMatrix(
  from: WorkingSpaceId,
  to: WorkingSpaceId,
): Mat3 {
  const fg = spaceGamut(from);
  const tg = spaceGamut(to);
  if (fg === tg) return MAT3_IDENTITY;
  if (fg === 'ap0' && tg === 'ap1') return MAT_AP0_TO_AP1;
  if (fg === 'ap1' && tg === 'ap0') return MAT_AP1_TO_AP0;
  if (fg === 'ap1' && tg === 'dwg') return MAT_AP1_TO_DWG;
  if (fg === 'dwg' && tg === 'ap1') return MAT_DWG_TO_AP1;
  if (fg === 'ap0' && tg === 'dwg') return MAT_AP0_TO_DWG;
  return MAT_DWG_TO_AP0;
}

/** 64 bytes: 4 i32s + 3 vec4<f32> rows */
export function packWorkingSpaceUniforms(
  from: WorkingSpaceId,
  to: WorkingSpaceId,
  width: number,
  height: number,
): ArrayBuffer {
  const mat = workingSpaceGamutMatrix(from, to);
  const buf = new ArrayBuffer(64);
  const view = new DataView(buf);
  view.setInt32(0, Math.trunc(width), true);
  view.setInt32(4, Math.trunc(height), true);
  view.setInt32(8, spaceTfCode(from), true);
  view.setInt32(12, spaceTfCode(to), true);
  writeMat3Rows(view, 16, mat);
  return buf;
}

function writeMat3Rows(view: DataView, offset: number, m: Mat3): void {
  // Row 0
  view.setFloat32(offset + 0, m[0], true);
  view.setFloat32(offset + 4, m[1], true);
  view.setFloat32(offset + 8, m[2], true);
  view.setFloat32(offset + 12, 0, true);
  // Row 1
  view.setFloat32(offset + 16, m[3], true);
  view.setFloat32(offset + 20, m[4], true);
  view.setFloat32(offset + 24, m[5], true);
  view.setFloat32(offset + 28, 0, true);
  // Row 2
  view.setFloat32(offset + 32, m[6], true);
  view.setFloat32(offset + 36, m[7], true);
  view.setFloat32(offset + 40, m[8], true);
  view.setFloat32(offset + 44, 0, true);
}
