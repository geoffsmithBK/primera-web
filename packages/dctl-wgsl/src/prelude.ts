/**
 * WGSL standard library prelude implementing Resolve DCTL built-ins.
 * Only functions referenced (or always-safe lightweight math helpers) are emitted.
 */
export const DCTL_WGSL_PRELUDE = `
// ── DCTL Standard Library Prelude ────────────────────────────────────────────
fn dctl_powf(x: f32, y: f32) -> f32 {
  if (x > 0.0) {
    return pow(x, y);
  }
  if (x == 0.0) {
    return select(0.0, 1.0, y == 0.0);
  }
  let ry = round(y);
  if (abs(y - ry) < 1e-6) {
    let p = pow(-x, ry);
    let is_odd = abs(ry - 2.0 * floor(ry * 0.5)) > 0.5;
    return select(p, -p, is_odd);
  }
  return 0.0;
}

fn dctl_expf(x: f32) -> f32 { return exp(x); }
fn dctl_exp2f(x: f32) -> f32 { return exp2(x); }
fn dctl_exp10f(x: f32) -> f32 { return exp2(x * 3.321928094887362); }
fn dctl_logf(x: f32) -> f32 { return log(x); }
fn dctl_log2f(x: f32) -> f32 { return log2(x); }
fn dctl_log10f(x: f32) -> f32 { return log2(x) * 0.3010299956639812; }
fn dctl_sqrtf(x: f32) -> f32 { return sqrt(max(0.0, x)); }
fn dctl_rsqrtf(x: f32) -> f32 { return inverseSqrt(max(1e-30, x)); }
fn dctl_fmaxf(a: f32, b: f32) -> f32 { return max(a, b); }
fn dctl_fminf(a: f32, b: f32) -> f32 { return min(a, b); }
fn dctl_fabs(x: f32) -> f32 { return abs(x); }
fn dctl_floorf(x: f32) -> f32 { return floor(x); }
fn dctl_ceilf(x: f32) -> f32 { return ceil(x); }
fn dctl_round(x: f32) -> f32 { return round(x); }
fn dctl_truncf(x: f32) -> f32 { return trunc(x); }
fn dctl_fmod(x: f32, y: f32) -> f32 {
  if (y == 0.0) { return 0.0; }
  return x - trunc(x / y) * y;
}
fn dctl_sinf(x: f32) -> f32 { return sin(x); }
fn dctl_cosf(x: f32) -> f32 { return cos(x); }
fn dctl_tanf(x: f32) -> f32 { return tan(x); }
fn dctl_asinf(x: f32) -> f32 { return asin(clamp(x, -1.0, 1.0)); }
fn dctl_acosf(x: f32) -> f32 { return acos(clamp(x, -1.0, 1.0)); }
fn dctl_atanf(x: f32) -> f32 { return atan(x); }
fn dctl_atan2f(y: f32, x: f32) -> f32 {
  if (x == 0.0 && y == 0.0) { return 0.0; }
  return atan2(y, x);
}
fn dctl_sinhf(x: f32) -> f32 { return sinh(x); }
fn dctl_coshf(x: f32) -> f32 { return cosh(x); }
fn dctl_tanhf(x: f32) -> f32 { return tanh(clamp(x, -20.0, 20.0)); }
fn dctl_clampf(x: f32, lo: f32, hi: f32) -> f32 { return clamp(x, lo, hi); }
fn dctl_saturatef(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn dctl_copysignf(x: f32, y: f32) -> f32 { return select(abs(x), -abs(x), y < 0.0); }
fn dctl_hypotf(x: f32, y: f32) -> f32 { return sqrt(x * x + y * y); }
fn dctl_fdimf(x: f32, y: f32) -> f32 { return max(x - y, 0.0); }
fn dctl_fmaf(a: f32, b: f32, c: f32) -> f32 { return fma(a, b, c); }
fn dctl_mix_f(a: f32, b: f32, t: f32) -> f32 { return mix(a, b, t); }
fn dctl_mix_v2(a: vec2<f32>, b: vec2<f32>, t: f32) -> vec2<f32> { return mix(a, b, t); }
fn dctl_mix_v3(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> { return mix(a, b, t); }
fn dctl_mix_v4(a: vec4<f32>, b: vec4<f32>, t: f32) -> vec4<f32> { return mix(a, b, t); }

fn dctl_tex2d(tex_ch: i32, x: i32, y: i32) -> f32 {
  let dims = vec2<i32>(textureDimensions(dctl_input_tex));
  let cx = clamp(x, 0, dims.x - 1);
  let cy = clamp(y, 0, dims.y - 1);
  let px = textureLoad(dctl_input_tex, vec2<i32>(cx, cy), 0);
  switch (tex_ch) {
    case 0: { return px.x; }
    case 1: { return px.y; }
    case 2: { return px.z; }
    default: { return px.w; }
  }
}
`.trim();
