import type { InputTransferId } from './types.ts';

// ── sRGB IEC 61966-2-1 Piece-wise Transfer ───────────────────────────────────
export function srgbToLinear(x: number): number {
  const ax = Math.abs(x);
  const lin =
    ax <= 0.04045 ? ax / 12.92 : Math.pow((ax + 0.055) / 1.055, 2.4);
  return x < 0 ? -lin : lin;
}

export function linearToSrgb(x: number): number {
  const ax = Math.abs(x);
  const enc =
    ax <= 0.0031308
      ? ax * 12.92
      : 1.055 * Math.pow(ax, 1 / 2.4) - 0.055;
  return x < 0 ? -enc : enc;
}

// ── Pure Power 2.4 (Rec.709 / BT.1886) ───────────────────────────────────────
export function gamma24ToLinear(x: number): number {
  return x < 0 ? -Math.pow(-x, 2.4) : Math.pow(x, 2.4);
}

export function linearToGamma24(x: number): number {
  return x < 0 ? -Math.pow(-x, 1 / 2.4) : Math.pow(x, 1 / 2.4);
}

// ── ACEScct (ACES S-2016-001) ────────────────────────────────────────────────
const ACESCCT_LIN_CUT = 0.0078125;
const ACESCCT_LOG_CUT = 0.155251141552511;
const ACESCCT_SLOPE = 10.5402377416545;
const ACESCCT_OFFSET = 0.0729055341958355;

export function linearToAcescct(x: number): number {
  return x > ACESCCT_LIN_CUT
    ? (Math.log2(x) + 9.72) / 17.52
    : ACESCCT_SLOPE * x + ACESCCT_OFFSET;
}

export function acescctToLinear(x: number): number {
  return x > ACESCCT_LOG_CUT
    ? Math.pow(2, x * 17.52 - 9.72)
    : (x - ACESCCT_OFFSET) / ACESCCT_SLOPE;
}

// ── DaVinci Intermediate ─────────────────────────────────────────────────────
const DI_A = 0.0075;
const DI_B = 7.0;
const DI_C = 0.07329248;
const DI_M = 10.44426855;
const DI_LIN_CUT = 0.00262409;
const DI_LOG_CUT = 0.02740668;

export function linearToDi(x: number): number {
  return x <= DI_LIN_CUT ? x * DI_M : DI_C * (Math.log2(x + DI_A) + DI_B);
}

export function diToLinear(x: number): number {
  return x <= DI_LOG_CUT ? x / DI_M : Math.pow(2, x / DI_C - DI_B) - DI_A;
}

// ── ARRI LogC3 (EI800) ───────────────────────────────────────────────────────
export function logc3ToLinear(x: number): number {
  const cut = 5.367655 * 0.010591 + 0.092809;
  return x > cut
    ? (Math.pow(10, (x - 0.385537) / 0.24719) - 0.052272) / 5.555556
    : (x - 0.092809) / 5.367655;
}

// ── ARRI LogC4 ───────────────────────────────────────────────────────────────
export function logc4ToLinear(x: number): number {
  const a = (262144 - 16) / 117.45;
  const b = (1023 - 95) / 1023;
  const c = 95 / 1023;
  const s = (7 * Math.LN2 * Math.pow(2, 7 - (14 * c) / b)) / (a * b);
  const t = (Math.pow(2, 14 * (-c / b) + 6) - 64) / a;
  return x >= 0
    ? (Math.pow(2, 14 * ((x - c) / b) + 6) - 64) / a
    : x * s + t;
}

// ── RED Log3G10 ──────────────────────────────────────────────────────────────
export function redlog3g10ToLinear(x: number): number {
  return x < 0
    ? x / 15.1927 - 0.01
    : (Math.pow(10, x / 0.224282) - 1) / 155.975327 - 0.01;
}

// ── Sony S-Log3 ──────────────────────────────────────────────────────────────
export function slog3ToLinear(x: number): number {
  const cut = 171.2102946929 / 1023;
  return x >= cut
    ? Math.pow(10, (x * 1023 - 420) / 261.5) * 0.19 - 0.01
    : ((x * 1023 - 95) * 0.01125) / (171.2102946929 - 95);
}

// ── Panasonic V-Log ──────────────────────────────────────────────────────────
export function vlogToLinear(x: number): number {
  return x < 0.181
    ? (x - 0.125) / 5.6
    : Math.pow(10, (x - 0.598206) / 0.241514) - 0.00873;
}

// ── Apple Log (Official Apple Log Profile Whitepaper) ────────────────────────
const APPLE_R0 = -0.05641088;
const APPLE_RT = 0.01;
const APPLE_C = 47.28711236;
const APPLE_BETA = 0.00964052;
const APPLE_GAMMA = 0.08550479;
const APPLE_DELTA = 0.69336945;
const APPLE_PT = APPLE_C * (APPLE_RT - APPLE_R0) * (APPLE_RT - APPLE_R0);

export function appleLogToLinear(p: number): number {
  if (p >= APPLE_PT) {
    return Math.pow(2, (p - APPLE_DELTA) / APPLE_GAMMA) - APPLE_BETA;
  }
  if (p >= 0) {
    return Math.sqrt(p / APPLE_C) + APPLE_R0;
  }
  return APPLE_R0;
}

export function linearizeInputChannel(x: number, tf: InputTransferId): number {
  switch (tf) {
    case 'linear': return x;
    case 'srgb': return srgbToLinear(x);
    case 'gamma24': return gamma24ToLinear(x);
    case 'acescct': return acescctToLinear(x);
    case 'di': return diToLinear(x);
    case 'logc3': return logc3ToLinear(x);
    case 'logc4': return logc4ToLinear(x);
    case 'redlog3g10': return redlog3g10ToLinear(x);
    case 'slog3': return slog3ToLinear(x);
    case 'vlog': return vlogToLinear(x);
    case 'apple_log': return appleLogToLinear(x);
  }
}

/**
 * Re-encode OpenDRT pure-power output (2.2 or 2.4) to exact IEC piece-wise sRGB TRC
 * for macOS ColorSync / WebGPU canvas / PNG physical-light parity.
 */
export function openDrtPowerToPiecewiseSrgb(
  code: number,
  openDrtGamma: number,
): number {
  if (code <= 0) return 0;
  if (code >= 1) return 1;
  const linear = Math.pow(code, openDrtGamma);
  return Math.min(1, Math.max(0, linearToSrgb(linear)));
}
