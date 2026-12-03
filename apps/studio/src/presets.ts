import { encodeCubeLut, type DecodedImage } from '@primera/engine';
import primeraSource from '@primera/dctl-wgsl/fixtures/primera/Primera.dctl?raw';
import primeraHueSource from '@primera/dctl-wgsl/fixtures/primera/PrimeraHue.dctl?raw';
import primeraSplitSource from '@primera/dctl-wgsl/fixtures/primera/PrimeraSplit.dctl?raw';
import primeraSkinSource from '@primera/dctl-wgsl/fixtures/primera/PrimeraSkin.dctl?raw';
import openDrtSource from '@primera/dctl-wgsl/fixtures/opendrt/OpenDRT.dctl?raw';

export type LutPresetId = 'none' | 'kodak_2383' | 'bleach_bypass' | 'golden_hour';

export interface LutPreset {
  id: LutPresetId;
  shortLabel: string;
  label: string;
  fileName: string | null;
  getCubeText: () => string | null;
}

function buildProceduralCubeLut(
  title: string,
  size: number,
  transform: (r: number, g: number, b: number) => [number, number, number],
): string {
  const data = new Float32Array(size * size * size * 3);
  const denom = size - 1;
  let off = 0;
  for (let b = 0; b < size; b++) {
    const bv = b / denom;
    for (let g = 0; g < size; g++) {
      const gv = g / denom;
      for (let r = 0; r < size; r++) {
        const rv = r / denom;
        const [or, og, ob] = transform(rv, gv, bv);
        data[off++] = or;
        data[off++] = og;
        data[off++] = ob;
      }
    }
  }
  return encodeCubeLut({ title, size, data, channels: 3, precision: 6 });
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function smoothScurve(x: number, pivot: number, strength: number): number {
  const d = x - pivot;
  return clamp01(x + strength * d * (1 - Math.abs(d * 2)) * 0.55);
}

const lutTextCache = new Map<LutPresetId, string>();

function cachedLut(id: LutPresetId, builder: () => string): string {
  const hit = lutTextCache.get(id);
  if (hit) return hit;
  const built = builder();
  lutTextCache.set(id, built);
  return built;
}

export const LUT_PRESETS: readonly LutPreset[] = [
  {
    id: 'none',
    shortLabel: 'None',
    label: '3D LUT (Pass-Through)',
    fileName: null,
    getCubeText: () => null,
  },
  {
    id: 'kodak_2383',
    shortLabel: '2383',
    label: '2383 Print (Log)',
    fileName: 'Primera_2383_Log.cube',
    getCubeText: () =>
      cachedLut('kodak_2383', () =>
        buildProceduralCubeLut('Primera 2383 Print (Log)', 17, (r, g, b) => {
          const luma = 0.272229 * r + 0.674082 * g + 0.053689 * b;
          // Filmic log S-curve around 18% mid-grey in ACEScct (~0.413)
          const cr = smoothScurve(r, 0.413, 0.36);
          const cg = smoothScurve(g, 0.413, 0.34);
          const cb = smoothScurve(b, 0.413, 0.38);
          // Subtle teal shadows + warm highlights split
          const sh = Math.pow(clamp01(1 - luma * 1.9), 2);
          const hi = Math.pow(clamp01((luma - 0.42) * 1.7), 1.6);
          const sr = cr - 0.014 * sh + 0.022 * hi;
          const sg = cg + 0.004 * sh + 0.008 * hi;
          const sb = cb + 0.018 * sh - 0.024 * hi;
          // Mild print density saturation
          const lm = 0.272229 * sr + 0.674082 * sg + 0.053689 * sb;
          const sat = 1.09;
          return [
            clamp01(lm + (sr - lm) * sat),
            clamp01(lm + (sg - lm) * sat),
            clamp01(lm + (sb - lm) * sat),
          ];
        }),
      ),
  },
  {
    id: 'bleach_bypass',
    shortLabel: 'Bleach',
    label: 'Bleach Bypass (Log)',
    fileName: 'Primera_BleachBypass_Log.cube',
    getCubeText: () =>
      cachedLut('bleach_bypass', () =>
        buildProceduralCubeLut('Primera Bleach Bypass (Log)', 17, (r, g, b) => {
          const cr = smoothScurve(r, 0.413, 0.62);
          const cg = smoothScurve(g, 0.413, 0.62);
          const cb = smoothScurve(b, 0.413, 0.64);
          const lm = 0.272229 * cr + 0.674082 * cg + 0.053689 * cb;
          const sat = 0.46;
          return [
            clamp01(lm + (cr - lm) * sat - 0.006),
            clamp01(lm + (cg - lm) * sat - 0.002),
            clamp01(lm + (cb - lm) * sat + 0.008),
          ];
        }),
      ),
  },
  {
    id: 'golden_hour',
    shortLabel: 'Golden',
    label: 'Warm Golden (Log)',
    fileName: 'Primera_WarmGolden_Log.cube',
    getCubeText: () =>
      cachedLut('golden_hour', () =>
        buildProceduralCubeLut('Primera Warm Golden (Log)', 17, (r, g, b) => {
          const luma = 0.272229 * r + 0.674082 * g + 0.053689 * b;
          const mid = Math.sin(clamp01(luma) * Math.PI);
          const sh = Math.pow(clamp01(1 - luma * 2.2), 2);
          return [
            clamp01(r + 0.028 * mid - 0.006 * sh),
            clamp01(g + 0.011 * mid),
            clamp01(b - 0.026 * mid + 0.014 * sh),
          ];
        }),
      ),
  },
];

export type PrimeraPresetId =
  | 'primera'
  | 'primera_hue'
  | 'primera_split'
  | 'primera_skin';

export interface DctlPreset {
  id: PrimeraPresetId;
  shortLabel: string;
  label: string;
  source: string;
  /** Default overrides when instantiated in an ACEScct working space */
  defaultParamsAcescct: Record<string, number>;
  /** Default overrides when instantiated in a DaVinci Intermediate working space */
  defaultParamsDi: Record<string, number>;
}

export const PRIMERA_PRESETS: readonly DctlPreset[] = [
  {
    id: 'primera',
    shortLabel: 'Primera',
    label: 'Primera (Primary)',
    source: primeraSource,
    defaultParamsAcescct: { p_tf: 4 },
    defaultParamsDi: { p_tf: 5 },
  },
  {
    id: 'primera_hue',
    shortLabel: 'Hue',
    label: 'PrimeraHue (Tetra)',
    source: primeraHueSource,
    defaultParamsAcescct: {},
    defaultParamsDi: {},
  },
  {
    id: 'primera_split',
    shortLabel: 'Split',
    label: 'PrimeraSplit (Split Tone)',
    source: primeraSplitSource,
    defaultParamsAcescct: { p_tf: 4 },
    defaultParamsDi: { p_tf: 5 },
  },
  {
    id: 'primera_skin',
    shortLabel: 'Skin',
    label: 'PrimeraSkin (Skintone)',
    source: primeraSkinSource,
    defaultParamsAcescct: {},
    defaultParamsDi: {},
  },
];

export const OPENDRT_PRESET = {
  id: 'opendrt',
  label: 'OpenDRT v1.1.0',
  source: openDrtSource,
  defaultParams: {
    in_gamut: 2, // i_ap1 (ACEScg) — auto-synced by executor
    in_oetf: 0, // ioetf_linear — auto-synced by executor
    tn_Lp: 100.0,
    tn_gb: 0.13,
    pt_hdr: 0.5,
    tn_Lg: 10.0,
    crv_enable: 0,
    look_preset: 0, // Standard
    tonescale_preset: 0, // USE LOOK PRESET
    _cwp: 0, // USE LOOK PRESET
    _cwp_lm: 0.25,
    display_encoding_preset: 1, // sRGB Display - 2.2 Power / Rec.709
  } as Record<string, number>,
};

/**
 * Generate a built-in scene-referred 32-bit float ACEScg calibration test still (1280x720)
 * featuring:
 *  - Top band: 13-stop logarithmic exposure step wedge (-6 to +6 stops around 0.18 mid-grey, up to 11.52 linear)
 *  - Middle band: realistic skin-tone luminance gradient + complementary teal/blue/warm backdrop
 *  - Bottom band: 12-patch color checker & continuous hue/saturation sweep for Vectorscope/Parade evaluation
 */
export function generateCalibrationStill(width = 1280, height = 720): DecodedImage {
  const data = new Float32Array(width * height * 4);

  // 12 color checker patches in ACEScg linear
  const patches: Array<[number, number, number]> = [
    [0.145, 0.088, 0.062], // Dark Skin
    [0.445, 0.295, 0.225], // Light Skin
    [0.115, 0.195, 0.345], // Blue Sky
    [0.102, 0.165, 0.072], // Foliage
    [0.225, 0.205, 0.425], // Blue Flower
    [0.155, 0.425, 0.385], // Bluish Green
    [0.540, 0.205, 0.032], // Orange
    [0.108, 0.125, 0.395], // Purplish Blue
    [0.455, 0.095, 0.128], // Moderate Red
    [0.138, 0.062, 0.185], // Purple
    [0.345, 0.495, 0.075], // Yellow Green
    [0.640, 0.385, 0.035], // Orange Yellow
  ];

  for (let y = 0; y < height; y++) {
    const yn = y / height;
    for (let x = 0; x < width; x++) {
      const xn = x / width;
      let r = 0.18;
      let g = 0.18;
      let b = 0.18;

      if (yn < 0.24) {
        // Top: 13-stop linear exposure wedge (-6 to +6 stops around 0.18)
        const step = Math.min(12, Math.floor(xn * 13));
        const stop = step - 6;
        const val = 0.18 * Math.pow(2, stop);
        r = val;
        g = val;
        b = val;
      } else if (yn < 0.64) {
        // Middle: smooth studio portrait/sphere scene (skin sphere + specular highlight + cool backdrop)
        const localY = (yn - 0.24) / 0.4;
        // Cool studio backdrop with soft radial falloff
        const bgGrad = 0.03 + 0.16 * (1 - localY * 0.65);
        r = bgGrad * 0.45;
        g = bgGrad * 0.85;
        b = bgGrad * 1.35;

        // Left warm key sphere (skin chromaticity in ACEScg)
        const aspect = width / height;
        const dx1 = (xn - 0.34) * aspect;
        const dy1 = (yn - 0.44);
        const rad1 = 0.165;
        const d1 = Math.sqrt(dx1 * dx1 + dy1 * dy1);
        if (d1 < rad1) {
          const nz = Math.sqrt(Math.max(0, 1 - (d1 / rad1) ** 2));
          const nx = dx1 / rad1;
          const ny = dy1 / rad1;
          const ndotl = Math.max(0.04, nx * -0.45 + ny * -0.45 + nz * 0.77);
          const spec = Math.pow(Math.max(0, nx * -0.25 + ny * -0.35 + nz * 0.9), 28) * 3.8;
          // Natural mid-skin albedo in ACEScg
          const shade = 0.06 + 0.85 * Math.pow(ndotl, 1.15);
          r = 0.48 * shade + spec;
          g = 0.29 * shade + spec * 0.94;
          b = 0.19 * shade + spec * 0.88;
        }

        // Right high-dynamic-range specular chrome/warm bulb sphere (peaks at ~8.0 linear!)
        const dx2 = (xn - 0.68) * aspect;
        const dy2 = (yn - 0.44);
        const rad2 = 0.145;
        const d2 = Math.sqrt(dx2 * dx2 + dy2 * dy2);
        if (d2 < rad2) {
          const nz = Math.sqrt(Math.max(0, 1 - (d2 / rad2) ** 2));
          const nx = dx2 / rad2;
          const ny = dy2 / rad2;
          const ndotl = Math.max(0.03, nx * -0.5 + ny * -0.4 + nz * 0.76);
          const spec = Math.pow(Math.max(0, nx * -0.3 + ny * -0.3 + nz * 0.9), 18) * 8.5;
          r = 0.55 * ndotl + spec * 1.05;
          g = 0.18 * ndotl + spec * 0.92;
          b = 0.08 * ndotl + spec * 0.75;
        }
      } else if (yn < 0.84) {
        // Color checker strip
        const idx = Math.min(patches.length - 1, Math.floor(xn * patches.length));
        const p = patches[idx]!;
        const localY = (yn - 0.64) / 0.2;
        const border =
          localY < 0.07 || localY > 0.93 || ((xn * patches.length) % 1) < 0.05 || ((xn * patches.length) % 1) > 0.95;
        if (border) {
          r = 0.025;
          g = 0.025;
          b = 0.025;
        } else {
          r = p[0];
          g = p[1];
          b = p[2];
        }
      } else {
        // Bottom: continuous hue rainbow at 0.22 exposure with saturation ramp vertically
        const localY = (yn - 0.84) / 0.16;
        const h = xn * 6;
        const sat = 0.15 + 0.85 * (1 - localY);
        const hi = Math.floor(h) % 6;
        const f = h - Math.floor(h);
        const base = 0.26;
        const p = base * (1 - sat);
        const q = base * (1 - sat * f);
        const t = base * (1 - sat * (1 - f));
        if (hi === 0) { r = base; g = t; b = p; }
        else if (hi === 1) { r = q; g = base; b = p; }
        else if (hi === 2) { r = p; g = base; b = t; }
        else if (hi === 3) { r = p; g = q; b = base; }
        else if (hi === 4) { r = t; g = p; b = base; }
        else { r = base; g = p; b = q; }
      }

      const off = (y * width + x) * 4;
      data[off] = r;
      data[off + 1] = g;
      data[off + 2] = b;
      data[off + 3] = 1.0;
    }
  }

  return {
    width,
    height,
    data,
    format: 'tiff',
    bitDepth: 32,
    channels: 4,
    isFloat: true,
    fileName: 'Calibration_ACEScg_32f.tif',
  };
}
