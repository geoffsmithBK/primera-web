import { describe, expect, it } from 'vitest';
import {
  acescctToLinear,
  appleLogToLinear,
  applyIdtCpu,
  diToLinear,
  IDT_LIST,
  linearToAcescct,
  linearToDi,
  linearToSrgb,
  logc3ToLinear,
  logc4ToLinear,
  MAT_AP0_TO_AP1,
  MAT_AP1_TO_AP0,
  MAT_AP1_TO_XYZ_D65,
  mulMat3,
  mulMat3Vec3,
  openDrtPowerToPiecewiseSrgb,
  redlog3g10ToLinear,
  slog3ToLinear,
  srgbToLinear,
  vlogToLinear,
} from './index.ts';

describe('@primera/color colorimetry & IDTs', () => {
  it('derives AP1->XYZ(D65, CAT02) matching OpenDRT.dctl exact matrix', () => {
    // OpenDRT.dctl line 230: matrix_ap1_to_xyz
    const openDrtAp1ToXyz = [
      0.652418717671912951, 0.127179925537538263, 0.170857283842220459,
      0.268064059194271287, 0.672464478992617742, 0.0594714618131108388,
      -0.0054699285104975676, 0.00518279997697511721, 1.08934487929340107,
    ];
    for (let i = 0; i < 9; i++) {
      expect(MAT_AP1_TO_XYZ_D65[i]).toBeCloseTo(openDrtAp1ToXyz[i]!, 4);
    }
  });

  it('round-trips AP0 <-> AP1 with < 1e-12 error', () => {
    const prod = mulMat3(MAT_AP0_TO_AP1, MAT_AP1_TO_AP0);
    expect(prod[0]).toBeCloseTo(1, 12);
    expect(prod[4]).toBeCloseTo(1, 12);
    expect(prod[8]).toBeCloseTo(1, 12);
    expect(prod[1]).toBeCloseTo(0, 12);
    expect(prod[3]).toBeCloseTo(0, 12);
  });

  it('round-trips ACEScg <-> ACEScct and DWG <-> DaVinci Intermediate across full dynamic range', () => {
    const samples = [-0.01, 0.0, 0.001, 0.0078125, 0.18, 1.0, 16.0, 100.0];
    for (const s of samples) {
      expect(acescctToLinear(linearToAcescct(s))).toBeCloseTo(s, 6);
      expect(diToLinear(linearToDi(s))).toBeCloseTo(s, 5);
    }
    // ACEScct mid-grey (0.18 linear) is ~0.413588
    expect(linearToAcescct(0.18)).toBeCloseTo(0.413588, 5);
    // DaVinci Intermediate mid-grey (0.18 linear) is ~0.336043
    expect(linearToDi(0.18)).toBeCloseTo(0.336043, 5);
  });

  it('round-trips sRGB piece-wise transfer and preserves neutrals across all 14 IDTs', () => {
    for (const v of [0, 0.001, 0.0031308, 0.18, 0.5, 1.0]) {
      expect(srgbToLinear(linearToSrgb(v))).toBeCloseTo(v, 7);
    }

    // All 14 IDT matrices must map neutral white [1, 1, 1] -> [1, 1, 1] in both ACEScg & DWG
    for (const idt of IDT_LIST) {
      const wAces = mulMat3Vec3(idt.toAcescg, [1, 1, 1]);
      expect(wAces[0]).toBeCloseTo(1, 5);
      expect(wAces[1]).toBeCloseTo(1, 5);
      expect(wAces[2]).toBeCloseTo(1, 5);

      const wDwg = mulMat3Vec3(idt.toDwgLinear, [1, 1, 1]);
      expect(wDwg[0]).toBeCloseTo(1, 5);
      expect(wDwg[1]).toBeCloseTo(1, 5);
      expect(wDwg[2]).toBeCloseTo(1, 5);
    }
  });

  it('maps camera log 18% mid-grey codes accurately to ~0.18 linear', () => {
    expect(logc3ToLinear(0.391007)).toBeCloseTo(0.18, 3);
    expect(logc4ToLinear(0.278396)).toBeCloseTo(0.18, 3);
    expect(redlog3g10ToLinear(0.333333)).toBeCloseTo(0.18, 2);
    expect(slog3ToLinear(420 / 1023)).toBeCloseTo(0.18, 3);
    expect(vlogToLinear(0.423311)).toBeCloseTo(0.18, 3);
    expect(appleLogToLinear(0.488272)).toBeCloseTo(0.18, 3);
  });

  it('evaluates sRGB Texture IDT on 18% sRGB grey and remaps OpenDRT 2.2 power to piece-wise sRGB', () => {
    const srgbMid = linearToSrgb(0.18);
    const acescg = applyIdtCpu([srgbMid, srgbMid, srgbMid], 'srgb_texture', 'acescg');
    expect(acescg[0]).toBeCloseTo(0.18, 5);
    expect(acescg[1]).toBeCloseTo(0.18, 5);
    expect(acescg[2]).toBeCloseTo(0.18, 5);

    // Shadow toe check: OpenDRT pure 2.2 code 0.071 (~0.003 linear) maps to ~0.039 in piece-wise sRGB
    const openDrtCode = Math.pow(0.003, 1 / 2.2);
    const remapped = openDrtPowerToPiecewiseSrgb(openDrtCode, 2.2);
    expect(remapped).toBeCloseTo(0.003 * 12.92, 4);
    expect(openDrtPowerToPiecewiseSrgb(0, 2.2)).toBe(0);
    expect(openDrtPowerToPiecewiseSrgb(1, 2.2)).toBe(1);
  });
});
