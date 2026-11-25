import type { Mat3, Vec3 } from './types.ts';

export interface Chromaticities {
  rx: number; ry: number;
  gx: number; gy: number;
  bx: number; by: number;
  wx: number; wy: number;
}

export const WHITE_D65: readonly [number, number] = [0.3127, 0.3290];
export const WHITE_ACES_D60: readonly [number, number] = [0.32168, 0.33767];

export const PRIMARIES: Record<string, Chromaticities> = {
  ap0: {
    rx: 0.7347, ry: 0.2653,
    gx: 0.0, gy: 1.0,
    bx: 0.0001, by: -0.0770,
    wx: WHITE_ACES_D60[0], wy: WHITE_ACES_D60[1],
  },
  ap1: {
    rx: 0.713, ry: 0.293,
    gx: 0.165, gy: 0.830,
    bx: 0.128, by: 0.044,
    wx: WHITE_ACES_D60[0], wy: WHITE_ACES_D60[1],
  },
  rec709: {
    rx: 0.64, ry: 0.33,
    gx: 0.30, gy: 0.60,
    bx: 0.15, by: 0.06,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
  p3d65: {
    rx: 0.680, ry: 0.320,
    gx: 0.265, gy: 0.690,
    bx: 0.150, by: 0.060,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
  rec2020: {
    rx: 0.708, ry: 0.292,
    gx: 0.170, gy: 0.797,
    bx: 0.131, by: 0.046,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
  dwg: {
    rx: 0.8000, ry: 0.3130,
    gx: 0.1682, gy: 0.9877,
    bx: 0.0790, by: -0.1155,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
  awg3: {
    rx: 0.6840, ry: 0.3130,
    gx: 0.2210, gy: 0.8480,
    bx: 0.0861, by: -0.1020,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
  awg4: {
    rx: 0.7347, ry: 0.2653,
    gx: 0.1424, gy: 0.8576,
    bx: 0.0991, by: -0.0308,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
  rwg: {
    rx: 0.780308, ry: 0.304253,
    gx: 0.121595, gy: 1.493994,
    bx: 0.095612, by: -0.084589,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
  sgamut3cine: {
    rx: 0.766, ry: 0.275,
    gx: 0.225, gy: 0.800,
    bx: 0.089, by: -0.087,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
  vgamut: {
    rx: 0.730, ry: 0.280,
    gx: 0.165, gy: 0.840,
    bx: 0.100, by: -0.030,
    wx: WHITE_D65[0], wy: WHITE_D65[1],
  },
};

export const MAT3_IDENTITY: Mat3 = [
  1, 0, 0,
  0, 1, 0,
  0, 0, 1,
];

// Official CIE CAT02 cone response matrix (used by ACES & OpenDRT)
const M_CAT02: Mat3 = [
  0.7328, 0.4296, -0.1624,
  -0.7036, 1.6975, 0.0061,
  0.0030, 0.0136, 0.9834,
];

export function mulMat3(a: Mat3, b: Mat3): Mat3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],

    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],

    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

export function mulMat3Vec3(m: Mat3, v: Vec3): Vec3 {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

export function invertMat3(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-18) {
    throw new Error('Singular 3x3 color matrix');
  }
  const invDet = 1 / det;
  return [
    A * invDet, D * invDet, G * invDet,
    B * invDet, E * invDet, H * invDet,
    C * invDet, F * invDet, I * invDet,
  ];
}

function xyToXYZ(x: number, y: number): Vec3 {
  return [x / y, 1, (1 - x - y) / y];
}

/**
 * Derive exact 3x3 RGB -> CIE XYZ matrix from primary chromaticities and whitepoint.
 */
export function rgbToXyzMatrix(p: Chromaticities): Mat3 {
  const Xr = p.rx / p.ry;
  const Yr = 1;
  const Zr = (1 - p.rx - p.ry) / p.ry;

  const Xg = p.gx / p.gy;
  const Yg = 1;
  const Zg = (1 - p.gx - p.gy) / p.gy;

  const Xb = p.bx / p.by;
  const Yb = 1;
  const Zb = (1 - p.bx - p.by) / p.by;

  const M: Mat3 = [
    Xr, Xg, Xb,
    Yr, Yg, Yb,
    Zr, Zg, Zb,
  ];
  const W = xyToXYZ(p.wx, p.wy);
  const S = mulMat3Vec3(invertMat3(M), W);

  return [
    S[0] * Xr, S[1] * Xg, S[2] * Xb,
    S[0] * Yr, S[1] * Yg, S[2] * Yb,
    S[0] * Zr, S[1] * Zg, S[2] * Zb,
  ];
}

/**
 * Compute CAT02 chromatic adaptation matrix between two CIE xy whitepoints.
 */
export function cat02Matrix(
  srcWhite: readonly [number, number],
  dstWhite: readonly [number, number],
): Mat3 {
  if (srcWhite[0] === dstWhite[0] && srcWhite[1] === dstWhite[1]) {
    return MAT3_IDENTITY;
  }
  const srcXYZ = xyToXYZ(srcWhite[0], srcWhite[1]);
  const dstXYZ = xyToXYZ(dstWhite[0], dstWhite[1]);
  const srcCone = mulMat3Vec3(M_CAT02, srcXYZ);
  const dstCone = mulMat3Vec3(M_CAT02, dstXYZ);
  const scale: Mat3 = [
    dstCone[0] / srcCone[0], 0, 0,
    0, dstCone[1] / srcCone[1], 0,
    0, 0, dstCone[2] / srcCone[2],
  ];
  return mulMat3(invertMat3(M_CAT02), mulMat3(scale, M_CAT02));
}

/**
 * Compute exact 3x3 conversion matrix from source gamut to destination gamut
 * using CAT02 chromatic adaptation when whitepoints differ.
 */
export function gamutConversionMatrix(
  src: Chromaticities,
  dst: Chromaticities,
): Mat3 {
  const srcToXyz = rgbToXyzMatrix(src);
  const cat = cat02Matrix([src.wx, src.wy], [dst.wx, dst.wy]);
  const xyzToDst = invertMat3(rgbToXyzMatrix(dst));
  return mulMat3(xyzToDst, mulMat3(cat, srcToXyz));
}

// Precomputed canonical working-space conversion matrices
export const MAT_AP0_TO_AP1: Mat3 = gamutConversionMatrix(PRIMARIES.ap0!, PRIMARIES.ap1!);
export const MAT_AP1_TO_AP0: Mat3 = gamutConversionMatrix(PRIMARIES.ap1!, PRIMARIES.ap0!);
export const MAT_AP1_TO_DWG: Mat3 = gamutConversionMatrix(PRIMARIES.ap1!, PRIMARIES.dwg!);
export const MAT_DWG_TO_AP1: Mat3 = gamutConversionMatrix(PRIMARIES.dwg!, PRIMARIES.ap1!);
export const MAT_AP0_TO_DWG: Mat3 = gamutConversionMatrix(PRIMARIES.ap0!, PRIMARIES.dwg!);
export const MAT_DWG_TO_AP0: Mat3 = gamutConversionMatrix(PRIMARIES.dwg!, PRIMARIES.ap0!);
export const MAT_AP1_TO_XYZ_D65: Mat3 = mulMat3(
  cat02Matrix(WHITE_ACES_D60, WHITE_D65),
  rgbToXyzMatrix(PRIMARIES.ap1!),
);
