export interface ParsedCubeLut {
  title: string;
  kind: '3d' | '1d';
  size: number;
  domainMin: readonly [number, number, number];
  domainMax: readonly [number, number, number];
  /**
   * Tightly packed RGB float triplets:
   * - 3D LUT: `size^3 * 3` floats in standard `.cube` order (R fastest, G middle, B slowest)
   * - 1D LUT: `size * 3` floats
   */
  data: Float32Array;
}

export interface EncodeCubeLutOptions {
  title?: string;
  size: number;
  domainMin?: readonly [number, number, number];
  domainMax?: readonly [number, number, number];
  /**
   * Either tightly packed RGB (`size^3 * 3`) or RGBA (`size^3 * 4`) float array
   * in standard `.cube` order (R fastest, G middle, B slowest).
   */
  data: Float32Array;
  /** Number of channels per entry in `data` (default: auto-detected from length) */
  channels?: 3 | 4;
  /** Decimal precision for written float values (default: 6) */
  precision?: number;
}

/**
 * Parse an Adobe / DaVinci Resolve `.cube` 1D or 3D LUT text file.
 * Supports `TITLE`, `LUT_3D_SIZE`, `LUT_1D_SIZE`, `DOMAIN_MIN`, `DOMAIN_MAX`,
 * and Resolve's `LUT_3D_INPUT_RANGE` / `LUT_1D_INPUT_RANGE` directives.
 */
export function parseCubeLut(text: string, fallbackTitle = 'Untitled LUT'): ParsedCubeLut {
  let title = fallbackTitle;
  let size3d = 0;
  let size1d = 0;
  let domainMin: [number, number, number] = [0, 0, 0];
  let domainMax: [number, number, number] = [1, 1, 1];

  const rawLines = text.split(/\r?\n/);
  const values: number[] = [];

  for (let lineIdx = 0; lineIdx < rawLines.length; lineIdx++) {
    const raw = rawLines[lineIdx]!;
    // Strip inline `#` comments
    const commentPos = raw.indexOf('#');
    const line = (commentPos >= 0 ? raw.slice(0, commentPos) : raw).trim();
    if (line.length === 0) continue;

    // Fast path for numeric triplet lines (the vast majority of lines in a .cube file)
    const c0 = line.charCodeAt(0);
    if ((c0 >= 48 && c0 <= 57) || c0 === 45 || c0 === 43 || c0 === 46) {
      const parts = line.split(/\s+/);
      if (parts.length < 3) {
        throw new Error(`Invalid .cube RGB triplet at line ${lineIdx + 1}: "${line}"`);
      }
      const r = Number(parts[0]);
      const g = Number(parts[1]);
      const b = Number(parts[2]);
      if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
        throw new Error(`Non-finite LUT value at line ${lineIdx + 1}: "${line}"`);
      }
      values.push(r, g, b);
      continue;
    }

    const tokens = line.split(/\s+/);
    const keyword = tokens[0]!.toUpperCase();

    if (keyword === 'TITLE') {
      const rest = line.slice(tokens[0]!.length).trim();
      const unquoted =
        rest.length >= 2 &&
        ((rest.startsWith('"') && rest.endsWith('"')) ||
          (rest.startsWith("'") && rest.endsWith("'")))
          ? rest.slice(1, -1)
          : rest;
      if (unquoted.length > 0) {
        title = unquoted;
      }
    } else if (keyword === 'LUT_3D_SIZE') {
      const n = Number(tokens[1]);
      if (!Number.isInteger(n) || n < 2 || n > 256) {
        throw new Error(`Unsupported LUT_3D_SIZE at line ${lineIdx + 1}: "${tokens[1] ?? ''}"`);
      }
      size3d = n;
    } else if (keyword === 'LUT_1D_SIZE') {
      const n = Number(tokens[1]);
      if (!Number.isInteger(n) || n < 2 || n > 65536) {
        throw new Error(`Unsupported LUT_1D_SIZE at line ${lineIdx + 1}: "${tokens[1] ?? ''}"`);
      }
      size1d = n;
    } else if (keyword === 'DOMAIN_MIN') {
      if (tokens.length < 4) {
        throw new Error(`DOMAIN_MIN requires 3 floats at line ${lineIdx + 1}`);
      }
      domainMin = [Number(tokens[1]), Number(tokens[2]), Number(tokens[3])];
      if (!domainMin.every(Number.isFinite)) {
        throw new Error(`Invalid DOMAIN_MIN values at line ${lineIdx + 1}`);
      }
    } else if (keyword === 'DOMAIN_MAX') {
      if (tokens.length < 4) {
        throw new Error(`DOMAIN_MAX requires 3 floats at line ${lineIdx + 1}`);
      }
      domainMax = [Number(tokens[1]), Number(tokens[2]), Number(tokens[3])];
      if (!domainMax.every(Number.isFinite)) {
        throw new Error(`Invalid DOMAIN_MAX values at line ${lineIdx + 1}`);
      }
    } else if (keyword === 'LUT_3D_INPUT_RANGE' || keyword === 'LUT_1D_INPUT_RANGE') {
      if (tokens.length < 3) {
        throw new Error(`${keyword} requires 2 floats at line ${lineIdx + 1}`);
      }
      const lo = Number(tokens[1]);
      const hi = Number(tokens[2]);
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
        throw new Error(`Invalid ${keyword} values at line ${lineIdx + 1}`);
      }
      domainMin = [lo, lo, lo];
      domainMax = [hi, hi, hi];
    }
    // Ignore unrecognized metadata keywords (e.g. LUT_IN_VIDEO_RANGE) cleanly
  }

  if (size3d > 0 && size1d > 0) {
    throw new Error(
      'Combined 1D+3D shaper .cube files are not supported yet; provide a 3D or 1D .cube file.',
    );
  }
  if (size3d === 0 && size1d === 0) {
    throw new Error('Missing LUT_3D_SIZE or LUT_1D_SIZE header in .cube file');
  }

  const kind: '3d' | '1d' = size3d > 0 ? '3d' : '1d';
  const size = kind === '3d' ? size3d : size1d;
  const expectedTriplets = kind === '3d' ? size * size * size : size;
  const actualTriplets = values.length / 3;

  if (actualTriplets !== expectedTriplets) {
    throw new Error(
      `Expected ${expectedTriplets} RGB entries for ${kind.toUpperCase()} LUT size ${size}, found ${actualTriplets}`,
    );
  }

  for (let i = 0; i < 3; i++) {
    if (domainMax[i]! <= domainMin[i]!) {
      throw new Error(
        `Invalid .cube domain on channel ${i}: DOMAIN_MAX (${domainMax[i]}) must exceed DOMAIN_MIN (${domainMin[i]})`,
      );
    }
  }

  return {
    title,
    kind,
    size,
    domainMin,
    domainMax,
    data: new Float32Array(values),
  };
}

/**
 * Pack a parsed `.cube` LUT into 16-byte-aligned `vec4<f32>` RGBA floats
 * suitable for direct upload into a WebGPU `storage` buffer.
 */
export function packCubeLutVec4(lut: ParsedCubeLut): Float32Array {
  const count = lut.kind === '3d' ? lut.size * lut.size * lut.size : lut.size;
  const out = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    out[i * 4 + 0] = lut.data[i * 3 + 0]!;
    out[i * 4 + 1] = lut.data[i * 3 + 1]!;
    out[i * 4 + 2] = lut.data[i * 3 + 2]!;
    out[i * 4 + 3] = 1.0;
  }
  return out;
}

/**
 * Generate a 2D RGBA `Float32Array` identity lattice image of size
 * `(size * size) x size` where `x = g * size + r`, `y = b`.
 *
 * Linear pixel index `y * (size * size) + x = b * size^2 + g * size + r`
 * matches Adobe `.cube` R-fastest, G-middle, B-slowest ordering directly,
 * allowing any GPU DAG to bake a 3D LUT in a single compute pass.
 */
export function generateIdentityLatticeRgba(
  size: number,
  domainMin: readonly [number, number, number] = [0, 0, 0],
  domainMax: readonly [number, number, number] = [1, 1, 1],
): { width: number; height: number; data: Float32Array } {
  const width = size * size;
  const height = size;
  const data = new Float32Array(width * height * 4);
  const denom = Math.max(1, size - 1);

  const rSpan = domainMax[0] - domainMin[0];
  const gSpan = domainMax[1] - domainMin[1];
  const bSpan = domainMax[2] - domainMin[2];

  let off = 0;
  for (let b = 0; b < size; b++) {
    const bv = domainMin[2] + (b / denom) * bSpan;
    for (let g = 0; g < size; g++) {
      const gv = domainMin[1] + (g / denom) * gSpan;
      for (let r = 0; r < size; r++) {
        data[off++] = domainMin[0] + (r / denom) * rSpan;
        data[off++] = gv;
        data[off++] = bv;
        data[off++] = 1.0;
      }
    }
  }

  return { width, height, data };
}

/**
 * Serialize a 3D LUT table into standard Adobe / DaVinci Resolve `.cube` text.
 */
export function encodeCubeLut(options: EncodeCubeLutOptions): string {
  const {
    title = 'Primera Web Grade',
    size,
    domainMin = [0, 0, 0],
    domainMax = [1, 1, 1],
    data,
    precision = 6,
  } = options;

  const totalEntries = size * size * size;
  const channels: 3 | 4 =
    options.channels ?? (data.length === totalEntries * 4 ? 4 : 3);
  if (data.length < totalEntries * channels) {
    throw new Error(
      `Insufficient LUT data: expected at least ${totalEntries * channels} floats for size ${size} (${channels}ch), got ${data.length}`,
    );
  }

  const sanitizedTitle = title.replace(/[\r\n"]/g, ' ').trim() || 'Primera Web Grade';
  const lines: string[] = [
    '# Generated by Primera Web (32-bit float WebGPU pipeline)',
    `TITLE "${sanitizedTitle}"`,
    `DOMAIN_MIN ${domainMin[0].toFixed(precision)} ${domainMin[1].toFixed(precision)} ${domainMin[2].toFixed(precision)}`,
    `DOMAIN_MAX ${domainMax[0].toFixed(precision)} ${domainMax[1].toFixed(precision)} ${domainMax[2].toFixed(precision)}`,
    `LUT_3D_SIZE ${size}`,
    '',
  ];

  for (let i = 0; i < totalEntries; i++) {
    const base = i * channels;
    const r = Number.isFinite(data[base]!) ? data[base]! : 0;
    const g = Number.isFinite(data[base + 1]!) ? data[base + 1]! : 0;
    const b = Number.isFinite(data[base + 2]!) ? data[base + 2]! : 0;
    lines.push(`${r.toFixed(precision)} ${g.toFixed(precision)} ${b.toFixed(precision)}`);
  }

  return `${lines.join('\n')}\n`;
}

/**
 * Pure TypeScript reference evaluator for 1D linear and 3D tetrahedral / trilinear
 * `.cube` LUT interpolation (used for unit tests & GPU parity verification).
 */
export function evaluateCubeLutCpu(
  lut: ParsedCubeLut,
  rgb: readonly [number, number, number],
  mode: 'tetrahedral' | 'trilinear' = 'tetrahedral',
): [number, number, number] {
  const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
  const u0 = clamp01((rgb[0] - lut.domainMin[0]) / Math.max(1e-7, lut.domainMax[0] - lut.domainMin[0]));
  const u1 = clamp01((rgb[1] - lut.domainMin[1]) / Math.max(1e-7, lut.domainMax[1] - lut.domainMin[1]));
  const u2 = clamp01((rgb[2] - lut.domainMin[2]) / Math.max(1e-7, lut.domainMax[2] - lut.domainMin[2]));

  const maxIdx = lut.size - 1;

  if (lut.kind === '1d') {
    const sample1d = (u: number, ch: number): number => {
      const s = u * maxIdx;
      const i0 = Math.min(maxIdx, Math.floor(s));
      const i1 = Math.min(maxIdx, i0 + 1);
      const t = s - i0;
      const v0 = lut.data[i0 * 3 + ch]!;
      const v1 = lut.data[i1 * 3 + ch]!;
      return v0 + (v1 - v0) * t;
    };
    return [sample1d(u0, 0), sample1d(u1, 1), sample1d(u2, 2)];
  }

  const s = lut.size;
  const s2 = s * s;
  const load = (r: number, g: number, b: number): [number, number, number] => {
    const idx = (b * s2 + g * s + r) * 3;
    return [lut.data[idx]!, lut.data[idx + 1]!, lut.data[idx + 2]!];
  };

  const sx = u0 * maxIdx;
  const sy = u1 * maxIdx;
  const sz = u2 * maxIdx;

  const x0 = Math.min(maxIdx, Math.floor(sx));
  const y0 = Math.min(maxIdx, Math.floor(sy));
  const z0 = Math.min(maxIdx, Math.floor(sz));
  const x1 = Math.min(maxIdx, x0 + 1);
  const y1 = Math.min(maxIdx, y0 + 1);
  const z1 = Math.min(maxIdx, z0 + 1);

  const fx = sx - x0;
  const fy = sy - y0;
  const fz = sz - z0;

  if (mode === 'trilinear') {
    const lerp3 = (
      a: [number, number, number],
      b: [number, number, number],
      t: number,
    ): [number, number, number] => [
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
    ];
    const c00 = lerp3(load(x0, y0, z0), load(x1, y0, z0), fx);
    const c10 = lerp3(load(x0, y1, z0), load(x1, y1, z0), fx);
    const c01 = lerp3(load(x0, y0, z1), load(x1, y0, z1), fx);
    const c11 = lerp3(load(x0, y1, z1), load(x1, y1, z1), fx);
    return lerp3(lerp3(c00, c10, fy), lerp3(c01, c11, fy), fz);
  }

  // Exact 6-tetrahedra interpolation (Sakamoto / Resolve / OCIO)
  const c000 = load(x0, y0, z0);
  const c111 = load(x1, y1, z1);

  const combine = (
    w0: number,
    v0: [number, number, number],
    w1: number,
    v1: [number, number, number],
    w2: number,
    v2: [number, number, number],
    w3: number,
    v3: [number, number, number],
  ): [number, number, number] => [
    w0 * v0[0] + w1 * v1[0] + w2 * v2[0] + w3 * v3[0],
    w0 * v0[1] + w1 * v1[1] + w2 * v2[1] + w3 * v3[1],
    w0 * v0[2] + w1 * v1[2] + w2 * v2[2] + w3 * v3[2],
  ];

  if (fx >= fy) {
    if (fy >= fz) {
      return combine(
        1 - fx, c000,
        fx - fy, load(x1, y0, z0),
        fy - fz, load(x1, y1, z0),
        fz, c111,
      );
    }
    if (fx >= fz) {
      return combine(
        1 - fx, c000,
        fx - fz, load(x1, y0, z0),
        fz - fy, load(x1, y0, z1),
        fy, c111,
      );
    }
    return combine(
      1 - fz, c000,
      fz - fx, load(x0, y0, z1),
      fx - fy, load(x1, y0, z1),
      fy, c111,
    );
  } else {
    if (fx >= fz) {
      return combine(
        1 - fy, c000,
        fy - fx, load(x0, y1, z0),
        fx - fz, load(x1, y1, z0),
        fz, c111,
      );
    }
    if (fy >= fz) {
      return combine(
        1 - fy, c000,
        fy - fz, load(x0, y1, z0),
        fz - fx, load(x0, y1, z1),
        fx, c111,
      );
    }
    return combine(
      1 - fz, c000,
      fz - fy, load(x0, y0, z1),
      fy - fx, load(x0, y1, z1),
      fx, c111,
    );
  }
}
