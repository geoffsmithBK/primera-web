import { describe, expect, it } from 'vitest';
import {
  decodeExrImage,
  decodeStillImage,
  encodeExrImage,
  floatToHalf,
  halfToFloat,
} from './index.ts';

describe('@primera/engine OpenEXR codec', () => {
  it('converts IEEE 754 binary16 half-floats accurately across HDR, subnormals, and negatives', () => {
    const cases = [0, 0.18, 1.0, -0.025, 12.5, 64.25, 1024.0, 65504.0, 0.00003];
    for (const v of cases) {
      const h = floatToHalf(v);
      const back = halfToFloat(h);
      const relErr = Math.abs(v) > 1e-4 ? Math.abs(back - v) / Math.abs(v) : Math.abs(back - v);
      expect(relErr).toBeLessThan(0.002);
    }
    // Overflow finite value clamps safely to 65504 instead of Infinity
    expect(halfToFloat(floatToHalf(999999))).toBe(65504);
    expect(halfToFloat(floatToHalf(-999999))).toBe(-65504);
  });

  it('round-trips 16-bit half-float ZIP OpenEXR with ACES2065-1 metadata and HDR values', () => {
    const width = 20;
    const height = 18; // spans multiple 16-scanline ZIP blocks (16 + 2)
    const src = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const off = (y * width + x) * 4;
        src[off + 0] = -0.05 + (x / width) * 16.0;
        src[off + 1] = 0.18 * Math.pow(2, (y - 9) * 0.5);
        src[off + 2] = (x + y) / (width + height);
        src[off + 3] = 1.0;
      }
    }

    const encoded = encodeExrImage(width, height, src, {
      bitDepth: 16,
      compression: 'zip',
      colorSpace: 'aces2065_1',
    });

    const decoded = decodeStillImage(encoded, 'plate_ap0.exr');
    expect(decoded.format).toBe('exr');
    expect(decoded.bitDepth).toBe(16);
    expect(decoded.isFloat).toBe(true);
    expect(decoded.width).toBe(width);
    expect(decoded.height).toBe(height);
    expect(decoded.exrColorSpaceHint).toBe('aces2065_1');

    for (let i = 0; i < width * height; i++) {
      for (let c = 0; c < 3; c++) {
        const expected = halfToFloat(floatToHalf(src[i * 4 + c]!));
        expect(decoded.data[i * 4 + c]).toBeCloseTo(expected, 5);
      }
      expect(decoded.data[i * 4 + 3]).toBe(1.0);
    }
  });

  it('round-trips 32-bit float OpenEXR (uncompressed & ZIPS) bit-accurately with ACEScg chromaticities', () => {
    const width = 8;
    const height = 6;
    const src = new Float32Array(width * height * 4);
    for (let i = 0; i < width * height; i++) {
      src[i * 4 + 0] = -0.12345 + i * 0.5;
      src[i * 4 + 1] = 0.1800001 + i * 0.01;
      src[i * 4 + 2] = 42.75 - i * 0.25;
      src[i * 4 + 3] = 0.5 + (i % 5) * 0.1;
    }

    for (const compression of ['none', 'zips'] as const) {
      const encoded = encodeExrImage(width, height, src, {
        bitDepth: 32,
        compression,
        includeAlpha: true,
        colorSpace: 'acescg',
      });
      const decoded = decodeExrImage(encoded, `test_${compression}.exr`);
      expect(decoded.bitDepth).toBe(32);
      expect(decoded.channels).toBe(4);
      expect(decoded.exrColorSpaceHint).toBe('acescg');
      for (let i = 0; i < src.length; i++) {
        expect(decoded.data[i]).toBeCloseTo(src[i]!, 6);
      }
    }
  });

  it('reports a clear diagnostic for unsupported EXR compression modes like PIZ or DWAA', () => {
    const base = encodeExrImage(2, 2, new Float32Array(2 * 2 * 4), {
      bitDepth: 16,
      compression: 'none',
    });
    // Locate the `compression\0compression\0` attribute and patch value byte from 0 (NONE) to 4 (PIZ)
    const sig = new TextEncoder().encode('compression\0compression\0');
    let idx = -1;
    for (let i = 0; i <= base.length - sig.length; i++) {
      let ok = true;
      for (let j = 0; j < sig.length; j++) {
        if (base[i + j] !== sig[j]) {
          ok = false;
          break;
        }
      }
      if (ok) {
        idx = i + sig.length + 4; // skip int32 size
        break;
      }
    }
    expect(idx).toBeGreaterThan(0);
    const patched = new Uint8Array(base);
    patched[idx] = 4; // PIZ
    expect(() => decodeExrImage(patched)).toThrow(/Unsupported OpenEXR compression "PIZ"/);
  });
});
