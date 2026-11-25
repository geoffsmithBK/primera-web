import { describe, expect, it } from 'vitest';
import {
  decodePngImage,
  decodeStillImage,
  decodeTiffImage,
  encodePng16,
  encodeTiffImage,
} from './index.ts';

describe('@primera/engine high-bit-depth still codecs', () => {
  it('round-trips 16-bit PNG with zero 8-bit quantization and embeds Display P3 cICP chunk', () => {
    const width = 16;
    const height = 2;
    const src = new Float32Array(width * height * 4);

    // Fine 16-bit ramp across values between 0/65535 and 31/65535 (all would crush to 0 in 8-bit!)
    for (let i = 0; i < width * height; i++) {
      src[i * 4 + 0] = i / 65535;
      src[i * 4 + 1] = (1000 + i) / 65535;
      src[i * 4 + 2] = (65500 + (i % 35)) / 65535;
      src[i * 4 + 3] = 1.0;
    }

    const encoded = encodePng16(width, height, src, { profile: 'display-p3' });
    const decoded = decodeStillImage(encoded, 'ramp.png');

    expect(decoded.format).toBe('png');
    expect(decoded.bitDepth).toBe(16);
    expect(decoded.colorProfileHint).toBe('display-p3');
    expect(decoded.width).toBe(width);
    expect(decoded.height).toBe(height);

    for (let i = 0; i < width * height; i++) {
      expect(Math.round(decoded.data[i * 4 + 0]! * 65535)).toBe(i);
      expect(Math.round(decoded.data[i * 4 + 1]! * 65535)).toBe(1000 + i);
      expect(Math.round(decoded.data[i * 4 + 2]! * 65535)).toBe(65500 + (i % 35));
    }
  });

  it('round-trips 16-bit integer TIFF (uncompressed and Deflate) without precision loss', () => {
    const width = 8;
    const height = 4;
    const src = new Float32Array(width * height * 4);
    for (let i = 0; i < width * height; i++) {
      src[i * 4 + 0] = (i * 17) / 65535;
      src[i * 4 + 1] = (32768 + i) / 65535;
      src[i * 4 + 2] = (65000 - i) / 65535;
      src[i * 4 + 3] = 1.0;
    }

    for (const compress of [false, true]) {
      const encoded = encodeTiffImage(width, height, src, {
        bitDepth: 16,
        compress,
      });
      const decoded = decodeStillImage(encoded, 'test16.tif');
      expect(decoded.format).toBe('tiff');
      expect(decoded.bitDepth).toBe(16);
      expect(decoded.isFloat).toBe(false);
      for (let i = 0; i < width * height; i++) {
        expect(Math.round(decoded.data[i * 4 + 0]! * 65535)).toBe(i * 17);
        expect(Math.round(decoded.data[i * 4 + 1]! * 65535)).toBe(32768 + i);
        expect(Math.round(decoded.data[i * 4 + 2]! * 65535)).toBe(65000 - i);
      }
    }
  });

  it('round-trips 32-bit IEEE float TIFF preserving >1.0 HDR and <0.0 wide-gamut values', () => {
    const width = 4;
    const height = 2;
    const src = new Float32Array([
      -0.025, 0.18, 12.5, 1.0,
      0.0, 1.0, 64.25, 1.0,
      0.000123, 0.5, 4.75, 1.0,
      250.0, -0.1, 0.18, 1.0,
      0.18, 0.18, 0.18, 1.0,
      1.5, 2.5, 3.5, 1.0,
      0.001, 0.002, 0.003, 1.0,
      16.0, 32.0, 48.0, 1.0,
    ]);

    const encoded = encodeTiffImage(width, height, src, {
      bitDepth: 32,
      compress: true,
    });
    const decoded = decodeTiffImage(encoded, 'hdr32f.tif');
    expect(decoded.bitDepth).toBe(32);
    expect(decoded.isFloat).toBe(true);

    for (let i = 0; i < src.length; i++) {
      expect(decoded.data[i]).toBeCloseTo(src[i]!, 5);
    }
  });

  it('tags sRGB PNGs with sRGB + cICP chunks detected on decode', () => {
    const px = new Float32Array([0.5, 0.25, 0.75, 1.0]);
    const encoded = encodePng16(1, 1, px, { profile: 'srgb' });
    const decoded = decodePngImage(encoded);
    expect(decoded.colorProfileHint).toBe('srgb');
  });
});
