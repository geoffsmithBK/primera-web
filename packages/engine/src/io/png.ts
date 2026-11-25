import { decode, encode } from 'fast-png';
import type { DecodedImage, PngExportOptions } from './types.ts';

// Standard IEEE 802.3 CRC32 table for PNG chunk checksums
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC_TABLE[(c ^ bytes[i]!) & 0xff]! ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type: string, data: Uint8Array): Uint8Array {
  const chunk = new Uint8Array(12 + data.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) {
    chunk[4 + i] = type.charCodeAt(i);
  }
  chunk.set(data, 8);
  const crc = crc32(chunk.subarray(4, 8 + data.length));
  view.setUint32(8 + data.length, crc, false);
  return chunk;
}

/**
 * Insert PNG color chunks (`sRGB` and/or W3C PNG 3rd Ed. `cICP`) immediately after `IHDR`.
 */
function injectPngColorChunks(
  pngBytes: Uint8Array,
  profile: 'srgb' | 'display-p3' | 'none',
): Uint8Array {
  if (profile === 'none') return pngBytes;
  // Signature (8 bytes) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25 bytes) = 33 bytes
  if (pngBytes.length < 33) return pngBytes;

  const extraChunks: Uint8Array[] = [];
  if (profile === 'srgb') {
    // cICP: primaries=1 (BT.709/sRGB), transfer=13 (sRGB), matrix=0 (RGB), fullRange=1
    extraChunks.push(makePngChunk('cICP', new Uint8Array([1, 13, 0, 1])));
    // sRGB: rendering intent = 0 (Perceptual)
    extraChunks.push(makePngChunk('sRGB', new Uint8Array([0])));
  } else if (profile === 'display-p3') {
    // cICP: primaries=12 (Display P3), transfer=13 (sRGB TRC), matrix=0 (RGB), fullRange=1
    extraChunks.push(makePngChunk('cICP', new Uint8Array([12, 13, 0, 1])));
  }

  const extraLen = extraChunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Uint8Array(pngBytes.length + extraLen);
  out.set(pngBytes.subarray(0, 33), 0);
  let pos = 33;
  for (const chunk of extraChunks) {
    out.set(chunk, pos);
    pos += chunk.length;
  }
  out.set(pngBytes.subarray(33), pos);
  return out;
}

function detectPngProfileHint(
  bytes: Uint8Array,
  iccName?: string,
): 'srgb' | 'display-p3' | undefined {
  if (iccName) {
    const lower = iccName.toLowerCase();
    if (lower.includes('p3')) return 'display-p3';
    if (lower.includes('srgb')) return 'srgb';
  }
  // Scan top-level chunks for cICP before IDAT
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 8;
  while (offset + 12 <= bytes.length) {
    const len = view.getUint32(offset, false);
    const type = String.fromCharCode(
      bytes[offset + 4]!,
      bytes[offset + 5]!,
      bytes[offset + 6]!,
      bytes[offset + 7]!,
    );
    if (type === 'IDAT') break;
    if (type === 'cICP' && len >= 4 && offset + 12 <= bytes.length) {
      const primaries = bytes[offset + 8];
      if (primaries === 12) return 'display-p3';
      if (primaries === 1) return 'srgb';
    }
    if (type === 'sRGB') return 'srgb';
    offset += 12 + len;
  }
  return undefined;
}

/**
 * Decode an 8-bit or 16-bit PNG directly into a normalized `Float32Array` RGBA buffer
 * with zero browser 8-bit crushing.
 */
export function decodePngImage(
  input: ArrayBuffer | Uint8Array,
  fileName?: string,
): DecodedImage {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const decoded = decode(bytes);
  const { width, height, depth, channels, data } = decoded;

  if (depth !== 8 && depth !== 16) {
    throw new Error(`Unsupported PNG bit depth: ${depth} (expected 8 or 16)`);
  }

  const pixelCount = width * height;
  const rgba = new Float32Array(pixelCount * 4);
  const invMax = depth === 16 ? 1 / 65535 : 1 / 255;

  if (channels === 4) {
    for (let i = 0; i < pixelCount * 4; i++) {
      rgba[i] = data[i]! * invMax;
    }
  } else if (channels === 3) {
    for (let p = 0; p < pixelCount; p++) {
      const s = p * 3;
      const d = p * 4;
      rgba[d] = data[s]! * invMax;
      rgba[d + 1] = data[s + 1]! * invMax;
      rgba[d + 2] = data[s + 2]! * invMax;
      rgba[d + 3] = 1.0;
    }
  } else if (channels === 2) {
    for (let p = 0; p < pixelCount; p++) {
      const s = p * 2;
      const d = p * 4;
      const g = data[s]! * invMax;
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = data[s + 1]! * invMax;
    }
  } else if (channels === 1) {
    for (let p = 0; p < pixelCount; p++) {
      const d = p * 4;
      const g = data[p]! * invMax;
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = 1.0;
    }
  } else {
    throw new Error(`Unsupported PNG channel count: ${channels}`);
  }

  const colorProfileHint = detectPngProfileHint(
    bytes,
    decoded.iccEmbeddedProfile?.name,
  );

  return {
    width,
    height,
    data: rgba,
    format: 'png',
    bitDepth: depth,
    channels,
    isFloat: false,
    colorProfileHint,
    fileName,
  };
}

/**
 * Encode an interleaved RGBA `Float32Array` as a full-precision 16-bit PNG
 * with optional `sRGB` / `Display P3` (`cICP`) color metadata chunks.
 */
export function encodePng16(
  width: number,
  height: number,
  rgbaFloat32: Float32Array,
  options: PngExportOptions = {},
): Uint8Array {
  const pixelCount = width * height;
  if (rgbaFloat32.length < pixelCount * 4) {
    throw new Error('RGBA buffer too small for PNG dimensions');
  }

  const out16 = new Uint16Array(pixelCount * 4);
  for (let i = 0; i < pixelCount * 4; i++) {
    const v = rgbaFloat32[i]!;
    const clamped = v <= 0 ? 0 : v >= 1 ? 1 : v;
    out16[i] = Math.round(clamped * 65535);
  }

  const rawPng = encode({
    width,
    height,
    data: out16,
    depth: 16,
    channels: 4,
  });

  return injectPngColorChunks(rawPng, options.profile ?? 'srgb');
}
