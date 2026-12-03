import { PRIMARIES, type Chromaticities } from '@primera/color';
import { deflate, inflate } from 'pako';
import type { DecodedImage, ExrColorSpaceHint, ExrExportOptions } from './types.ts';

// OpenEXR magic: 0x76, 0x2f, 0x31, 0x01 (20000630 little-endian)
export const EXR_MAGIC = [0x76, 0x2f, 0x31, 0x01] as const;

const COMP_NONE = 0;
const COMP_RLE = 1;
const COMP_ZIPS = 2;
const COMP_ZIP = 3;

const COMP_NAMES: Record<number, string> = {
  0: 'NONE',
  1: 'RLE',
  2: 'ZIPS',
  3: 'ZIP',
  4: 'PIZ',
  5: 'PXR24',
  6: 'B44',
  7: 'B44A',
  8: 'DWAA',
  9: 'DWAB',
};

const PIXEL_UINT = 0;
const PIXEL_HALF = 1;
const PIXEL_FLOAT = 2;

const f32Tmp = new Float32Array(1);
const u32Tmp = new Uint32Array(f32Tmp.buffer);

/**
 * Convert an IEEE 754 binary16 half-float (`uint16`) to IEEE 754 binary32 `number`.
 */
export function halfToFloat(h: number): number {
  const sign = (h & 0x8000) >>> 15;
  const exp = (h & 0x7c00) >>> 10;
  const frac = h & 0x03ff;

  if (exp === 0) {
    if (frac === 0) return sign ? -0 : 0;
    // Subnormal half-float
    const val = frac * Math.pow(2, -24);
    return sign ? -val : val;
  }
  if (exp === 31) {
    if (frac === 0) return sign ? -Infinity : Infinity;
    return NaN;
  }
  const val = (1 + frac / 1024) * Math.pow(2, exp - 15);
  return sign ? -val : val;
}

/**
 * Convert an IEEE 754 binary32 `number` to IEEE 754 binary16 half-float (`uint16`)
 * with round-to-nearest-even and finite clamping to `±65504` (standard OpenEXR safe HDR clamp).
 */
export function floatToHalf(value: number): number {
  if (!Number.isFinite(value)) {
    if (Number.isNaN(value)) return 0x7e00;
    return value < 0 ? 0xfc00 : 0x7c00;
  }
  // Clamp finite floats to max representable finite half-float (65504)
  const clamped = value > 65504 ? 65504 : value < -65504 ? -65504 : value;
  f32Tmp[0] = clamped;
  const bits = u32Tmp[0]!;
  const sign = (bits >>> 16) & 0x8000;
  let exp = ((bits >>> 23) & 0xff) - 127 + 15;
  let frac = bits & 0x7fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    // Subnormal half
    frac = (frac | 0x800000) >>> (1 - exp);
    // Round to nearest even
    const roundBit = frac & 0x1000;
    const sticky = frac & 0x0fff;
    const lsb = (frac >>> 13) & 1;
    let halfFrac = frac >>> 13;
    if (roundBit && (sticky !== 0 || lsb !== 0)) {
      halfFrac++;
    }
    return sign | halfFrac;
  }

  if (exp >= 31) {
    return sign | 0x7bff; // 65504
  }

  const roundBit = frac & 0x1000;
  const sticky = frac & 0x0fff;
  const lsb = (frac >>> 13) & 1;
  let halfFrac = frac >>> 13;
  if (roundBit && (sticky !== 0 || lsb !== 0)) {
    halfFrac++;
    if (halfFrac === 0x0400) {
      halfFrac = 0;
      exp++;
      if (exp >= 31) return sign | 0x7bff;
    }
  }
  return sign | (exp << 10) | halfFrac;
}

/**
 * OpenEXR ZIP / ZIPS / RLE byte-plane predictor + reorder (encode direction).
 */
function exrReorderAndPredict(raw: Uint8Array): Uint8Array {
  const len = raw.length;
  const out = new Uint8Array(len);
  let t1 = 0;
  let t2 = (len + 1) >> 1;
  let s = 0;
  while (s < len) {
    out[t1++] = raw[s++]!;
    if (s < len) {
      out[t2++] = raw[s++]!;
    }
  }
  if (len > 1) {
    let p = out[0]!;
    for (let i = 1; i < len; i++) {
      const cur = out[i]!;
      out[i] = (cur - p + 128 + 256) & 0xff;
      p = cur;
    }
  }
  return out;
}

/**
 * OpenEXR ZIP / ZIPS / RLE reverse predictor + interleave (decode direction).
 */
function exrUnpredictAndInterleave(buf: Uint8Array): Uint8Array {
  const len = buf.length;
  const work = new Uint8Array(buf);
  for (let i = 1; i < len; i++) {
    work[i] = (work[i - 1]! + work[i]! - 128) & 0xff;
  }
  const out = new Uint8Array(len);
  let t1 = 0;
  let t2 = (len + 1) >> 1;
  let s = 0;
  while (s < len) {
    out[s++] = work[t1++]!;
    if (s < len) {
      out[s++] = work[t2++]!;
    }
  }
  return out;
}

/**
 * OpenEXR RLE decompression (`ImfRle.cpp`).
 */
function exrDecompressRle(packed: Uint8Array, expectedLen: number): Uint8Array {
  const out = new Uint8Array(expectedLen);
  let src = 0;
  let dst = 0;
  while (src < packed.length && dst < expectedLen) {
    const rawCount = packed[src++]!;
    const count = rawCount > 127 ? rawCount - 256 : rawCount;
    if (count < 0) {
      // Literal run of -count bytes
      const n = -count;
      for (let i = 0; i < n && src < packed.length && dst < expectedLen; i++) {
        out[dst++] = packed[src++]!;
      }
    } else {
      // Repeated single byte (count + 1 times)
      const val = packed[src++]!;
      const n = count + 1;
      for (let i = 0; i < n && dst < expectedLen; i++) {
        out[dst++] = val;
      }
    }
  }
  return exrUnpredictAndInterleave(out);
}

function decompressExrBlock(
  packed: Uint8Array,
  rawSize: number,
  compression: number,
): Uint8Array {
  // Per OpenEXR spec, when packedSize === rawSize the block is stored uncompressed
  if (compression === COMP_NONE || packed.length === rawSize) {
    return packed;
  }
  if (compression === COMP_ZIPS || compression === COMP_ZIP) {
    const inflated = inflate(packed);
    return exrUnpredictAndInterleave(inflated);
  }
  if (compression === COMP_RLE) {
    return exrDecompressRle(packed, rawSize);
  }
  const name = COMP_NAMES[compression] ?? String(compression);
  throw new Error(
    `Unsupported OpenEXR compression "${name}" (${compression}). Supported: NONE, RLE, ZIPS, ZIP.`,
  );
}

interface ExrChannel {
  name: string;
  pixelType: number;
  bytesPerPixel: number;
  xSampling: number;
  ySampling: number;
}

function readCString(bytes: Uint8Array, offset: number): { value: string; nextOffset: number } {
  let end = offset;
  while (end < bytes.length && bytes[end] !== 0) {
    end++;
  }
  let s = '';
  for (let i = offset; i < end; i++) {
    s += String.fromCharCode(bytes[i]!);
  }
  return { value: s, nextOffset: end + 1 };
}

function readUint64Le(view: DataView, offset: number): number {
  const lo = view.getUint32(offset, true);
  const hi = view.getUint32(offset + 4, true);
  return hi * 4294967296 + lo;
}

function writeUint64Le(view: DataView, offset: number, value: number): void {
  const lo = value >>> 0;
  const hi = Math.floor(value / 4294967296) >>> 0;
  view.setUint32(offset, lo, true);
  view.setUint32(offset + 4, hi, true);
}

function matchChromaticities(c: Chromaticities): ExrColorSpaceHint | undefined {
  const candidates: Array<{ id: ExrColorSpaceHint; p: Chromaticities }> = [
    { id: 'aces2065_1', p: PRIMARIES.ap0! },
    { id: 'acescg', p: PRIMARIES.ap1! },
    { id: 'dwg_linear', p: PRIMARIES.dwg! },
    { id: 'linear_srgb', p: PRIMARIES.rec709! },
    { id: 'display_p3', p: PRIMARIES.p3d65! },
  ];
  const tol = 0.012;
  for (const cand of candidates) {
    const p = cand.p;
    if (
      Math.abs(c.rx - p.rx) <= tol &&
      Math.abs(c.ry - p.ry) <= tol &&
      Math.abs(c.gx - p.gx) <= tol &&
      Math.abs(c.gy - p.gy) <= tol &&
      Math.abs(c.bx - p.bx) <= tol &&
      Math.abs(c.by - p.by) <= tol
    ) {
      return cand.id;
    }
  }
  return undefined;
}

function primariesForHint(hint: ExrColorSpaceHint): Chromaticities {
  switch (hint) {
    case 'aces2065_1': return PRIMARIES.ap0!;
    case 'acescg': return PRIMARIES.ap1!;
    case 'dwg_linear': return PRIMARIES.dwg!;
    case 'linear_srgb': return PRIMARIES.rec709!;
    case 'display_p3': return PRIMARIES.p3d65!;
  }
}

function readChannelSample(
  view: DataView,
  byteOffset: number,
  pixelType: number,
): number {
  if (pixelType === PIXEL_HALF) {
    return halfToFloat(view.getUint16(byteOffset, true));
  }
  if (pixelType === PIXEL_FLOAT) {
    return view.getFloat32(byteOffset, true);
  }
  return view.getUint32(byteOffset, true) / 4294967295;
}

function mapChannelsToRgba(channels: ExrChannel[]): {
  rIdx: number;
  gIdx: number;
  bIdx: number;
  aIdx: number;
  yIdx: number;
} {
  const findExact = (names: string[]) =>
    channels.findIndex((c) => names.includes(c.name));
  const findSuffix = (suffixes: string[]) =>
    channels.findIndex((c) => suffixes.some((s) => c.name.endsWith(s)));

  let rIdx = findExact(['R', 'r']);
  let gIdx = findExact(['G', 'g']);
  let bIdx = findExact(['B', 'b']);
  let aIdx = findExact(['A', 'a']);
  const yIdx = findExact(['Y', 'y']);

  if (rIdx < 0 && gIdx < 0 && bIdx < 0 && yIdx < 0) {
    // Fallback to first layer-prefixed RGB channels (e.g. `beauty.R`, `RGBA.R`)
    rIdx = findSuffix(['.R', '.r']);
    gIdx = findSuffix(['.G', '.g']);
    bIdx = findSuffix(['.B', '.b']);
    if (aIdx < 0) aIdx = findSuffix(['.A', '.a']);
  }

  return { rIdx, gIdx, bIdx, aIdx, yIdx };
}

/**
 * Decode a single-part Scanline or Tiled OpenEXR 2.0 image (`HALF` 16-bit or `FLOAT` 32-bit;
 * `NONE`, `RLE`, `ZIPS`, or `ZIP` compression) directly into unbounded `Float32Array` RGBA.
 */
export function decodeExrImage(
  input: ArrayBuffer | Uint8Array,
  fileName?: string,
): DecodedImage {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  if (bytes.length < 16) {
    throw new Error('File is too small to be a valid OpenEXR image');
  }
  if (
    bytes[0] !== EXR_MAGIC[0] ||
    bytes[1] !== EXR_MAGIC[1] ||
    bytes[2] !== EXR_MAGIC[2] ||
    bytes[3] !== EXR_MAGIC[3]
  ) {
    throw new Error('Invalid OpenEXR magic header');
  }

  const versionField = view.getUint32(4, true);
  const version = versionField & 0xff;
  if (version !== 2) {
    throw new Error(`Unsupported OpenEXR version ${version} (expected 2)`);
  }
  const isTiled = (versionField & 0x0200) !== 0;
  const isDeep = (versionField & 0x0800) !== 0;
  const isMultiPart = (versionField & 0x1000) !== 0;

  if (isDeep) {
    throw new Error('Deep OpenEXR files are not supported (flat RGB/RGBA images only)');
  }
  if (isMultiPart) {
    throw new Error('Multi-part OpenEXR files are not supported yet (single-part EXR only)');
  }

  let pos = 8;
  const channels: ExrChannel[] = [];
  let compression = COMP_NONE;
  let dataWindow: { xMin: number; yMin: number; xMax: number; yMax: number } | null = null;
  let tileDesc: { xSize: number; ySize: number; levelMode: number; roundingMode: number } | null = null;
  let chromaticities: Chromaticities | null = null;
  let acesContainerFlag = 0;

  // Read header attributes until NUL byte
  while (pos < bytes.length) {
    if (bytes[pos] === 0) {
      pos++;
      break;
    }
    const nameRes = readCString(bytes, pos);
    pos = nameRes.nextOffset;
    const typeRes = readCString(bytes, pos);
    pos = typeRes.nextOffset;
    const attrSize = view.getInt32(pos, true);
    pos += 4;
    const attrEnd = pos + attrSize;

    if (nameRes.value === 'channels' && typeRes.value === 'chlist') {
      let cPos = pos;
      while (cPos < attrEnd && bytes[cPos] !== 0) {
        const chName = readCString(bytes, cPos);
        cPos = chName.nextOffset;
        const pixelType = view.getInt32(cPos, true);
        // skip pLinear (1) + reserved (3)
        const xSampling = view.getInt32(cPos + 8, true);
        const ySampling = view.getInt32(cPos + 12, true);
        cPos += 16;
        channels.push({
          name: chName.value,
          pixelType,
          bytesPerPixel: pixelType === PIXEL_HALF ? 2 : 4,
          xSampling,
          ySampling,
        });
      }
    } else if (nameRes.value === 'compression' && attrSize >= 1) {
      compression = bytes[pos]!;
    } else if (nameRes.value === 'dataWindow' && attrSize >= 16) {
      dataWindow = {
        xMin: view.getInt32(pos, true),
        yMin: view.getInt32(pos + 4, true),
        xMax: view.getInt32(pos + 8, true),
        yMax: view.getInt32(pos + 12, true),
      };
    } else if (nameRes.value === 'tiles' && attrSize >= 9) {
      const modeByte = bytes[pos + 8]!;
      tileDesc = {
        xSize: view.getUint32(pos, true),
        ySize: view.getUint32(pos + 4, true),
        levelMode: modeByte & 0x0f,
        roundingMode: (modeByte >>> 4) & 0x0f,
      };
    } else if (nameRes.value === 'chromaticities' && attrSize >= 32) {
      chromaticities = {
        rx: view.getFloat32(pos + 0, true),
        ry: view.getFloat32(pos + 4, true),
        gx: view.getFloat32(pos + 8, true),
        gy: view.getFloat32(pos + 12, true),
        bx: view.getFloat32(pos + 16, true),
        by: view.getFloat32(pos + 20, true),
        wx: view.getFloat32(pos + 24, true),
        wy: view.getFloat32(pos + 28, true),
      };
    } else if (nameRes.value === 'acesImageContainerFlag' && attrSize >= 4) {
      acesContainerFlag = view.getInt32(pos, true);
    }

    pos = attrEnd;
  }

  if (!dataWindow || channels.length === 0) {
    throw new Error('OpenEXR header is missing required dataWindow or channels attributes');
  }

  if (
    compression !== COMP_NONE &&
    compression !== COMP_RLE &&
    compression !== COMP_ZIPS &&
    compression !== COMP_ZIP
  ) {
    const compName = COMP_NAMES[compression] ?? String(compression);
    throw new Error(
      `Unsupported OpenEXR compression "${compName}" (${compression}). Supported: NONE, RLE, ZIPS, ZIP.`,
    );
  }

  for (const ch of channels) {
    if (ch.xSampling !== 1 || ch.ySampling !== 1) {
      throw new Error(
        `Subsampled OpenEXR channel "${ch.name}" (${ch.xSampling}x${ch.ySampling}) is not supported`,
      );
    }
  }

  const width = dataWindow.xMax - dataWindow.xMin + 1;
  const height = dataWindow.yMax - dataWindow.yMin + 1;
  if (width <= 0 || height <= 0) {
    throw new Error(`Invalid OpenEXR dimensions: ${width}x${height}`);
  }

  const chMap = mapChannelsToRgba(channels);
  if (chMap.rIdx < 0 && chMap.gIdx < 0 && chMap.bIdx < 0 && chMap.yIdx < 0) {
    throw new Error(
      `OpenEXR contains no recognizable RGB or Y channels (found: ${channels.map((c) => c.name).join(', ')})`,
    );
  }

  const rgba = new Float32Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    rgba[i * 4 + 3] = 1.0;
  }

  const bytesPerPixelAllCh = channels.reduce((sum, c) => sum + c.bytesPerPixel, 0);

  if (isTiled) {
    if (!tileDesc) {
      throw new Error('Tiled OpenEXR is missing tiles attribute');
    }
    const tilesX = Math.ceil(width / tileDesc.xSize);
    const tilesY = Math.ceil(height / tileDesc.ySize);
    // For ONE_LEVEL, level 0 has tilesX * tilesY entries; for mip/rip we only need level 0 tiles
    const numLevel0Tiles = tilesX * tilesY;

    // Scan offset table entries; each tile chunk starts with (tileX, tileY, levelX, levelY, packedSize)
    // For ONE_LEVEL, total chunks == numLevel0Tiles. For mipmap/ripmap, level 0 tiles are at the start or scattered:
    const maxPossibleChunks = Math.floor((bytes.length - pos) / 8);
    const offsetCount = tileDesc.levelMode === 0 ? numLevel0Tiles : Math.min(maxPossibleChunks, numLevel0Tiles * 4);

    let level0Decoded = 0;
    for (let t = 0; t < offsetCount && level0Decoded < numLevel0Tiles; t++) {
      const chunkOff = readUint64Le(view, pos + t * 8);
      if (chunkOff <= 0 || chunkOff + 20 > bytes.length) break;

      const tileX = view.getInt32(chunkOff, true);
      const tileY = view.getInt32(chunkOff + 4, true);
      const levelX = view.getInt32(chunkOff + 8, true);
      const levelY = view.getInt32(chunkOff + 12, true);
      const packedSize = view.getInt32(chunkOff + 16, true);
      if (levelX !== 0 || levelY !== 0) continue;

      const xStart = tileX * tileDesc.xSize;
      const yStart = tileY * tileDesc.ySize;
      const tw = Math.min(tileDesc.xSize, width - xStart);
      const th = Math.min(tileDesc.ySize, height - yStart);
      if (tw <= 0 || th <= 0) continue;

      const rawSize = tw * th * bytesPerPixelAllCh;
      const packed = bytes.subarray(chunkOff + 20, chunkOff + 20 + packedSize);
      const block = decompressExrBlock(packed, rawSize, compression);
      const bView = new DataView(block.buffer, block.byteOffset, block.byteLength);

      let bOff = 0;
      for (let ry = 0; ry < th; ry++) {
        const y = yStart + ry;
        for (let ci = 0; ci < channels.length; ci++) {
          const ch = channels[ci]!;
          const targetSlot =
            ci === chMap.rIdx ? 0 :
            ci === chMap.gIdx ? 1 :
            ci === chMap.bIdx ? 2 :
            ci === chMap.aIdx ? 3 :
            ci === chMap.yIdx ? 4 : -1;

          if (targetSlot >= 0) {
            for (let rx = 0; rx < tw; rx++) {
              const val = readChannelSample(bView, bOff + rx * ch.bytesPerPixel, ch.pixelType);
              const dst = (y * width + (xStart + rx)) * 4;
              if (targetSlot === 4) {
                rgba[dst] = val;
                rgba[dst + 1] = val;
                rgba[dst + 2] = val;
              } else {
                rgba[dst + targetSlot] = val;
              }
            }
          }
          bOff += tw * ch.bytesPerPixel;
        }
      }
      level0Decoded++;
    }
  } else {
    // Scanline EXR
    const linesPerBlock = compression === COMP_ZIP ? 16 : 1;
    const numChunks = Math.ceil(height / linesPerBlock);

    for (let c = 0; c < numChunks; c++) {
      const chunkOff = readUint64Le(view, pos + c * 8);
      const yCoord = view.getInt32(chunkOff, true);
      const packedSize = view.getInt32(chunkOff + 4, true);

      const startRow = yCoord - dataWindow.yMin;
      const blockLines = Math.min(linesPerBlock, height - startRow);
      if (startRow < 0 || blockLines <= 0) continue;

      const rawSize = blockLines * width * bytesPerPixelAllCh;
      const packed = bytes.subarray(chunkOff + 8, chunkOff + 8 + packedSize);
      const block = decompressExrBlock(packed, rawSize, compression);
      const bView = new DataView(block.buffer, block.byteOffset, block.byteLength);

      let bOff = 0;
      for (let ry = 0; ry < blockLines; ry++) {
        const y = startRow + ry;
        for (let ci = 0; ci < channels.length; ci++) {
          const ch = channels[ci]!;
          const targetSlot =
            ci === chMap.rIdx ? 0 :
            ci === chMap.gIdx ? 1 :
            ci === chMap.bIdx ? 2 :
            ci === chMap.aIdx ? 3 :
            ci === chMap.yIdx ? 4 : -1;

          if (targetSlot >= 0) {
            for (let x = 0; x < width; x++) {
              const val = readChannelSample(bView, bOff + x * ch.bytesPerPixel, ch.pixelType);
              const dst = (y * width + x) * 4;
              if (targetSlot === 4) {
                rgba[dst] = val;
                rgba[dst + 1] = val;
                rgba[dst + 2] = val;
              } else {
                rgba[dst + targetSlot] = val;
              }
            }
          }
          bOff += width * ch.bytesPerPixel;
        }
      }
    }
  }

  // Determine representative bit depth from RGB channels
  const primaryCh = channels[chMap.rIdx >= 0 ? chMap.rIdx : Math.max(0, chMap.yIdx)]!;
  const bitDepth: 16 | 32 = primaryCh.pixelType === PIXEL_HALF ? 16 : 32;

  let exrColorSpaceHint: ExrColorSpaceHint | undefined;
  if (acesContainerFlag === 1) {
    exrColorSpaceHint = 'aces2065_1';
  } else if (chromaticities) {
    exrColorSpaceHint = matchChromaticities(chromaticities);
  }

  return {
    width,
    height,
    data: rgba,
    format: 'exr',
    bitDepth,
    channels: chMap.aIdx >= 0 ? 4 : 3,
    isFloat: true,
    exrColorSpaceHint,
    fileName,
  };
}

/**
 * Encode an interleaved RGBA `Float32Array` as a spec-compliant single-part scanline OpenEXR 2.0 file:
 * - `bitDepth: 16` -> IEEE 754 Half-Float (`HALF`, standard ACES/Resolve/Nuke format)
 * - `bitDepth: 32` -> IEEE 754 Single-Precision Float (`FLOAT`)
 * - `compression: 'zip' | 'zips' | 'none'` (default `'zip'`, 16-scanline lossless zlib)
 * - Embeds `chromaticities` metadata and `acesImageContainerFlag = 1` for ACES2065-1 (SMPTE ST 2065-4).
 */
export function encodeExrImage(
  width: number,
  height: number,
  rgbaFloat32: Float32Array,
  options: ExrExportOptions,
): Uint8Array {
  const bitDepth = options.bitDepth;
  const pixelType = bitDepth === 16 ? PIXEL_HALF : PIXEL_FLOAT;
  const bytesPerSample = bitDepth === 16 ? 2 : 4;
  const compMode = options.compression ?? 'zip';
  const compCode =
    compMode === 'none' ? COMP_NONE : compMode === 'zips' ? COMP_ZIPS : COMP_ZIP;
  const linesPerBlock = compCode === COMP_ZIP ? 16 : 1;

  // OpenEXR spec requires channels to be sorted strictly alphabetically: A, B, G, R (or B, G, R)
  const channelDefs = options.includeAlpha
    ? [
        { name: 'A', rgbaSlot: 3 },
        { name: 'B', rgbaSlot: 2 },
        { name: 'G', rgbaSlot: 1 },
        { name: 'R', rgbaSlot: 0 },
      ]
    : [
        { name: 'B', rgbaSlot: 2 },
        { name: 'G', rgbaSlot: 1 },
        { name: 'R', rgbaSlot: 0 },
      ];

  // Build header byte buffer dynamically
  const headerChunks: Uint8Array[] = [];
  const pushBytes = (arr: number[] | Uint8Array) => {
    headerChunks.push(arr instanceof Uint8Array ? arr : new Uint8Array(arr));
  };
  const pushAscii = (str: string) => {
    const b = new Uint8Array(str.length + 1);
    for (let i = 0; i < str.length; i++) b[i] = str.charCodeAt(i);
    b[str.length] = 0;
    headerChunks.push(b);
  };
  const pushAttr = (name: string, type: string, payload: Uint8Array) => {
    pushAscii(name);
    pushAscii(type);
    const sz = new Uint8Array(4);
    new DataView(sz.buffer).setInt32(0, payload.length, true);
    headerChunks.push(sz);
    headerChunks.push(payload);
  };

  // Magic (4) + Version 2 single-part scanline (4)
  pushBytes([EXR_MAGIC[0], EXR_MAGIC[1], EXR_MAGIC[2], EXR_MAGIC[3], 2, 0, 0, 0]);

  // 1. channels (chlist)
  {
    // Each channel: name + NUL + 16 bytes, plus terminating NUL
    const chLen = channelDefs.reduce((s, c) => s + c.name.length + 1 + 16, 0) + 1;
    const buf = new Uint8Array(chLen);
    const dv = new DataView(buf.buffer);
    let o = 0;
    for (const c of channelDefs) {
      for (let i = 0; i < c.name.length; i++) buf[o++] = c.name.charCodeAt(i);
      buf[o++] = 0;
      dv.setInt32(o, pixelType, true);
      // pLinear=0, reserved=0,0,0
      dv.setInt32(o + 8, 1, true); // xSampling
      dv.setInt32(o + 12, 1, true); // ySampling
      o += 16;
    }
    buf[o] = 0;
    pushAttr('channels', 'chlist', buf);
  }

  // 2. compression
  pushAttr('compression', 'compression', new Uint8Array([compCode]));

  // 3. dataWindow & displayWindow (box2i)
  {
    const box = new Uint8Array(16);
    const dv = new DataView(box.buffer);
    dv.setInt32(0, 0, true);
    dv.setInt32(4, 0, true);
    dv.setInt32(8, width - 1, true);
    dv.setInt32(12, height - 1, true);
    pushAttr('dataWindow', 'box2i', box);
    pushAttr('displayWindow', 'box2i', box);
  }

  // 4. lineOrder (0 = INCREASING_Y)
  pushAttr('lineOrder', 'lineOrder', new Uint8Array([0]));

  // 5. pixelAspectRatio (1.0)
  {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setFloat32(0, 1.0, true);
    pushAttr('pixelAspectRatio', 'float', b);
  }

  // 6. screenWindowCenter (0, 0) & screenWindowWidth (1.0)
  {
    const c = new Uint8Array(8);
    pushAttr('screenWindowCenter', 'v2f', c);
    const w = new Uint8Array(4);
    new DataView(w.buffer).setFloat32(0, 1.0, true);
    pushAttr('screenWindowWidth', 'float', w);
  }

  // 7. Optional chromaticities + ACES ST 2065-4 container flag
  if (options.colorSpace) {
    const p = primariesForHint(options.colorSpace);
    const chrom = new Uint8Array(32);
    const dv = new DataView(chrom.buffer);
    dv.setFloat32(0, p.rx, true);
    dv.setFloat32(4, p.ry, true);
    dv.setFloat32(8, p.gx, true);
    dv.setFloat32(12, p.gy, true);
    dv.setFloat32(16, p.bx, true);
    dv.setFloat32(20, p.by, true);
    dv.setFloat32(24, p.wx, true);
    dv.setFloat32(28, p.wy, true);
    pushAttr('chromaticities', 'chromaticities', chrom);

    if (options.colorSpace === 'aces2065_1') {
      const flag = new Uint8Array(4);
      new DataView(flag.buffer).setInt32(0, 1, true);
      pushAttr('acesImageContainerFlag', 'int', flag);
    }
  }

  // End of header
  pushBytes([0]);

  const headerSize = headerChunks.reduce((s, c) => s + c.length, 0);
  const numChunks = Math.ceil(height / linesPerBlock);
  const offsetTableSize = numChunks * 8;

  // Encode all scanline blocks
  const encodedBlocks: Array<{ y: number; payload: Uint8Array }> = [];
  let totalBlocksBytes = 0;

  for (let chunkIdx = 0; chunkIdx < numChunks; chunkIdx++) {
    const yStart = chunkIdx * linesPerBlock;
    const blockLines = Math.min(linesPerBlock, height - yStart);
    const rawSize = blockLines * width * channelDefs.length * bytesPerSample;
    const raw = new Uint8Array(rawSize);
    const rawView = new DataView(raw.buffer);

    let rOff = 0;
    for (let ry = 0; ry < blockLines; ry++) {
      const rowBase = (yStart + ry) * width * 4;
      for (const ch of channelDefs) {
        const slot = ch.rgbaSlot;
        if (bitDepth === 16) {
          for (let x = 0; x < width; x++) {
            rawView.setUint16(rOff, floatToHalf(rgbaFloat32[rowBase + x * 4 + slot]!), true);
            rOff += 2;
          }
        } else {
          for (let x = 0; x < width; x++) {
            rawView.setFloat32(rOff, rgbaFloat32[rowBase + x * 4 + slot]!, true);
            rOff += 4;
          }
        }
      }
    }

    let payload: Uint8Array = raw;
    if (compCode === COMP_ZIP || compCode === COMP_ZIPS) {
      const reordered = exrReorderAndPredict(raw);
      const zipped = deflate(reordered);
      // Only store compressed when strictly smaller than raw (OpenEXR spec)
      if (zipped.length < raw.length) {
        payload = zipped;
      }
    }

    encodedBlocks.push({ y: yStart, payload });
    totalBlocksBytes += 8 + payload.length;
  }

  const out = new Uint8Array(headerSize + offsetTableSize + totalBlocksBytes);
  const outView = new DataView(out.buffer);

  // Write header
  let pos = 0;
  for (const c of headerChunks) {
    out.set(c, pos);
    pos += c.length;
  }

  // Write line offset table + scanline chunks
  const offsetTablePos = pos;
  let chunkWritePos = offsetTablePos + offsetTableSize;
  for (let i = 0; i < encodedBlocks.length; i++) {
    const blk = encodedBlocks[i]!;
    writeUint64Le(outView, offsetTablePos + i * 8, chunkWritePos);
    outView.setInt32(chunkWritePos, blk.y, true);
    outView.setInt32(chunkWritePos + 4, blk.payload.length, true);
    out.set(blk.payload, chunkWritePos + 8);
    chunkWritePos += 8 + blk.payload.length;
  }

  return out;
}
