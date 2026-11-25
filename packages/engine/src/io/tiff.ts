import { deflate, inflate } from 'pako';
import type { DecodedImage, TiffExportOptions } from './types.ts';

// TIFF tag IDs
const TAG_IMAGE_WIDTH = 256;
const TAG_IMAGE_LENGTH = 257;
const TAG_BITS_PER_SAMPLE = 258;
const TAG_COMPRESSION = 259;
const TAG_PHOTOMETRIC = 262;
const TAG_STRIP_OFFSETS = 273;
const TAG_SAMPLES_PER_PIXEL = 277;
const TAG_ROWS_PER_STRIP = 278;
const TAG_STRIP_BYTE_COUNTS = 279;
const TAG_PLANAR_CONFIG = 284;
const TAG_PREDICTOR = 317;
const TAG_TILE_WIDTH = 322;
const TAG_TILE_LENGTH = 323;
const TAG_TILE_OFFSETS = 324;
const TAG_TILE_BYTE_COUNTS = 325;
const TAG_EXTRA_SAMPLES = 338;
const TAG_SAMPLE_FORMAT = 339;
const TAG_ICC_PROFILE = 34675;

const TYPE_SIZES: Record<number, number> = {
  1: 1, // BYTE
  2: 1, // ASCII
  3: 2, // SHORT
  4: 4, // LONG
  5: 8, // RATIONAL
  6: 1, // SBYTE
  7: 1, // UNDEFINED
  8: 2, // SSHORT
  9: 4, // SLONG
  10: 8, // SRATIONAL
  11: 4, // FLOAT
  12: 8, // DOUBLE
};

function readTagValues(
  view: DataView,
  bytes: Uint8Array,
  littleEndian: boolean,
  type: number,
  count: number,
  valueOffsetFieldPos: number,
): number[] {
  const elemSize = TYPE_SIZES[type] ?? 1;
  const totalBytes = elemSize * count;
  const dataPos =
    totalBytes <= 4
      ? valueOffsetFieldPos
      : view.getUint32(valueOffsetFieldPos, littleEndian);

  const vals: number[] = [];
  for (let i = 0; i < count; i++) {
    const p = dataPos + i * elemSize;
    if (p + elemSize > bytes.length) break;
    switch (type) {
      case 1:
      case 2:
      case 7:
        vals.push(view.getUint8(p));
        break;
      case 3:
        vals.push(view.getUint16(p, littleEndian));
        break;
      case 4:
        vals.push(view.getUint32(p, littleEndian));
        break;
      case 6:
        vals.push(view.getInt8(p));
        break;
      case 8:
        vals.push(view.getInt16(p, littleEndian));
        break;
      case 9:
        vals.push(view.getInt32(p, littleEndian));
        break;
      case 11:
        vals.push(view.getFloat32(p, littleEndian));
        break;
      case 12:
        vals.push(view.getFloat64(p, littleEndian));
        break;
      default:
        vals.push(view.getUint32(p, littleEndian));
        break;
    }
  }
  return vals;
}

function decompressBlock(
  raw: Uint8Array,
  compression: number,
): Uint8Array {
  if (compression === 1) return raw;
  if (compression === 8 || compression === 32946) {
    return inflate(raw);
  }
  throw new Error(
    `Unsupported TIFF compression mode ${compression}. Supported: Uncompressed (1) and Deflate/ZIP (8, 32946).`,
  );
}

function unapplyHorizontalPredictorInt(
  block: Uint8Array,
  rowCount: number,
  rowWidth: number,
  samplesPerPixel: number,
  bytesPerSample: number,
  littleEndian: boolean,
): Uint8Array {
  const out = new Uint8Array(block);
  const rowBytes = rowWidth * samplesPerPixel * bytesPerSample;
  if (bytesPerSample === 1) {
    for (let r = 0; r < rowCount; r++) {
      const base = r * rowBytes;
      for (let i = samplesPerPixel; i < rowBytes; i++) {
        out[base + i] = (out[base + i]! + out[base + i - samplesPerPixel]!) & 0xff;
      }
    }
    return out;
  }
  if (bytesPerSample === 2) {
    const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
    for (let r = 0; r < rowCount; r++) {
      const base = r * rowBytes;
      for (let x = 1; x < rowWidth; x++) {
        for (let c = 0; c < samplesPerPixel; c++) {
          const curOff = base + (x * samplesPerPixel + c) * 2;
          const prevOff = base + ((x - 1) * samplesPerPixel + c) * 2;
          const sum =
            (view.getUint16(curOff, littleEndian) +
              view.getUint16(prevOff, littleEndian)) &
            0xffff;
          view.setUint16(curOff, sum, littleEndian);
        }
      }
    }
  }
  return out;
}

/**
 * Reverse TIFF Technical Note 3 floating-point predictor (Predictor=3).
 */
function unapplyFloatPredictor(
  block: Uint8Array,
  rowCount: number,
  rowWidth: number,
  samplesPerPixel: number,
  bytesPerSample: number,
  littleEndian: boolean,
): Uint8Array {
  const rowSamples = rowWidth * samplesPerPixel;
  const rowBytes = rowSamples * bytesPerSample;
  const out = new Uint8Array(block.length);

  for (let r = 0; r < rowCount; r++) {
    const base = r * rowBytes;
    const tmp = new Uint8Array(rowBytes);
    // Horizontal byte delta decode
    for (let i = 0; i < rowBytes; i++) {
      const prev = i >= samplesPerPixel ? tmp[i - samplesPerPixel]! : 0;
      tmp[i] = (block[base + i]! + prev) & 0xff;
    }
    // Re-interleave big-endian byte planes into native-endian float bytes
    for (let s = 0; s < rowSamples; s++) {
      for (let b = 0; b < bytesPerSample; b++) {
        const planeByte = tmp[b * rowSamples + s]!;
        const dstByteIdx = littleEndian ? bytesPerSample - 1 - b : b;
        out[base + s * bytesPerSample + dstByteIdx] = planeByte;
      }
    }
  }
  return out;
}

function readSampleValue(
  view: DataView,
  byteOffset: number,
  bitDepth: 8 | 16 | 32,
  sampleFormat: number,
  littleEndian: boolean,
): number {
  if (bitDepth === 32) {
    if (sampleFormat === 3) {
      return view.getFloat32(byteOffset, littleEndian);
    }
    return view.getUint32(byteOffset, littleEndian) / 4294967295;
  }
  if (bitDepth === 16) {
    return view.getUint16(byteOffset, littleEndian) / 65535;
  }
  return view.getUint8(byteOffset) / 255;
}

function detectTiffIccHint(
  bytes: Uint8Array,
  iccRange?: { offset: number; length: number },
): 'srgb' | 'display-p3' | undefined {
  if (!iccRange || iccRange.offset + iccRange.length > bytes.length) {
    return undefined;
  }
  // Scan ASCII strings inside ICC header/desc for P3 or sRGB
  let text = '';
  const limit = Math.min(iccRange.length, 4096);
  for (let i = 0; i < limit; i++) {
    const code = bytes[iccRange.offset + i]!;
    text += code >= 32 && code < 127 ? String.fromCharCode(code) : ' ';
  }
  const lower = text.toLowerCase();
  if (lower.includes('display p3') || lower.includes('p3-d65') || lower.includes('p3 d65')) {
    return 'display-p3';
  }
  if (lower.includes('srgb')) {
    return 'srgb';
  }
  return undefined;
}

/**
 * Decode an 8-bit/16-bit integer or 32-bit IEEE float TIFF (strips or tiles,
 * uncompressed or Deflate, chunky or planar) directly into `Float32Array` RGBA.
 * Preserves full >1.0 and <0.0 scene-referred floats on 32-bit float TIFFs.
 */
export function decodeTiffImage(
  input: ArrayBuffer | Uint8Array,
  fileName?: string,
): DecodedImage {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  if (bytes.length < 8) {
    throw new Error('File is too small to be a valid TIFF');
  }

  const byteOrder = String.fromCharCode(bytes[0]!, bytes[1]!);
  let littleEndian: boolean;
  if (byteOrder === 'II') littleEndian = true;
  else if (byteOrder === 'MM') littleEndian = false;
  else throw new Error(`Invalid TIFF byte-order marker "${byteOrder}"`);

  const magic = view.getUint16(2, littleEndian);
  if (magic !== 42) {
    throw new Error(`Unsupported TIFF magic number ${magic} (BigTIFF not yet supported)`);
  }

  const ifdOffset = view.getUint32(4, littleEndian);
  const entryCount = view.getUint16(ifdOffset, littleEndian);

  const tags = new Map<number, number[]>();
  let iccRange: { offset: number; length: number } | undefined;

  for (let i = 0; i < entryCount; i++) {
    const entryPos = ifdOffset + 2 + i * 12;
    const tagId = view.getUint16(entryPos, littleEndian);
    const type = view.getUint16(entryPos + 2, littleEndian);
    const count = view.getUint32(entryPos + 4, littleEndian);

    if (tagId === TAG_ICC_PROFILE && count > 4) {
      iccRange = {
        offset: view.getUint32(entryPos + 8, littleEndian),
        length: count,
      };
      continue;
    }

    const vals = readTagValues(
      view,
      bytes,
      littleEndian,
      type,
      count,
      entryPos + 8,
    );
    tags.set(tagId, vals);
  }

  const width = tags.get(TAG_IMAGE_WIDTH)?.[0];
  const height = tags.get(TAG_IMAGE_LENGTH)?.[0];
  if (!width || !height) {
    throw new Error('TIFF missing ImageWidth or ImageLength tags');
  }

  const bitsPerSampleArr = tags.get(TAG_BITS_PER_SAMPLE) ?? [8];
  const bps = bitsPerSampleArr[0]!;
  if (bps !== 8 && bps !== 16 && bps !== 32) {
    throw new Error(`Unsupported TIFF BitsPerSample: ${bps} (expected 8, 16, or 32)`);
  }
  const bitDepth = bps as 8 | 16 | 32;
  const bytesPerSample = bitDepth / 8;

  const samplesPerPixel = tags.get(TAG_SAMPLES_PER_PIXEL)?.[0] ?? 1;
  const compression = tags.get(TAG_COMPRESSION)?.[0] ?? 1;
  const planarConfig = tags.get(TAG_PLANAR_CONFIG)?.[0] ?? 1;
  const predictor = tags.get(TAG_PREDICTOR)?.[0] ?? 1;
  const sampleFormat = tags.get(TAG_SAMPLE_FORMAT)?.[0] ?? 1;
  const isFloat = bitDepth === 32 && sampleFormat === 3;

  const rgba = new Float32Array(width * height * 4);
  // Default alpha to 1.0
  for (let p = 0; p < width * height; p++) {
    rgba[p * 4 + 3] = 1.0;
  }

  const tileOffsets = tags.get(TAG_TILE_OFFSETS);
  const tileCounts = tags.get(TAG_TILE_BYTE_COUNTS);

  if (tileOffsets && tileCounts) {
    const tileW = tags.get(TAG_TILE_WIDTH)?.[0] ?? width;
    const tileH = tags.get(TAG_TILE_LENGTH)?.[0] ?? height;
    const tilesAcross = Math.ceil(width / tileW);
    const tilesDown = Math.ceil(height / tileH);
    const tilesPerPlane = tilesAcross * tilesDown;

    for (let idx = 0; idx < tileOffsets.length; idx++) {
      const off = tileOffsets[idx]!;
      const len = tileCounts[idx]!;
      const compressed = bytes.subarray(off, off + len);
      let block = decompressBlock(compressed, compression);

      const blockSamplesPerPx = planarConfig === 2 ? 1 : samplesPerPixel;
      if (predictor === 2) {
        block = unapplyHorizontalPredictorInt(
          block,
          tileH,
          tileW,
          blockSamplesPerPx,
          bytesPerSample,
          littleEndian,
        );
      } else if (predictor === 3) {
        block = unapplyFloatPredictor(
          block,
          tileH,
          tileW,
          blockSamplesPerPx,
          bytesPerSample,
          littleEndian,
        );
      }

      const bView = new DataView(block.buffer, block.byteOffset, block.byteLength);
      const plane = planarConfig === 2 ? Math.floor(idx / tilesPerPlane) : 0;
      const localIdx = planarConfig === 2 ? idx % tilesPerPlane : idx;
      const tx = (localIdx % tilesAcross) * tileW;
      const ty = Math.floor(localIdx / tilesAcross) * tileH;

      const copyW = Math.min(tileW, width - tx);
      const copyH = Math.min(tileH, height - ty);

      for (let ry = 0; ry < copyH; ry++) {
        for (let rx = 0; rx < copyW; rx++) {
          const dstPx = ((ty + ry) * width + (tx + rx)) * 4;
          if (planarConfig === 2) {
            if (plane < 4) {
              const sOff = (ry * tileW + rx) * bytesPerSample;
              const val = readSampleValue(bView, sOff, bitDepth, sampleFormat, littleEndian);
              rgba[dstPx + plane] = val;
              if (samplesPerPixel === 1) {
                rgba[dstPx + 1] = val;
                rgba[dstPx + 2] = val;
              }
            }
          } else {
            const pOff = (ry * tileW + rx) * samplesPerPixel * bytesPerSample;
            const r = readSampleValue(bView, pOff, bitDepth, sampleFormat, littleEndian);
            if (samplesPerPixel === 1) {
              rgba[dstPx] = r;
              rgba[dstPx + 1] = r;
              rgba[dstPx + 2] = r;
            } else {
              rgba[dstPx] = r;
              rgba[dstPx + 1] = readSampleValue(bView, pOff + bytesPerSample, bitDepth, sampleFormat, littleEndian);
              rgba[dstPx + 2] = samplesPerPixel >= 3
                ? readSampleValue(bView, pOff + 2 * bytesPerSample, bitDepth, sampleFormat, littleEndian)
                : r;
              if (samplesPerPixel >= 4) {
                rgba[dstPx + 3] = readSampleValue(bView, pOff + 3 * bytesPerSample, bitDepth, sampleFormat, littleEndian);
              }
            }
          }
        }
      }
    }
  } else {
    // Strip-based TIFF
    const stripOffsets = tags.get(TAG_STRIP_OFFSETS);
    const stripCounts = tags.get(TAG_STRIP_BYTE_COUNTS);
    if (!stripOffsets || !stripCounts) {
      throw new Error('TIFF missing StripOffsets/StripByteCounts (and no TileOffsets)');
    }
    const rowsPerStrip = tags.get(TAG_ROWS_PER_STRIP)?.[0] ?? height;
    const stripsPerPlane = Math.ceil(height / rowsPerStrip);

    for (let s = 0; s < stripOffsets.length; s++) {
      const plane = planarConfig === 2 ? Math.floor(s / stripsPerPlane) : 0;
      const stripInPlane = planarConfig === 2 ? s % stripsPerPlane : s;
      const startRow = stripInPlane * rowsPerStrip;
      if (startRow >= height) continue;
      const stripRows = Math.min(rowsPerStrip, height - startRow);

      const off = stripOffsets[s]!;
      const len = stripCounts[s]!;
      const compressed = bytes.subarray(off, off + len);
      let block = decompressBlock(compressed, compression);

      const blockSamplesPerPx = planarConfig === 2 ? 1 : samplesPerPixel;
      if (predictor === 2) {
        block = unapplyHorizontalPredictorInt(
          block,
          stripRows,
          width,
          blockSamplesPerPx,
          bytesPerSample,
          littleEndian,
        );
      } else if (predictor === 3) {
        block = unapplyFloatPredictor(
          block,
          stripRows,
          width,
          blockSamplesPerPx,
          bytesPerSample,
          littleEndian,
        );
      }

      const bView = new DataView(block.buffer, block.byteOffset, block.byteLength);

      for (let ry = 0; ry < stripRows; ry++) {
        const y = startRow + ry;
        for (let x = 0; x < width; x++) {
          const dstPx = (y * width + x) * 4;
          if (planarConfig === 2) {
            if (plane < 4) {
              const sOff = (ry * width + x) * bytesPerSample;
              const val = readSampleValue(bView, sOff, bitDepth, sampleFormat, littleEndian);
              rgba[dstPx + plane] = val;
              if (samplesPerPixel === 1) {
                rgba[dstPx + 1] = val;
                rgba[dstPx + 2] = val;
              }
            }
          } else {
            const pOff = (ry * width + x) * samplesPerPixel * bytesPerSample;
            const r = readSampleValue(bView, pOff, bitDepth, sampleFormat, littleEndian);
            if (samplesPerPixel === 1) {
              rgba[dstPx] = r;
              rgba[dstPx + 1] = r;
              rgba[dstPx + 2] = r;
            } else {
              rgba[dstPx] = r;
              rgba[dstPx + 1] = readSampleValue(bView, pOff + bytesPerSample, bitDepth, sampleFormat, littleEndian);
              rgba[dstPx + 2] = samplesPerPixel >= 3
                ? readSampleValue(bView, pOff + 2 * bytesPerSample, bitDepth, sampleFormat, littleEndian)
                : r;
              if (samplesPerPixel >= 4) {
                rgba[dstPx + 3] = readSampleValue(bView, pOff + 3 * bytesPerSample, bitDepth, sampleFormat, littleEndian);
              }
            }
          }
        }
      }
    }
  }

  return {
    width,
    height,
    data: rgba,
    format: 'tiff',
    bitDepth,
    channels: samplesPerPixel,
    isFloat,
    colorProfileHint: detectTiffIccHint(bytes, iccRange),
    fileName,
  };
}

/**
 * Encode an interleaved RGBA `Float32Array` as a standard Little-Endian TIFF:
 * - `bitDepth: 16` -> 16-bit unsigned integer (`SampleFormat = 1`, clamped `[0, 1]`)
 * - `bitDepth: 32` -> 32-bit IEEE float (`SampleFormat = 3`, UNCLAMPED scene-referred values preserved!)
 */
export function encodeTiffImage(
  width: number,
  height: number,
  rgbaFloat32: Float32Array,
  options: TiffExportOptions,
): Uint8Array {
  const channels = options.includeAlpha ? 4 : 3;
  const bitDepth = options.bitDepth;
  const bytesPerSample = bitDepth / 8;
  const pixelCount = width * height;

  // Prepare raw interleaved pixel bytes
  const rawPixels = new Uint8Array(pixelCount * channels * bytesPerSample);
  const pView = new DataView(rawPixels.buffer);

  if (bitDepth === 16) {
    let off = 0;
    for (let p = 0; p < pixelCount; p++) {
      const s = p * 4;
      for (let c = 0; c < channels; c++) {
        const v = rgbaFloat32[s + c]!;
        const clamped = v <= 0 ? 0 : v >= 1 ? 1 : v;
        pView.setUint16(off, Math.round(clamped * 65535), true);
        off += 2;
      }
    }
  } else {
    let off = 0;
    for (let p = 0; p < pixelCount; p++) {
      const s = p * 4;
      for (let c = 0; c < channels; c++) {
        pView.setFloat32(off, rgbaFloat32[s + c]!, true);
        off += 4;
      }
    }
  }

  const useDeflate = options.compress === true;
  const stripData = useDeflate ? deflate(rawPixels) : rawPixels;
  const compression = useDeflate ? 8 : 1;
  const sampleFormat = bitDepth === 32 ? 3 : 1;

  // Build IFD entries (must be sorted ascending by tag ID per TIFF 6.0 spec)
  interface IfdEntry {
    tag: number;
    type: number;
    count: number;
    inlineValue?: number;
    arrayShorts?: number[];
  }

  const entries: IfdEntry[] = [
    { tag: TAG_IMAGE_WIDTH, type: 4, count: 1, inlineValue: width },
    { tag: TAG_IMAGE_LENGTH, type: 4, count: 1, inlineValue: height },
    {
      tag: TAG_BITS_PER_SAMPLE,
      type: 3,
      count: channels,
      arrayShorts: Array<number>(channels).fill(bitDepth),
    },
    { tag: TAG_COMPRESSION, type: 3, count: 1, inlineValue: compression },
    { tag: TAG_PHOTOMETRIC, type: 3, count: 1, inlineValue: 2 }, // RGB
    { tag: TAG_STRIP_OFFSETS, type: 4, count: 1, inlineValue: 0 }, // patched below
    { tag: TAG_SAMPLES_PER_PIXEL, type: 3, count: 1, inlineValue: channels },
    { tag: TAG_ROWS_PER_STRIP, type: 4, count: 1, inlineValue: height },
    { tag: TAG_STRIP_BYTE_COUNTS, type: 4, count: 1, inlineValue: stripData.length },
    { tag: TAG_PLANAR_CONFIG, type: 3, count: 1, inlineValue: 1 }, // Chunky
  ];
  if (channels === 4) {
    entries.push({ tag: TAG_EXTRA_SAMPLES, type: 3, count: 1, inlineValue: 2 }); // Unassociated alpha
  }
  entries.push({
    tag: TAG_SAMPLE_FORMAT,
    type: 3,
    count: channels,
    arrayShorts: Array<number>(channels).fill(sampleFormat),
  });

  // Layout: Header (8) + IFD (2 + 12*N + 4) + out-of-line short arrays + strip data
  const ifdStart = 8;
  const ifdSize = 2 + entries.length * 12 + 4;
  let extraOffset = ifdStart + ifdSize;
  const extraOffsets = new Map<number, number>();
  for (const e of entries) {
    if (e.arrayShorts) {
      extraOffsets.set(e.tag, extraOffset);
      extraOffset += e.arrayShorts.length * 2;
    }
  }
  // Align pixel strip on 4-byte boundary
  const stripOffset = Math.ceil(extraOffset / 4) * 4;
  const totalSize = stripOffset + stripData.length;

  const out = new Uint8Array(totalSize);
  const view = new DataView(out.buffer);

  // Header: II + 42 + IFD offset
  out[0] = 0x49;
  out[1] = 0x49;
  view.setUint16(2, 42, true);
  view.setUint32(4, ifdStart, true);

  // IFD
  view.setUint16(ifdStart, entries.length, true);
  let pos = ifdStart + 2;
  for (const e of entries) {
    view.setUint16(pos, e.tag, true);
    view.setUint16(pos + 2, e.type, true);
    view.setUint32(pos + 4, e.count, true);
    if (e.tag === TAG_STRIP_OFFSETS) {
      view.setUint32(pos + 8, stripOffset, true);
    } else if (e.arrayShorts) {
      view.setUint32(pos + 8, extraOffsets.get(e.tag)!, true);
    } else if (e.type === 3) {
      view.setUint16(pos + 8, e.inlineValue ?? 0, true);
      view.setUint16(pos + 10, 0, true);
    } else {
      view.setUint32(pos + 8, e.inlineValue ?? 0, true);
    }
    pos += 12;
  }
  view.setUint32(pos, 0, true); // Next IFD = 0

  // Out-of-line short arrays
  for (const e of entries) {
    if (e.arrayShorts) {
      let arrPos = extraOffsets.get(e.tag)!;
      for (const s of e.arrayShorts) {
        view.setUint16(arrPos, s, true);
        arrPos += 2;
      }
    }
  }

  // Pixel data
  out.set(stripData, stripOffset);
  return out;
}
