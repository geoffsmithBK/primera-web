import { decodeExrImage, encodeExrImage, EXR_MAGIC } from './exr.ts';
import { decodePngImage, encodePng16 } from './png.ts';
import { decodeTiffImage, encodeTiffImage } from './tiff.ts';
import type { DecodedImage } from './types.ts';

export * from './types.ts';
export { decodePngImage, encodePng16 } from './png.ts';
export { decodeTiffImage, encodeTiffImage } from './tiff.ts';
export {
  decodeExrImage,
  encodeExrImage,
  floatToHalf,
  halfToFloat,
} from './exr.ts';
export {
  encodeCubeLut,
  evaluateCubeLutCpu,
  generateIdentityLatticeRgba,
  packCubeLutVec4,
  parseCubeLut,
  type EncodeCubeLutOptions,
  type ParsedCubeLut,
} from './cube.ts';

/**
 * Auto-detect PNG or TIFF by magic bytes and decode directly into `Float32Array` RGBA
 * with full 16-bit integer / 32-bit float fidelity.
 */
export function decodeStillImage(
  input: ArrayBuffer | Uint8Array,
  fileName?: string,
): DecodedImage {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 8) {
    throw new Error('Input file is too small to identify image format');
  }

  // PNG magic: 89 50 4E 47 0D 0A 1A 0A
  if (
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    return decodePngImage(bytes, fileName);
  }

  // TIFF magic: II*\0 or MM\0*
  const isLittleTiff =
    bytes[0] === 0x49 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x2a &&
    bytes[3] === 0x00;
  const isBigTiff =
    bytes[0] === 0x4d &&
    bytes[1] === 0x4d &&
    bytes[2] === 0x00 &&
    bytes[3] === 0x2a;
  if (isLittleTiff || isBigTiff) {
    return decodeTiffImage(bytes, fileName);
  }

  // OpenEXR magic: 76 2F 31 01
  if (
    bytes[0] === EXR_MAGIC[0] &&
    bytes[1] === EXR_MAGIC[1] &&
    bytes[2] === EXR_MAGIC[2] &&
    bytes[3] === EXR_MAGIC[3]
  ) {
    return decodeExrImage(bytes, fileName);
  }

  throw new Error(
    `Unsupported still image format${fileName ? ` ("${fileName}")` : ''}. Supported formats: 8/16-bit PNG, 8/16-bit integer or 32-bit float TIFF, and 16-bit half / 32-bit float OpenEXR.`,
  );
}
