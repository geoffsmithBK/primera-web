export type ExrColorSpaceHint =
  | 'aces2065_1'
  | 'acescg'
  | 'dwg_linear'
  | 'linear_srgb'
  | 'display_p3';

export interface DecodedImage {
  width: number;
  height: number;
  /** Interleaved RGBA float32 pixels (`width * height * 4`). Unbounded for float TIFF / OpenEXR. */
  data: Float32Array;
  format: 'png' | 'tiff' | 'exr';
  bitDepth: 8 | 16 | 32;
  channels: number;
  isFloat: boolean;
  colorProfileHint?: 'srgb' | 'display-p3';
  /** Detected linear color space from OpenEXR `chromaticities` / `acesImageContainerFlag` */
  exrColorSpaceHint?: ExrColorSpaceHint;
  fileName?: string;
}

export interface PngExportOptions {
  /** Color metadata to embed via PNG `sRGB` / `cICP` chunks */
  profile?: 'srgb' | 'display-p3' | 'none';
}

export interface TiffExportOptions {
  bitDepth: 16 | 32;
  includeAlpha?: boolean;
  compress?: boolean;
}

export interface ExrExportOptions {
  /** 16 = IEEE 754 half-float (standard ACES/VFX), 32 = IEEE 754 single-precision float */
  bitDepth: 16 | 32;
  /** Lossless compression: 'zip' (16-scanline zlib, default), 'zips' (1-scanline), or 'none' (ST 2065-4) */
  compression?: 'none' | 'zips' | 'zip';
  includeAlpha?: boolean;
  /** Embed OpenEXR `chromaticities` metadata (and `acesImageContainerFlag=1` for `aces2065_1`) */
  colorSpace?: ExrColorSpaceHint;
}
