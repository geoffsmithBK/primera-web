export interface DecodedImage {
  width: number;
  height: number;
  /** Interleaved RGBA float32 pixels (`width * height * 4`). Unbounded for 32-bit float TIFF. */
  data: Float32Array;
  format: 'png' | 'tiff';
  bitDepth: 8 | 16 | 32;
  channels: number;
  isFloat: boolean;
  colorProfileHint?: 'srgb' | 'display-p3';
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
