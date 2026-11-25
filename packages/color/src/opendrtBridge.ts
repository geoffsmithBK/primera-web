import type { WorkingSpaceId } from './types.ts';

export interface OpenDrtInputSync {
  /** OpenDRT.dctl `in_gamut` combo index */
  in_gamut: number;
  /** OpenDRT.dctl `in_oetf` combo index */
  in_oetf: number;
}

/**
 * Map a scene-referred pipeline working space directly to OpenDRT.dctl's
 * `in_gamut` and `in_oetf` uniform indices so the handoff can never drift.
 */
export function getOpenDrtInputSync(space: WorkingSpaceId): OpenDrtInputSync {
  switch (space) {
    case 'aces2065_1':
      return { in_gamut: 1, in_oetf: 0 }; // i_ap0, ioetf_linear
    case 'acescg':
      return { in_gamut: 2, in_oetf: 0 }; // i_ap1, ioetf_linear
    case 'acescct':
      return { in_gamut: 2, in_oetf: 3 }; // i_ap1, ioetf_acescct
    case 'dwg_linear':
      return { in_gamut: 14, in_oetf: 0 }; // i_davinciwg, ioetf_linear
    case 'dwg_intermediate':
      return { in_gamut: 14, in_oetf: 1 }; // i_davinciwg, ioetf_davinci_intermediate
  }
}

export interface OpenDrtDisplayMeta {
  presetIndex: number;
  label: string;
  canvasColorSpace: PredefinedColorSpace;
  /** Pure power EOTF used by OpenDRT for this preset (null for PQ/HLG/XYZ where sRGB TRC remap does not apply) */
  openDrtPowerGamma: number | null;
  exportProfile: 'srgb' | 'display-p3' | 'none';
}

export const OPENDRT_DISPLAY_PRESETS: readonly OpenDrtDisplayMeta[] = [
  { presetIndex: 0, label: 'Rec.1886 (2.4 / Rec.709)', canvasColorSpace: 'srgb', openDrtPowerGamma: 2.4, exportProfile: 'srgb' },
  { presetIndex: 1, label: 'sRGB Display (2.2 / Rec.709)', canvasColorSpace: 'srgb', openDrtPowerGamma: 2.2, exportProfile: 'srgb' },
  { presetIndex: 2, label: 'Display P3 (2.2 / P3-D65)', canvasColorSpace: 'display-p3', openDrtPowerGamma: 2.2, exportProfile: 'display-p3' },
  { presetIndex: 3, label: 'DCI P3-D60 (2.6)', canvasColorSpace: 'display-p3', openDrtPowerGamma: null, exportProfile: 'none' },
  { presetIndex: 4, label: 'DCI P3-DCI (2.6)', canvasColorSpace: 'display-p3', openDrtPowerGamma: null, exportProfile: 'none' },
  { presetIndex: 5, label: 'DCI XYZ (2.6)', canvasColorSpace: 'srgb', openDrtPowerGamma: null, exportProfile: 'none' },
  { presetIndex: 6, label: 'Rec.2100 PQ (P3 Limited)', canvasColorSpace: 'display-p3', openDrtPowerGamma: null, exportProfile: 'none' },
  { presetIndex: 7, label: 'Rec.2100 HLG (P3 Limited)', canvasColorSpace: 'display-p3', openDrtPowerGamma: null, exportProfile: 'none' },
  { presetIndex: 8, label: 'Dolby PQ (P3-D65)', canvasColorSpace: 'display-p3', openDrtPowerGamma: null, exportProfile: 'none' },
];

export function getOpenDrtDisplayMeta(presetIndex: number): OpenDrtDisplayMeta {
  return OPENDRT_DISPLAY_PRESETS[presetIndex] ?? OPENDRT_DISPLAY_PRESETS[1]!;
}

/**
 * Map a log working space to Primera.dctl / PrimeraSplit.dctl `p_tf` combo box index.
 */
export function getPrimeraTfIndex(space: WorkingSpaceId): number {
  switch (space) {
    case 'acescct':
      return 4; // TF_ACESCCT
    case 'dwg_intermediate':
      return 5; // TF_DI
    default:
      return 4; // Default to ACEScct framing
  }
}
