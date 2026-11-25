export type Mat3 = readonly [
  number, number, number,
  number, number, number,
  number, number, number,
];

export type Vec3 = readonly [number, number, number];

export type WorkingSpaceId =
  | 'acescg'
  | 'acescct'
  | 'aces2065_1'
  | 'dwg_linear'
  | 'dwg_intermediate';

export type IdtId =
  | 'srgb_texture'
  | 'rec709_g24'
  | 'display_p3'
  | 'linear_srgb'
  | 'aces2065_1'
  | 'acescg'
  | 'acescct'
  | 'dwg_intermediate'
  | 'arri_logc3'
  | 'arri_logc4'
  | 'red_log3g10'
  | 'sony_slog3'
  | 'panasonic_vlog'
  | 'apple_log';

export type InputTransferId =
  | 'linear'
  | 'srgb'
  | 'gamma24'
  | 'acescct'
  | 'di'
  | 'logc3'
  | 'logc4'
  | 'redlog3g10'
  | 'slog3'
  | 'vlog'
  | 'apple_log';

export type DisplayTrcMode = 'colorsync_srgb' | 'direct_opendrt';

export interface IdtDefinition {
  id: IdtId;
  label: string;
  category: 'Display / Stills' | 'ACES / Working' | 'Camera Log';
  transfer: InputTransferId;
  /** 3x3 row-major matrix converting linearized input RGB to ACEScg (AP1, D60) */
  toAcescg: Mat3;
  /** 3x3 row-major matrix converting linearized input RGB to DaVinci Wide Gamut (D65) */
  toDwgLinear: Mat3;
}

export interface WorkingSpaceDefinition {
  id: WorkingSpaceId;
  label: string;
  isLog: boolean;
  gamut: 'ap0' | 'ap1' | 'dwg';
}
