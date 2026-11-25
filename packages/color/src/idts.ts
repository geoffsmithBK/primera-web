import { gamutConversionMatrix, MAT3_IDENTITY, PRIMARIES } from './matrices.ts';
import { linearizeInputChannel } from './transferFunctions.ts';
import { mulMat3Vec3 } from './matrices.ts';
import type {
  IdtDefinition,
  IdtId,
  InputTransferId,
  Vec3,
  WorkingSpaceDefinition,
  WorkingSpaceId,
} from './types.ts';

function makeIdt(
  id: IdtId,
  label: string,
  category: IdtDefinition['category'],
  transfer: InputTransferId,
  primariesKey: keyof typeof PRIMARIES,
): IdtDefinition {
  const src = PRIMARIES[primariesKey]!;
  return {
    id,
    label,
    category,
    transfer,
    toAcescg:
      primariesKey === 'ap1'
        ? MAT3_IDENTITY
        : gamutConversionMatrix(src, PRIMARIES.ap1!),
    toDwgLinear:
      primariesKey === 'dwg'
        ? MAT3_IDENTITY
        : gamutConversionMatrix(src, PRIMARIES.dwg!),
  };
}

export const IDT_LIST: readonly IdtDefinition[] = [
  makeIdt('srgb_texture', 'sRGB (Texture / Stills)', 'Display / Stills', 'srgb', 'rec709'),
  makeIdt('display_p3', 'Display P3 (Stills)', 'Display / Stills', 'srgb', 'p3d65'),
  makeIdt('rec709_g24', 'Rec.709 (Gamma 2.4)', 'Display / Stills', 'gamma24', 'rec709'),
  makeIdt('linear_srgb', 'Linear sRGB / Rec.709', 'Display / Stills', 'linear', 'rec709'),

  makeIdt('aces2065_1', 'ACES2065-1 (Linear AP0)', 'ACES / Working', 'linear', 'ap0'),
  makeIdt('acescg', 'ACEScg (Linear AP1)', 'ACES / Working', 'linear', 'ap1'),
  makeIdt('acescct', 'ACEScct (Log AP1)', 'ACES / Working', 'acescct', 'ap1'),
  makeIdt('dwg_intermediate', 'DaVinci Wide Gamut / Intermediate', 'ACES / Working', 'di', 'dwg'),

  makeIdt('arri_logc3', 'ARRI LogC3 (AWG3)', 'Camera Log', 'logc3', 'awg3'),
  makeIdt('arri_logc4', 'ARRI LogC4 (AWG4)', 'Camera Log', 'logc4', 'awg4'),
  makeIdt('red_log3g10', 'RED Log3G10 (REDWideGamutRGB)', 'Camera Log', 'redlog3g10', 'rwg'),
  makeIdt('sony_slog3', 'Sony S-Log3 (S-Gamut3.Cine)', 'Camera Log', 'slog3', 'sgamut3cine'),
  makeIdt('panasonic_vlog', 'Panasonic V-Log (V-Gamut)', 'Camera Log', 'vlog', 'vgamut'),
  makeIdt('apple_log', 'Apple Log (Rec.2020)', 'Camera Log', 'apple_log', 'rec2020'),
];

export const IDT_MAP: Record<IdtId, IdtDefinition> = Object.fromEntries(
  IDT_LIST.map((d) => [d.id, d]),
) as Record<IdtId, IdtDefinition>;

export const WORKING_SPACES: Record<WorkingSpaceId, WorkingSpaceDefinition> = {
  acescg: { id: 'acescg', label: 'ACEScg (Linear AP1)', isLog: false, gamut: 'ap1' },
  acescct: { id: 'acescct', label: 'ACEScct (Log AP1)', isLog: true, gamut: 'ap1' },
  aces2065_1: { id: 'aces2065_1', label: 'ACES2065-1 (Linear AP0)', isLog: false, gamut: 'ap0' },
  dwg_linear: { id: 'dwg_linear', label: 'DaVinci Wide Gamut (Linear)', isLog: false, gamut: 'dwg' },
  dwg_intermediate: { id: 'dwg_intermediate', label: 'DaVinci Intermediate (Log)', isLog: true, gamut: 'dwg' },
};

export const INPUT_TRANSFER_IDS: Record<InputTransferId, number> = {
  linear: 0,
  srgb: 1,
  gamma24: 2,
  acescct: 3,
  di: 4,
  logc3: 5,
  logc4: 6,
  redlog3g10: 7,
  slog3: 8,
  vlog: 9,
  apple_log: 10,
};

/**
 * Pure TypeScript reference IDT evaluation for unit tests & GPU parity checks.
 */
export function applyIdtCpu(
  rgb: Vec3,
  idtId: IdtId,
  targetSpace: 'acescg' | 'dwg_linear' = 'acescg',
): Vec3 {
  const def = IDT_MAP[idtId];
  const lin: Vec3 = [
    linearizeInputChannel(rgb[0], def.transfer),
    linearizeInputChannel(rgb[1], def.transfer),
    linearizeInputChannel(rgb[2], def.transfer),
  ];
  const mat = targetSpace === 'acescg' ? def.toAcescg : def.toDwgLinear;
  return mulMat3Vec3(mat, lin);
}
