export type DctlParamType =
  | 'SLIDER_FLOAT'
  | 'SLIDER_INT'
  | 'VALUE_BOX'
  | 'CHECK_BOX'
  | 'COMBO_BOX';

export interface DctlParamBase {
  name: string;
  label: string;
  type: DctlParamType;
  tooltip?: string;
}

export interface DctlSliderFloatParam extends DctlParamBase {
  type: 'SLIDER_FLOAT';
  default: number;
  min: number;
  max: number;
  step: number;
}

export interface DctlSliderIntParam extends DctlParamBase {
  type: 'SLIDER_INT';
  default: number;
  min: number;
  max: number;
  step: number;
}

export interface DctlValueBoxParam extends DctlParamBase {
  type: 'VALUE_BOX';
  default: number;
}

export interface DctlCheckBoxParam extends DctlParamBase {
  type: 'CHECK_BOX';
  default: 0 | 1;
}

export interface DctlComboBoxParam extends DctlParamBase {
  type: 'COMBO_BOX';
  default: number;
  enumValues: string[];
  labels: string[];
}

export type DctlUiParam =
  | DctlSliderFloatParam
  | DctlSliderIntParam
  | DctlValueBoxParam
  | DctlCheckBoxParam
  | DctlComboBoxParam;

export interface DctlUiSchema {
  params: DctlUiParam[];
  /** Combo-box enum identifier -> integer index constants */
  enumConstants: Record<string, number>;
}

export interface UniformField {
  name: string;
  wgslFieldName: string;
  wgslType: 'f32' | 'i32';
  offsetBytes: number;
  sizeBytes: number;
  defaultValue: number;
}

export interface UniformLayout {
  structName: string;
  fields: UniformField[];
  byteSize: number;
}

export type DctlDiagnosticStage =
  | 'preprocess'
  | 'parse'
  | 'codegen'
  | 'wgsl'
  | 'lint';

export interface DctlDiagnostic {
  severity: 'error' | 'warning' | 'info';
  stage?: DctlDiagnosticStage;
  line: number;
  column: number;
  message: string;
}

export interface DctlCompileTimings {
  preprocessMs: number;
  parseMs: number;
  codegenMs: number;
  totalMs: number;
}

export interface DctlCompileStats {
  sourceLines: number;
  preprocessedLines: number;
  wgslLines: number;
  paramCount: number;
  uniformByteSize: number;
  macroCount: number;
  functions: string[];
  structs: string[];
}

export type DctlEntryKind = 'scalar' | 'texture';

export interface DctlCompileOptions {
  /** Virtual `#include` header registry */
  headers?: Record<string, string>;
  /** Extra preprocessor `#define` overrides */
  defines?: Record<string, string | number>;
  /** Compute shader workgroup size, defaults to [16, 16] */
  workgroupSize?: [number, number];
}

export interface DctlCompileResult {
  ok: boolean;
  wgsl: string;
  preprocessedCode: string;
  schema: DctlUiSchema;
  uniformLayout: UniformLayout;
  entryKind: DctlEntryKind;
  diagnostics: DctlDiagnostic[];
  timings: DctlCompileTimings;
  stats: DctlCompileStats;
  /** Pack param values (by DCTL param name) + image width/height into uniform buffer bytes */
  packUniforms: (
    values: Record<string, number>,
    width: number,
    height: number,
    target?: ArrayBuffer,
  ) => ArrayBuffer;
}
