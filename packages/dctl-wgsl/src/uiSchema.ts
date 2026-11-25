import type {
  DctlDiagnostic,
  DctlUiParam,
  DctlUiSchema,
  UniformField,
  UniformLayout,
} from './types.ts';

/**
 * Split a comma-separated argument list while respecting nested `{...}`, `(...)`,
 * and quoted string literals.
 */
function splitTopLevelArgs(argStr: string): string[] {
  const args: string[] = [];
  let current = '';
  let braceDepth = 0;
  let parenDepth = 0;
  let inString: '"' | "'" | null = null;
  let escaped = false;

  for (let i = 0; i < argStr.length; i++) {
    const ch = argStr[i]!;
    if (inString) {
      current += ch;
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === inString) {
        inString = null;
      }
      continue;
    }

    if (ch === '"' || ch === "'") {
      inString = ch;
      current += ch;
    } else if (ch === '{') {
      braceDepth++;
      current += ch;
    } else if (ch === '}') {
      braceDepth--;
      current += ch;
    } else if (ch === '(') {
      parenDepth++;
      current += ch;
    } else if (ch === ')') {
      parenDepth--;
      current += ch;
    } else if (ch === ',' && braceDepth === 0 && parenDepth === 0) {
      args.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }

  if (current.trim().length > 0 || args.length > 0) {
    args.push(current.trim());
  }
  return args;
}

function parseBraceList(raw: string): string[] {
  const trimmed = raw.trim();
  const inner =
    trimmed.startsWith('{') && trimmed.endsWith('}')
      ? trimmed.slice(1, -1)
      : trimmed;
  return splitTopLevelArgs(inner).map((item) => item.trim());
}

function parseNumberLiteral(raw: string): number {
  const cleaned = raw.trim().replace(/[fFlLuU]+$/, '');
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : NaN;
}

function unquoteString(raw: string): string {
  const trimmed = raw.trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'"))
  ) {
    return trimmed
      .slice(1, -1)
      .replace(/\\n/g, '\n')
      .replace(/\\t/g, '\t')
      .replace(/\\"/g, '"')
      .replace(/\\\\/g, '\\');
  }
  return trimmed;
}

export function parseDefineUiParams(
  argText: string,
  line: number,
  schema: DctlUiSchema,
  diagnostics: DctlDiagnostic[],
): void {
  const args = splitTopLevelArgs(argText);
  if (args.length < 4) {
    diagnostics.push({
      severity: 'error',
      line,
      column: 1,
      message: `DEFINE_UI_PARAMS expects at least 4 arguments, got ${args.length}`,
    });
    return;
  }

  const name = args[0]!;
  const label = unquoteString(args[1]!);
  const rawType = args[2]!;

  switch (rawType) {
    case 'DCTLUI_SLIDER_FLOAT': {
      if (args.length < 7) {
        diagnostics.push({
          severity: 'error',
          line,
          column: 1,
          message: `DEFINE_UI_PARAMS(${name}, DCTLUI_SLIDER_FLOAT) requires 7 arguments`,
        });
        return;
      }
      const def = parseNumberLiteral(args[3]!);
      const min = parseNumberLiteral(args[4]!);
      const max = parseNumberLiteral(args[5]!);
      const step = parseNumberLiteral(args[6]!);
      schema.params.push({
        name,
        label,
        type: 'SLIDER_FLOAT',
        default: Number.isNaN(def) ? 0 : def,
        min: Number.isNaN(min) ? 0 : min,
        max: Number.isNaN(max) ? 1 : max,
        step: Number.isNaN(step) ? 0.001 : step,
      });
      return;
    }

    case 'DCTLUI_SLIDER_INT': {
      if (args.length < 7) {
        diagnostics.push({
          severity: 'error',
          line,
          column: 1,
          message: `DEFINE_UI_PARAMS(${name}, DCTLUI_SLIDER_INT) requires 7 arguments`,
        });
        return;
      }
      const def = Math.trunc(parseNumberLiteral(args[3]!));
      const min = Math.trunc(parseNumberLiteral(args[4]!));
      const max = Math.trunc(parseNumberLiteral(args[5]!));
      const step = Math.trunc(parseNumberLiteral(args[6]!));
      schema.params.push({
        name,
        label,
        type: 'SLIDER_INT',
        default: Number.isNaN(def) ? 0 : def,
        min: Number.isNaN(min) ? 0 : min,
        max: Number.isNaN(max) ? 10 : max,
        step: Number.isNaN(step) || step <= 0 ? 1 : step,
      });
      return;
    }

    case 'DCTLUI_VALUE_BOX': {
      const def = parseNumberLiteral(args[3]!);
      schema.params.push({
        name,
        label,
        type: 'VALUE_BOX',
        default: Number.isNaN(def) ? 0 : def,
      });
      return;
    }

    case 'DCTLUI_CHECK_BOX': {
      const def = parseNumberLiteral(args[3]!);
      schema.params.push({
        name,
        label,
        type: 'CHECK_BOX',
        default: def ? 1 : 0,
      });
      return;
    }

    case 'DCTLUI_COMBO_BOX': {
      if (args.length < 6) {
        diagnostics.push({
          severity: 'error',
          line,
          column: 1,
          message: `DEFINE_UI_PARAMS(${name}, DCTLUI_COMBO_BOX) requires 6 arguments`,
        });
        return;
      }
      const def = Math.trunc(parseNumberLiteral(args[3]!));
      const enumValues = parseBraceList(args[4]!);
      const labels = parseBraceList(args[5]!).map(unquoteString);
      enumValues.forEach((enumName, idx) => {
        if (enumName.length > 0) {
          schema.enumConstants[enumName] = idx;
        }
      });
      schema.params.push({
        name,
        label,
        type: 'COMBO_BOX',
        default: Number.isNaN(def) ? 0 : def,
        enumValues,
        labels: labels.length === enumValues.length ? labels : enumValues,
      });
      return;
    }

    default: {
      diagnostics.push({
        severity: 'error',
        line,
        column: 1,
        message: `Unsupported DCTL UI parameter type "${rawType}" for "${name}"`,
      });
    }
  }
}

export interface PendingTooltip {
  target: string;
  text: string;
  line: number;
}

export function parseDefineUiTooltip(
  argText: string,
  line: number,
  pending: PendingTooltip[],
): void {
  const args = splitTopLevelArgs(argText);
  if (args.length < 2) return;
  const target = unquoteString(args[0]!);
  const text = unquoteString(args.slice(1).join(', '));
  pending.push({ target, text, line });
}

/**
 * Resolve `DEFINE_UI_TOOLTIP` entries against extracted parameters.
 * DaVinci Resolve matches tooltips by UI label; we also support matching by parameter name.
 * Tooltips targeting inactive/commented-out controls (such as OpenDRT Stickshift controls)
 * are silently ignored.
 */
export function attachTooltips(
  schema: DctlUiSchema,
  pending: PendingTooltip[],
): void {
  for (const tip of pending) {
    const byLabel = schema.params.find((p) => p.label === tip.target);
    if (byLabel) {
      byLabel.tooltip = tip.text;
      continue;
    }
    const byName = schema.params.find((p) => p.name === tip.target);
    if (byName) {
      byName.tooltip = tip.text;
    }
  }
}

export function paramWgslType(param: DctlUiParam): 'f32' | 'i32' {
  switch (param.type) {
    case 'SLIDER_FLOAT':
    case 'VALUE_BOX':
      return 'f32';
    case 'SLIDER_INT':
    case 'CHECK_BOX':
    case 'COMBO_BOX':
      return 'i32';
  }
}

export function buildUniformLayout(schema: DctlUiSchema): {
  layout: UniformLayout;
  packUniforms: (
    values: Record<string, number>,
    width: number,
    height: number,
    target?: ArrayBuffer,
  ) => ArrayBuffer;
} {
  const fields: UniformField[] = [
    {
      name: '__dctl_width',
      wgslFieldName: '_dctl_width',
      wgslType: 'i32',
      offsetBytes: 0,
      sizeBytes: 4,
      defaultValue: 0,
    },
    {
      name: '__dctl_height',
      wgslFieldName: '_dctl_height',
      wgslType: 'i32',
      offsetBytes: 4,
      sizeBytes: 4,
      defaultValue: 0,
    },
  ];

  let offset = 8;
  for (const param of schema.params) {
    const wgslType = paramWgslType(param);
    fields.push({
      name: param.name,
      wgslFieldName: `u_${param.name}`,
      wgslType,
      offsetBytes: offset,
      sizeBytes: 4,
      defaultValue: param.default,
    });
    offset += 4;
  }

  // Uniform buffer size must be a multiple of 16 bytes (minimum 16 bytes)
  const byteSize = Math.max(16, Math.ceil(offset / 16) * 16);

  const layout: UniformLayout = {
    structName: 'DctlParams',
    fields,
    byteSize,
  };

  const packUniforms = (
    values: Record<string, number>,
    width: number,
    height: number,
    target?: ArrayBuffer,
  ): ArrayBuffer => {
    const buf =
      target && target.byteLength >= byteSize
        ? target
        : new ArrayBuffer(byteSize);
    const view = new DataView(buf);
    view.setInt32(0, Math.trunc(width), true);
    view.setInt32(4, Math.trunc(height), true);

    for (let i = 2; i < fields.length; i++) {
      const f = fields[i]!;
      const raw = values[f.name];
      const val =
        raw !== undefined && Number.isFinite(raw) ? raw : f.defaultValue;
      if (f.wgslType === 'f32') {
        view.setFloat32(f.offsetBytes, val, true);
      } else {
        view.setInt32(f.offsetBytes, Math.trunc(val), true);
      }
    }
    return buf;
  };

  return { layout, packUniforms };
}
