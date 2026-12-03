import type {
  DctlCompileOptions,
  DctlDiagnostic,
  DctlUiSchema,
} from './types.ts';
import {
  attachTooltips,
  parseDefineUiParams,
  parseDefineUiTooltip,
  type PendingTooltip,
} from './uiSchema.ts';

interface MacroDef {
  name: string;
  params: string[] | null; // null = object-like macro
  body: string;
}

export interface PreprocessResult {
  code: string;
  schema: DctlUiSchema;
  diagnostics: DctlDiagnostic[];
  macroCount: number;
}

/**
 * Strip C comments (`// ...` and `/* ... *\/`) while preserving exact line count
 * and leaving string/character literals untouched.
 */
function stripCommentsPreserveLines(source: string): string {
  const out: string[] = [];
  let i = 0;
  const n = source.length;
  let inString: '"' | "'" | null = null;
  let escaped = false;

  while (i < n) {
    const ch = source[i]!;
    const next = source[i + 1];

    if (inString) {
      out.push(ch);
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === inString) {
        inString = null;
      }
      i++;
      continue;
    }

    if (ch === '"' || ch === "'") {
      inString = ch;
      out.push(ch);
      i++;
      continue;
    }

    if (ch === '/' && next === '/') {
      i += 2;
      while (i < n && source[i] !== '\n') {
        i++;
      }
      continue;
    }

    if (ch === '/' && next === '*') {
      i += 2;
      out.push(' ');
      while (i < n) {
        if (source[i] === '*' && source[i + 1] === '/') {
          i += 2;
          break;
        }
        if (source[i] === '\n') {
          out.push('\n');
        }
        i++;
      }
      continue;
    }

    out.push(ch);
    i++;
  }

  return out.join('');
}

/**
 * Join backslash line continuations (`\\\n`) while keeping total line count aligned
 * by emitting trailing empty lines after joined directives/expressions.
 */
function joinLineContinuations(source: string): string[] {
  const normalized = source.replace(/\r\n?/g, '\n');
  const rawLines = normalized.split('\n');
  const result: string[] = [];

  let i = 0;
  while (i < rawLines.length) {
    let line = rawLines[i]!;
    let joinedCount = 0;
    while (line.endsWith('\\') && i + 1 < rawLines.length) {
      line = line.slice(0, -1) + rawLines[i + 1]!;
      i++;
      joinedCount++;
    }
    result.push(line);
    for (let k = 0; k < joinedCount; k++) {
      result.push('');
    }
    i++;
  }
  return result;
}

/**
 * Evaluate a C preprocessor `#if` / `#elif` constant integer expression.
 */
function evaluatePpExpr(
  expr: string,
  macros: Map<string, MacroDef>,
): number {
  // Handle `defined(NAME)` and `defined NAME` before macro expansion
  const withDefined = expr.replace(
    /\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)/g,
    (_m, g1: string | undefined, g2: string | undefined) => {
      const name = g1 ?? g2 ?? '';
      return macros.has(name) ? '1' : '0';
    },
  );

  // Expand remaining object-like macros
  const expanded = expandMacrosInText(withDefined, macros, new Set());

  // Tokenize into numbers, identifiers (replaced with 0 per C99), and operators
  const tokens: string[] = [];
  const tokenRe =
    /0x[0-9a-fA-F]+|\d+|[A-Za-z_][A-Za-z0-9_]*|&&|\|\||==|!=|<=|>=|<<|>>|[()!~+\-*/%<>&^|?:]/g;
  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(expanded)) !== null) {
    tokens.push(m[0]);
  }

  let pos = 0;
  const peek = () => tokens[pos];
  const consume = () => tokens[pos++];

  const parseTernary = (): number => {
    const cond = parseOr();
    if (peek() === '?') {
      consume();
      const t = parseTernary();
      if (peek() === ':') consume();
      const f = parseTernary();
      return cond !== 0 ? t : f;
    }
    return cond;
  };
  const parseOr = (): number => {
    let v = parseAnd();
    while (peek() === '||') {
      consume();
      const r = parseAnd();
      v = v !== 0 || r !== 0 ? 1 : 0;
    }
    return v;
  };
  const parseAnd = (): number => {
    let v = parseBitOr();
    while (peek() === '&&') {
      consume();
      const r = parseBitOr();
      v = v !== 0 && r !== 0 ? 1 : 0;
    }
    return v;
  };
  const parseBitOr = (): number => {
    let v = parseBitXor();
    while (peek() === '|') {
      consume();
      v = v | parseBitXor();
    }
    return v;
  };
  const parseBitXor = (): number => {
    let v = parseBitAnd();
    while (peek() === '^') {
      consume();
      v = v ^ parseBitAnd();
    }
    return v;
  };
  const parseBitAnd = (): number => {
    let v = parseEq();
    while (peek() === '&') {
      consume();
      v = v & parseEq();
    }
    return v;
  };
  const parseEq = (): number => {
    let v = parseRel();
    while (peek() === '==' || peek() === '!=') {
      const op = consume();
      const r = parseRel();
      v = op === '==' ? (v === r ? 1 : 0) : v !== r ? 1 : 0;
    }
    return v;
  };
  const parseRel = (): number => {
    let v = parseShift();
    while (
      peek() === '<' ||
      peek() === '<=' ||
      peek() === '>' ||
      peek() === '>='
    ) {
      const op = consume();
      const r = parseShift();
      if (op === '<') v = v < r ? 1 : 0;
      else if (op === '<=') v = v <= r ? 1 : 0;
      else if (op === '>') v = v > r ? 1 : 0;
      else v = v >= r ? 1 : 0;
    }
    return v;
  };
  const parseShift = (): number => {
    let v = parseAdd();
    while (peek() === '<<' || peek() === '>>') {
      const op = consume();
      const r = parseAdd();
      v = op === '<<' ? v << r : v >> r;
    }
    return v;
  };
  const parseAdd = (): number => {
    let v = parseMul();
    while (peek() === '+' || peek() === '-') {
      const op = consume();
      const r = parseMul();
      v = op === '+' ? v + r : v - r;
    }
    return v;
  };
  const parseMul = (): number => {
    let v = parseUnary();
    while (peek() === '*' || peek() === '/' || peek() === '%') {
      const op = consume();
      const r = parseUnary();
      if (op === '*') v = v * r;
      else if (op === '/') v = r !== 0 ? Math.trunc(v / r) : 0;
      else v = r !== 0 ? v % r : 0;
    }
    return v;
  };
  const parseUnary = (): number => {
    const t = peek();
    if (t === '+') {
      consume();
      return parseUnary();
    }
    if (t === '-') {
      consume();
      return -parseUnary();
    }
    if (t === '!') {
      consume();
      return parseUnary() === 0 ? 1 : 0;
    }
    if (t === '~') {
      consume();
      return ~parseUnary();
    }
    return parsePrimary();
  };
  const parsePrimary = (): number => {
    const t = peek();
    if (t === '(') {
      consume();
      const v = parseTernary();
      if (peek() === ')') consume();
      return v;
    }
    if (t === undefined) return 0;
    consume();
    if (t.startsWith('0x') || t.startsWith('0X')) {
      return Number.parseInt(t, 16) || 0;
    }
    if (/^\d+$/.test(t)) {
      return Number.parseInt(t, 10) || 0;
    }
    // Undefined identifiers evaluate to 0 in C preprocessor `#if`
    return 0;
  };

  return parseTernary();
}

/**
 * Parse arguments for a function-like macro invocation starting at `(`.
 * Returns `{ args, endIndex }` (where `endIndex` is index right after matching `)`).
 */
function parseMacroCallArgs(
  text: string,
  openParenIndex: number,
): { args: string[]; endIndex: number } | null {
  let depth = 0;
  let inString: '"' | "'" | null = null;
  let escaped = false;
  let current = '';
  const args: string[] = [];

  for (let i = openParenIndex; i < text.length; i++) {
    const ch = text[i]!;
    if (inString) {
      current += ch;
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === inString) inString = null;
      continue;
    }

    if (ch === '"' || ch === "'") {
      inString = ch;
      current += ch;
      continue;
    }

    if (ch === '(') {
      if (depth > 0) current += ch;
      depth++;
    } else if (ch === ')') {
      depth--;
      if (depth === 0) {
        if (current.trim().length > 0 || args.length > 0) {
          args.push(current.trim());
        }
        return { args, endIndex: i + 1 };
      }
      current += ch;
    } else if (ch === ',' && depth === 1) {
      args.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  return null;
}

function substituteParams(
  body: string,
  params: string[],
  args: string[],
): string {
  const paramMap = new Map<string, string>();
  for (let i = 0; i < params.length; i++) {
    paramMap.set(params[i]!, args[i] ?? '');
  }

  let out = '';
  let i = 0;
  let inString: '"' | "'" | null = null;
  let escaped = false;

  while (i < body.length) {
    const ch = body[i]!;
    if (inString) {
      out += ch;
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === inString) inString = null;
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") {
      inString = ch;
      out += ch;
      i++;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let end = i + 1;
      while (end < body.length && /[A-Za-z0-9_]/.test(body[end]!)) end++;
      const ident = body.slice(i, end);
      out += paramMap.has(ident) ? paramMap.get(ident)! : ident;
      i = end;
      continue;
    }
    out += ch;
    i++;
  }
  return out;
}

/**
 * Expand `#define` macros in `text`, guarding against recursive self-expansion.
 */
function expandMacrosInText(
  text: string,
  macros: Map<string, MacroDef>,
  disabled: Set<string>,
): string {
  if (macros.size === 0) return text;

  let out = '';
  let i = 0;
  let inString: '"' | "'" | null = null;
  let escaped = false;

  while (i < text.length) {
    const ch = text[i]!;
    if (inString) {
      out += ch;
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === inString) inString = null;
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") {
      inString = ch;
      out += ch;
      i++;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let end = i + 1;
      while (end < text.length && /[A-Za-z0-9_]/.test(text[end]!)) end++;
      const ident = text.slice(i, end);
      const def = macros.get(ident);
      if (def && !disabled.has(ident)) {
        if (def.params === null) {
          const nextDisabled = new Set(disabled);
          nextDisabled.add(ident);
          out += expandMacrosInText(def.body, macros, nextDisabled);
          i = end;
          continue;
        }
        // Function-like macro: check for `(` skipping whitespace
        let p = end;
        while (p < text.length && (text[p] === ' ' || text[p] === '\t')) p++;
        if (text[p] === '(') {
          const parsed = parseMacroCallArgs(text, p);
          if (parsed) {
            const expandedArgs = parsed.args.map((a) =>
              expandMacrosInText(a, macros, disabled),
            );
            const replaced = substituteParams(
              def.body,
              def.params,
              expandedArgs,
            );
            const nextDisabled = new Set(disabled);
            nextDisabled.add(ident);
            out += expandMacrosInText(replaced, macros, nextDisabled);
            i = parsed.endIndex;
            continue;
          }
        }
      }
      out += ident;
      i = end;
      continue;
    }

    out += ch;
    i++;
  }
  return out;
}

/**
 * Normalize Resolve DCTL storage/address-space qualifiers into parseable C99.
 */
function normalizeDctlQualifiers(line: string): string {
  // Replace outside string literals
  let out = '';
  let i = 0;
  let inString: '"' | "'" | null = null;
  let escaped = false;

  const replacements: Record<string, string> = {
    __DEVICE__: '',
    __HOST__: '',
    __GLOBAL__: '',
    __LOCAL__: '',
    __PRIVATE__: '',
    __CONSTANTREF__: '',
    __CONSTANT__: 'const',
    __TEXTURE__: '__dctl_texture_t',
  };

  while (i < line.length) {
    const ch = line[i]!;
    if (inString) {
      out += ch;
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === inString) inString = null;
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") {
      inString = ch;
      out += ch;
      i++;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let end = i + 1;
      while (end < line.length && /[A-Za-z0-9_]/.test(line[end]!)) end++;
      const ident = line.slice(i, end);
      if (ident in replacements) {
        out += replacements[ident]!;
      } else {
        out += ident;
      }
      i = end;
      continue;
    }
    out += ch;
    i++;
  }
  return out;
}

interface CondFrame {
  parentActive: boolean;
  branchTaken: boolean;
  currentlyActive: boolean;
}

/**
 * Preprocess a Resolve `.dctl` file:
 * - Strips comments while preserving line numbering
 * - Evaluates `#include`, `#define`, `#undef`, `#ifdef`/`#ifndef`/`#if`/`#elif`/`#else`/`#endif`, `#line`
 * - Extracts active `DEFINE_UI_PARAMS(...)` and `DEFINE_UI_TOOLTIP(...)` into `DctlUiSchema`
 * - Expands macros and normalizes DCTL qualifiers for `tree-sitter-c`
 */
export function preprocessDctl(
  source: string,
  options: DctlCompileOptions = {},
): PreprocessResult {
  const diagnostics: DctlDiagnostic[] = [];
  const schema: DctlUiSchema = { params: [], enumConstants: {} };
  const pendingTooltips: PendingTooltip[] = [];

  const macros = new Map<string, MacroDef>([
    ['__RESOLVE_VER_MAJOR__', { name: '__RESOLVE_VER_MAJOR__', params: null, body: '19' }],
    ['__RESOLVE_VER_MINOR__', { name: '__RESOLVE_VER_MINOR__', params: null, body: '1' }],
    ['DEVICE_IS_METAL', { name: 'DEVICE_IS_METAL', params: null, body: '0' }],
    ['DEVICE_IS_CUDA', { name: 'DEVICE_IS_CUDA', params: null, body: '0' }],
    ['DEVICE_IS_OPENCL', { name: 'DEVICE_IS_OPENCL', params: null, body: '0' }],
  ]);

  if (options.defines) {
    for (const [k, v] of Object.entries(options.defines)) {
      macros.set(k, { name: k, params: null, body: String(v) });
    }
  }

  const headers = options.headers ?? {};
  const outputLines: string[] = [];

  function processLines(
    rawSource: string,
    includeDepth: number,
  ): void {
    if (includeDepth > 16) {
      diagnostics.push({
        severity: 'error',
        line: 1,
        column: 1,
        message: 'Maximum #include nesting depth exceeded (possible circular include)',
      });
      return;
    }

    const stripped = stripCommentsPreserveLines(rawSource);
    const lines = joinLineContinuations(stripped);
    const condStack: CondFrame[] = [];

    const isActive = (): boolean =>
      condStack.length === 0 || condStack[condStack.length - 1]!.currentlyActive;

    for (let idx = 0; idx < lines.length; idx++) {
      const lineNum = idx + 1;
      const line = lines[idx]!;
      const trimmed = line.trim();

      // Preprocessor directives
      if (trimmed.startsWith('#')) {
        const dirMatch = /^#\s*([A-Za-z_][A-Za-z0-9_]*)\s*(.*)$/.exec(trimmed);
        if (!dirMatch) {
          outputLines.push('');
          continue;
        }
        const directive = dirMatch[1]!;
        const rest = dirMatch[2]!.trim();

        if (directive === 'ifdef' || directive === 'ifndef') {
          const name = rest.split(/\s+/)[0] ?? '';
          const parentActive = isActive();
          const cond =
            directive === 'ifdef' ? macros.has(name) : !macros.has(name);
          const active = parentActive && cond;
          condStack.push({
            parentActive,
            branchTaken: active,
            currentlyActive: active,
          });
          outputLines.push('');
          continue;
        }

        if (directive === 'if') {
          const parentActive = isActive();
          const cond = parentActive ? evaluatePpExpr(rest, macros) !== 0 : false;
          condStack.push({
            parentActive,
            branchTaken: cond,
            currentlyActive: cond,
          });
          outputLines.push('');
          continue;
        }

        if (directive === 'elif') {
          const top = condStack[condStack.length - 1];
          if (!top) {
            diagnostics.push({
              severity: 'error',
              line: lineNum,
              column: 1,
              message: '#elif without matching #if',
            });
          } else if (!top.parentActive || top.branchTaken) {
            top.currentlyActive = false;
          } else {
            const cond = evaluatePpExpr(rest, macros) !== 0;
            top.currentlyActive = cond;
            if (cond) top.branchTaken = true;
          }
          outputLines.push('');
          continue;
        }

        if (directive === 'else') {
          const top = condStack[condStack.length - 1];
          if (!top) {
            diagnostics.push({
              severity: 'error',
              line: lineNum,
              column: 1,
              message: '#else without matching #if',
            });
          } else {
            top.currentlyActive = top.parentActive && !top.branchTaken;
            top.branchTaken = true;
          }
          outputLines.push('');
          continue;
        }

        if (directive === 'endif') {
          if (condStack.length === 0) {
            diagnostics.push({
              severity: 'error',
              line: lineNum,
              column: 1,
              message: '#endif without matching #if',
            });
          } else {
            condStack.pop();
          }
          outputLines.push('');
          continue;
        }

        if (!isActive()) {
          outputLines.push('');
          continue;
        }

        if (directive === 'line' || directive === 'pragma') {
          outputLines.push('');
          continue;
        }

        if (directive === 'define') {
          // Function-like macro: #define NAME(a, b) body (no space before `(`!)
          const fnMatch =
            /^([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)\s*(.*)$/.exec(rest);
          if (fnMatch) {
            const name = fnMatch[1]!;
            const paramStr = fnMatch[2]!.trim();
            const params =
              paramStr.length === 0
                ? []
                : paramStr.split(',').map((p) => p.trim());
            macros.set(name, { name, params, body: fnMatch[3]!.trim() });
          } else {
            const objMatch = /^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$/.exec(rest);
            if (objMatch) {
              const name = objMatch[1]!;
              macros.set(name, {
                name,
                params: null,
                body: (objMatch[2] ?? '').trim(),
              });
            }
          }
          outputLines.push('');
          continue;
        }

        if (directive === 'undef') {
          const name = rest.split(/\s+/)[0] ?? '';
          macros.delete(name);
          outputLines.push('');
          continue;
        }

        if (directive === 'include') {
          const incMatch = /^["<]([^">]+)[">]/.exec(rest);
          const headerName = incMatch?.[1];
          if (!headerName) {
            diagnostics.push({
              severity: 'error',
              line: lineNum,
              column: 1,
              message: `Malformed #include directive: ${trimmed}`,
            });
            outputLines.push('');
            continue;
          }
          const headerSrc = headers[headerName];
          if (headerSrc === undefined) {
            diagnostics.push({
              severity: 'error',
              line: lineNum,
              column: 1,
              message: `Included header "${headerName}" not found in virtual header registry`,
            });
            outputLines.push('');
            continue;
          }
          processLines(headerSrc, includeDepth + 1);
          continue;
        }

        diagnostics.push({
          severity: 'warning',
          line: lineNum,
          column: 1,
          message: `Ignoring unsupported preprocessor directive #${directive}`,
        });
        outputLines.push('');
        continue;
      }

      if (!isActive()) {
        outputLines.push('');
        continue;
      }

      // Extract DEFINE_UI_PARAMS(...)
      const uiParamMatch = /^DEFINE_UI_PARAMS\s*\((.*)\)\s*;?\s*$/.exec(trimmed);
      if (uiParamMatch) {
        parseDefineUiParams(uiParamMatch[1]!, lineNum, schema, diagnostics);
        outputLines.push('');
        continue;
      }

      // Extract DEFINE_UI_TOOLTIP(...)
      const uiTooltipMatch = /^DEFINE_UI_TOOLTIP\s*\((.*)\)\s*;?\s*$/.exec(
        trimmed,
      );
      if (uiTooltipMatch) {
        parseDefineUiTooltip(uiTooltipMatch[1]!, lineNum, pendingTooltips);
        outputLines.push('');
        continue;
      }

      // Unsupported Resolve LUT/ACES macros
      if (
        /^DEFINE_LUT\s*\(/.test(trimmed) ||
        /^DEFINE_ACES_PARAM\s*\(/.test(trimmed)
      ) {
        diagnostics.push({
          severity: 'error',
          line: lineNum,
          column: 1,
          message: `Unsupported DCTL directive: ${trimmed.split('(')[0]}`,
        });
        outputLines.push('');
        continue;
      }

      // Regular code line: expand macros, then normalize DCTL qualifiers
      const expanded = expandMacrosInText(line, macros, new Set());
      const normalized = normalizeDctlQualifiers(expanded);
      outputLines.push(normalized);
    }

    if (condStack.length > 0) {
      diagnostics.push({
        severity: 'error',
        line: lines.length,
        column: 1,
        message: 'Unterminated #if / #ifdef block (missing #endif)',
      });
    }
  }

  processLines(source, 0);
  attachTooltips(schema, pendingTooltips);

  return {
    code: outputLines.join('\n'),
    schema,
    diagnostics: diagnostics.map((d) => ({ ...d, stage: d.stage ?? 'preprocess' })),
    macroCount: macros.size,
  };
}
