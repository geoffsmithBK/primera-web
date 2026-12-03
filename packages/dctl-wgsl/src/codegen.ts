import type { Node as TSNode } from 'web-tree-sitter';
import { DCTL_WGSL_PRELUDE } from './prelude.ts';
import type {
  DctlDiagnostic,
  DctlEntryKind,
  DctlUiSchema,
  UniformLayout,
} from './types.ts';

type PrimitiveType = 'f32' | 'i32' | 'u32' | 'bool' | 'void' | 'texture';
type VectorType = 'vec2f' | 'vec3f' | 'vec4f' | 'vec2i' | 'vec3i' | 'vec4i';

type CType =
  | PrimitiveType
  | VectorType
  | { kind: 'struct'; name: string }
  | { kind: 'array'; elem: CType; length: number }
  | { kind: 'ptr'; elem: CType };

interface StructDef {
  cName: string;
  wgslName: string;
  fields: Array<{ name: string; wgslName: string; type: CType }>;
}

interface FuncSig {
  cName: string;
  wgslName: string;
  returnType: CType;
  params: Array<{ name: string; type: CType }>;
}

interface VarBinding {
  wgslExpr: string;
  type: CType;
  isConst?: boolean;
}

interface TypedExpr {
  code: string;
  type: CType;
}

const WGSL_RESERVED_AND_BUILTINS = new Set<string>([
  // Keywords & reserved words
  'alias', 'break', 'case', 'const', 'const_assert', 'continue', 'continuing',
  'default', 'diagnostic', 'discard', 'else', 'enable', 'false', 'fn', 'for',
  'if', 'let', 'loop', 'override', 'requires', 'return', 'struct', 'switch',
  'true', 'var', 'while',
  'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm',
  'asm_fragment', 'async', 'attribute', 'auto', 'await', 'become', 'cast',
  'catch', 'class', 'co_await', 'co_return', 'co_yield', 'coherent',
  'column_major', 'common', 'compile', 'compile_fragment', 'concept',
  'const_cast', 'consteval', 'constexpr', 'constinit', 'crate', 'debugger',
  'decltype', 'delete', 'demote', 'demote_to_helper', 'do', 'dynamic_cast',
  'enum', 'explicit', 'export', 'extends', 'extern', 'external', 'fallthrough',
  'filter', 'final', 'finally', 'friend', 'from', 'fxgroup', 'get', 'goto',
  'groupshared', 'highp', 'impl', 'implements', 'import', 'inline', 'instanceof',
  'interface', 'layout', 'lowp', 'macro', 'macro_rules', 'match', 'mediump',
  'meta', 'mod', 'module', 'move', 'mut', 'mutable', 'namespace', 'new', 'nil',
  'noexcept', 'noinline', 'nointerpolation', 'non_coherent', 'noncoherent',
  'noperspective', 'null', 'nullptr', 'of', 'operator', 'package', 'packoffset',
  'partition', 'pass', 'patch', 'pixelfragment', 'precise', 'precision',
  'premerge', 'priv', 'protected', 'pub', 'public', 'readonly', 'ref',
  'regardless', 'register', 'reinterpret_cast', 'require', 'resource',
  'restrict', 'self', 'set', 'shared', 'sizeof', 'smooth', 'snorm', 'static',
  'static_assert', 'static_cast', 'std', 'subroutine', 'super', 'target',
  'template', 'this', 'thread_local', 'throw', 'trait', 'try', 'type', 'typedef',
  'typeid', 'typename', 'typeof', 'union', 'unless', 'unorm', 'unsafe',
  'unsized', 'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl', 'where',
  'with', 'writeonly', 'yield',
  // Predeclared types & built-ins
  'bool', 'f16', 'f32', 'i32', 'u32', 'vec2', 'vec3', 'vec4',
  'mat2x2', 'mat2x3', 'mat2x4', 'mat3x2', 'mat3x3', 'mat3x4',
  'mat4x2', 'mat4x3', 'mat4x4', 'array', 'atomic', 'ptr', 'sampler',
  'abs', 'acos', 'acosh', 'all', 'any', 'asin', 'asinh', 'atan', 'atan2',
  'atanh', 'bitcast', 'ceil', 'clamp', 'cos', 'cosh', 'countLeadingZeros',
  'countOneBits', 'countTrailingZeros', 'cross', 'degrees', 'determinant',
  'distance', 'dot', 'exp', 'exp2', 'extractBits', 'faceForward', 'firstLeadingBit',
  'firstTrailingBit', 'floor', 'fma', 'fract', 'frexp', 'insertBits',
  'inverseSqrt', 'ldexp', 'length', 'log', 'log2', 'max', 'min', 'mix', 'modf',
  'normalize', 'pow', 'quantizeToF16', 'radians', 'reflect', 'refract',
  'reverseBits', 'round', 'saturate', 'select', 'sign', 'sin', 'sinh',
  'smoothstep', 'sqrt', 'step', 'tan', 'tanh', 'textureDimensions',
  'textureLoad', 'textureStore', 'transpose', 'trunc', 'main',
]);

interface BuiltinSpec {
  wgslFn: string;
  argTypes: CType[];
  retType: CType;
}

const BUILTIN_FUNCS: Record<string, BuiltinSpec> = {
  _powf: { wgslFn: 'dctl_powf', argTypes: ['f32', 'f32'], retType: 'f32' },
  powf: { wgslFn: 'dctl_powf', argTypes: ['f32', 'f32'], retType: 'f32' },
  pow: { wgslFn: 'dctl_powf', argTypes: ['f32', 'f32'], retType: 'f32' },
  _expf: { wgslFn: 'dctl_expf', argTypes: ['f32'], retType: 'f32' },
  expf: { wgslFn: 'dctl_expf', argTypes: ['f32'], retType: 'f32' },
  _exp2f: { wgslFn: 'dctl_exp2f', argTypes: ['f32'], retType: 'f32' },
  exp2f: { wgslFn: 'dctl_exp2f', argTypes: ['f32'], retType: 'f32' },
  _exp10f: { wgslFn: 'dctl_exp10f', argTypes: ['f32'], retType: 'f32' },
  exp10f: { wgslFn: 'dctl_exp10f', argTypes: ['f32'], retType: 'f32' },
  _logf: { wgslFn: 'dctl_logf', argTypes: ['f32'], retType: 'f32' },
  logf: { wgslFn: 'dctl_logf', argTypes: ['f32'], retType: 'f32' },
  _log2f: { wgslFn: 'dctl_log2f', argTypes: ['f32'], retType: 'f32' },
  log2f: { wgslFn: 'dctl_log2f', argTypes: ['f32'], retType: 'f32' },
  _log10f: { wgslFn: 'dctl_log10f', argTypes: ['f32'], retType: 'f32' },
  log10f: { wgslFn: 'dctl_log10f', argTypes: ['f32'], retType: 'f32' },
  _sqrtf: { wgslFn: 'dctl_sqrtf', argTypes: ['f32'], retType: 'f32' },
  sqrtf: { wgslFn: 'dctl_sqrtf', argTypes: ['f32'], retType: 'f32' },
  _rsqrtf: { wgslFn: 'dctl_rsqrtf', argTypes: ['f32'], retType: 'f32' },
  _fmaxf: { wgslFn: 'dctl_fmaxf', argTypes: ['f32', 'f32'], retType: 'f32' },
  fmaxf: { wgslFn: 'dctl_fmaxf', argTypes: ['f32', 'f32'], retType: 'f32' },
  _fminf: { wgslFn: 'dctl_fminf', argTypes: ['f32', 'f32'], retType: 'f32' },
  fminf: { wgslFn: 'dctl_fminf', argTypes: ['f32', 'f32'], retType: 'f32' },
  _fabs: { wgslFn: 'dctl_fabs', argTypes: ['f32'], retType: 'f32' },
  _fabsf: { wgslFn: 'dctl_fabs', argTypes: ['f32'], retType: 'f32' },
  fabsf: { wgslFn: 'dctl_fabs', argTypes: ['f32'], retType: 'f32' },
  _floorf: { wgslFn: 'dctl_floorf', argTypes: ['f32'], retType: 'f32' },
  floorf: { wgslFn: 'dctl_floorf', argTypes: ['f32'], retType: 'f32' },
  _ceilf: { wgslFn: 'dctl_ceilf', argTypes: ['f32'], retType: 'f32' },
  ceilf: { wgslFn: 'dctl_ceilf', argTypes: ['f32'], retType: 'f32' },
  _round: { wgslFn: 'dctl_round', argTypes: ['f32'], retType: 'f32' },
  roundf: { wgslFn: 'dctl_round', argTypes: ['f32'], retType: 'f32' },
  _truncf: { wgslFn: 'dctl_truncf', argTypes: ['f32'], retType: 'f32' },
  _fmod: { wgslFn: 'dctl_fmod', argTypes: ['f32', 'f32'], retType: 'f32' },
  fmodf: { wgslFn: 'dctl_fmod', argTypes: ['f32', 'f32'], retType: 'f32' },
  _sinf: { wgslFn: 'dctl_sinf', argTypes: ['f32'], retType: 'f32' },
  sinf: { wgslFn: 'dctl_sinf', argTypes: ['f32'], retType: 'f32' },
  _cosf: { wgslFn: 'dctl_cosf', argTypes: ['f32'], retType: 'f32' },
  cosf: { wgslFn: 'dctl_cosf', argTypes: ['f32'], retType: 'f32' },
  _tanf: { wgslFn: 'dctl_tanf', argTypes: ['f32'], retType: 'f32' },
  tanf: { wgslFn: 'dctl_tanf', argTypes: ['f32'], retType: 'f32' },
  _asinf: { wgslFn: 'dctl_asinf', argTypes: ['f32'], retType: 'f32' },
  _acosf: { wgslFn: 'dctl_acosf', argTypes: ['f32'], retType: 'f32' },
  _atanf: { wgslFn: 'dctl_atanf', argTypes: ['f32'], retType: 'f32' },
  _atan2f: { wgslFn: 'dctl_atan2f', argTypes: ['f32', 'f32'], retType: 'f32' },
  atan2f: { wgslFn: 'dctl_atan2f', argTypes: ['f32', 'f32'], retType: 'f32' },
  _sinhf: { wgslFn: 'dctl_sinhf', argTypes: ['f32'], retType: 'f32' },
  _coshf: { wgslFn: 'dctl_coshf', argTypes: ['f32'], retType: 'f32' },
  _tanhf: { wgslFn: 'dctl_tanhf', argTypes: ['f32'], retType: 'f32' },
  tanhf: { wgslFn: 'dctl_tanhf', argTypes: ['f32'], retType: 'f32' },
  _clampf: { wgslFn: 'dctl_clampf', argTypes: ['f32', 'f32', 'f32'], retType: 'f32' },
  _saturatef: { wgslFn: 'dctl_saturatef', argTypes: ['f32'], retType: 'f32' },
  _copysignf: { wgslFn: 'dctl_copysignf', argTypes: ['f32', 'f32'], retType: 'f32' },
  _hypotf: { wgslFn: 'dctl_hypotf', argTypes: ['f32', 'f32'], retType: 'f32' },
  _fdimf: { wgslFn: 'dctl_fdimf', argTypes: ['f32', 'f32'], retType: 'f32' },
  _fmaf: { wgslFn: 'dctl_fmaf', argTypes: ['f32', 'f32', 'f32'], retType: 'f32' },
  _tex2D: { wgslFn: 'dctl_tex2d', argTypes: ['texture', 'i32', 'i32'], retType: 'f32' },
  make_float2: { wgslFn: 'vec2<f32>', argTypes: ['f32', 'f32'], retType: 'vec2f' },
  make_float3: { wgslFn: 'vec3<f32>', argTypes: ['f32', 'f32', 'f32'], retType: 'vec3f' },
  make_float4: { wgslFn: 'vec4<f32>', argTypes: ['f32', 'f32', 'f32', 'f32'], retType: 'vec4f' },
  make_int2: { wgslFn: 'vec2<i32>', argTypes: ['i32', 'i32'], retType: 'vec2i' },
  make_int3: { wgslFn: 'vec3<i32>', argTypes: ['i32', 'i32', 'i32'], retType: 'vec3i' },
  make_int4: { wgslFn: 'vec4<i32>', argTypes: ['i32', 'i32', 'i32', 'i32'], retType: 'vec4i' },
};

function sanitizeIdent(name: string): string {
  if (
    WGSL_RESERVED_AND_BUILTINS.has(name) ||
    name.startsWith('dctl_') ||
    name.startsWith('_arg_') ||
    name.startsWith('_tmp_')
  ) {
    return `v_${name}`;
  }
  return name;
}

function isFloatVec(t: CType): t is 'vec2f' | 'vec3f' | 'vec4f' {
  return t === 'vec2f' || t === 'vec3f' || t === 'vec4f';
}

function isIntVec(t: CType): t is 'vec2i' | 'vec3i' | 'vec4i' {
  return t === 'vec2i' || t === 'vec3i' || t === 'vec4i';
}

function isVec(t: CType): t is VectorType {
  return isFloatVec(t) || isIntVec(t);
}

function vecScalarType(t: VectorType): 'f32' | 'i32' {
  return isFloatVec(t) ? 'f32' : 'i32';
}

function typeEquals(a: CType, b: CType): boolean {
  if (typeof a === 'string' && typeof b === 'string') return a === b;
  if (typeof a === 'object' && typeof b === 'object') {
    if (a.kind !== b.kind) return false;
    if (a.kind === 'struct' && b.kind === 'struct') return a.name === b.name;
    if (a.kind === 'ptr' && b.kind === 'ptr') return typeEquals(a.elem, b.elem);
    if (a.kind === 'array' && b.kind === 'array') {
      return a.length === b.length && typeEquals(a.elem, b.elem);
    }
  }
  return false;
}

function decodeCharLiteral(text: string): number {
  const inner = text.slice(1, -1);
  if (inner.startsWith('\\')) {
    const esc = inner[1];
    switch (esc) {
      case 'n': return 10;
      case 'r': return 13;
      case 't': return 9;
      case '0': return 0;
      case '\\': return 92;
      case "'": return 39;
      case '"': return 34;
      default: return esc ? esc.charCodeAt(0) : 0;
    }
  }
  return inner.length > 0 ? inner.charCodeAt(0) : 0;
}

function formatFloatLiteral(raw: string): string {
  const s = raw.replace(/[fFlL]+$/, '');
  // Handle leading dot `.5` or trailing dot `1.`
  let out = s;
  if (out.startsWith('.')) out = '0' + out;
  if (out.endsWith('.')) out = out + '0';
  // Check for exponent without decimal (`1e-6` is valid in WGSL as `1e-6f`)
  if (!out.includes('.') && !/[eE]/.test(out)) {
    out = out + '.0';
  }
  return `${out}f`;
}

export interface CodegenResult {
  wgsl: string;
  entryKind: DctlEntryKind;
  diagnostics: DctlDiagnostic[];
  functions: string[];
  structs: string[];
}

export class DctlWgslCodegen {
  private readonly structs = new Map<string, StructDef>();
  private readonly typedefAliases = new Map<string, CType>();
  private readonly funcs = new Map<string, FuncSig>();
  private readonly globalScope = new Map<string, VarBinding>();
  private readonly scopes: Array<Map<string, VarBinding>> = [];
  private readonly diagnostics: DctlDiagnostic[] = [];
  private tempCounter = 0;
  private currentReturnType: CType = 'void';

  constructor(
    private readonly schema: DctlUiSchema,
    private readonly uniformLayout: UniformLayout,
    private readonly workgroupSize: [number, number] = [16, 16],
  ) {
    // Register UI parameters in global scope (read via uniform struct)
    for (const field of this.uniformLayout.fields) {
      if (field.name.startsWith('__dctl_')) continue;
      this.globalScope.set(field.name, {
        wgslExpr: `dctl_params.${field.wgslFieldName}`,
        type: field.wgslType,
        isConst: true,
      });
    }
    // Register combo-box enum constants in global scope
    for (const [enumName, idx] of Object.entries(this.schema.enumConstants)) {
      this.globalScope.set(enumName, {
        wgslExpr: `${idx}i`,
        type: 'i32',
        isConst: true,
      });
    }
  }

  private error(node: TSNode, message: string, stage: 'parse' | 'codegen' = 'codegen'): void {
    this.diagnostics.push({
      severity: 'error',
      stage,
      line: node.startPosition.row + 1,
      column: node.startPosition.column + 1,
      message,
    });
  }

  private warn(node: TSNode, message: string): void {
    this.diagnostics.push({
      severity: 'warning',
      stage: 'codegen',
      line: node.startPosition.row + 1,
      column: node.startPosition.column + 1,
      message,
    });
  }

  private nextTemp(): string {
    return `_tmp_${this.tempCounter++}`;
  }

  private pushScope(): void {
    this.scopes.push(new Map());
  }

  private popScope(): void {
    this.scopes.pop();
  }

  private declareVar(cName: string, binding: VarBinding): void {
    const scope = this.scopes[this.scopes.length - 1] ?? this.globalScope;
    scope.set(cName, binding);
  }

  private lookupVar(cName: string): VarBinding | undefined {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      const found = this.scopes[i]!.get(cName);
      if (found) return found;
    }
    return this.globalScope.get(cName);
  }

  private wgslTypeName(t: CType): string {
    if (typeof t === 'string') {
      switch (t) {
        case 'f32': return 'f32';
        case 'i32': return 'i32';
        case 'u32': return 'u32';
        case 'bool': return 'bool';
        case 'void': return 'void';
        case 'texture': return 'i32';
        case 'vec2f': return 'vec2<f32>';
        case 'vec3f': return 'vec3<f32>';
        case 'vec4f': return 'vec4<f32>';
        case 'vec2i': return 'vec2<i32>';
        case 'vec3i': return 'vec3<i32>';
        case 'vec4i': return 'vec4<i32>';
      }
    }
    if (t.kind === 'struct') {
      return this.structs.get(t.name)?.wgslName ?? `dctl_s_${t.name}`;
    }
    if (t.kind === 'array') {
      return `array<${this.wgslTypeName(t.elem)}, ${t.length}>`;
    }
    return `ptr<function, ${this.wgslTypeName(t.elem)}>`;
  }

  private resolveTypeName(raw: string): CType {
    const cleaned = raw
      .replace(/\b(const|volatile|static|inline|register|restrict|signed)\b/g, '')
      .replace(/\s+/g, ' ')
      .trim();

    switch (cleaned) {
      case 'float':
      case 'double':
      case 'half':
        return 'f32';
      case 'int':
      case 'short':
      case 'long':
      case 'long int':
      case 'long long':
      case 'char':
        return 'i32';
      case 'unsigned':
      case 'unsigned int':
      case 'unsigned short':
      case 'unsigned long':
      case 'unsigned char':
      case 'uint':
      case 'size_t':
        return 'u32';
      case 'bool':
      case '_Bool':
        return 'bool';
      case 'void':
        return 'void';
      case '__dctl_texture_t':
        return 'texture';
      case 'float2': return 'vec2f';
      case 'float3': return 'vec3f';
      case 'float4': return 'vec4f';
      case 'int2': return 'vec2i';
      case 'int3': return 'vec3i';
      case 'int4': return 'vec4i';
    }

    const alias = this.typedefAliases.get(cleaned);
    if (alias) return alias;

    const structName = cleaned.startsWith('struct ')
      ? cleaned.slice(7).trim()
      : cleaned;
    if (this.structs.has(structName)) {
      return { kind: 'struct', name: structName };
    }

    return 'f32';
  }

  private extractBaseType(node: TSNode): CType {
    // Gather type_specifier / primitive_type / sized_type_specifier / type_identifier / struct_specifier
    const typeNode = node.childForFieldName('type');
    if (typeNode) {
      if (typeNode.type === 'struct_specifier') {
        const nameNode = typeNode.childForFieldName('name');
        if (nameNode) {
          return this.resolveTypeName(`struct ${nameNode.text}`);
        }
      }
      return this.resolveTypeName(typeNode.text);
    }
    return 'f32';
  }

  private unwrapDeclarator(
    decl: TSNode,
    baseType: CType,
  ): { name: string; type: CType; initNode: TSNode | null } {
    let cur: TSNode = decl;
    let type: CType = baseType;
    let initNode: TSNode | null = null;

    if (cur.type === 'init_declarator') {
      initNode = cur.childForFieldName('value');
      const inner = cur.childForFieldName('declarator');
      if (inner) cur = inner;
    }

    // Peel pointer_declarator, array_declarator, parenthesized_declarator
    while (true) {
      if (cur.type === 'pointer_declarator') {
        type = { kind: 'ptr', elem: type };
        const inner = cur.childForFieldName('declarator');
        if (!inner) break;
        cur = inner;
      } else if (cur.type === 'array_declarator') {
        const sizeNode = cur.childForFieldName('size');
        let length = 0;
        if (sizeNode) {
          const parsed = Number.parseInt(sizeNode.text, 10);
          if (Number.isFinite(parsed) && parsed > 0) length = parsed;
        }
        type = { kind: 'array', elem: type, length };
        const inner = cur.childForFieldName('declarator');
        if (!inner) break;
        cur = inner;
      } else if (cur.type === 'parenthesized_declarator') {
        const inner = cur.namedChild(0);
        if (!inner) break;
        cur = inner;
      } else {
        break;
      }
    }

    return { name: cur.text, type, initNode };
  }

  private collectSyntaxErrors(node: TSNode): void {
    if (node.isError || node.isMissing) {
      this.error(
        node,
        node.isMissing
          ? `Syntax error: missing "${node.type}"`
          : `Syntax error near "${node.text.slice(0, 40).replace(/\n/g, ' ')}"`,
      );
      return;
    }
    if (!node.hasError) return;
    for (let i = 0; i < node.childCount; i++) {
      const child = node.child(i);
      if (child && child.hasError) {
        this.collectSyntaxErrors(child);
      }
    }
  }

  public compile(root: TSNode): CodegenResult {
    if (root.hasError) {
      this.collectSyntaxErrors(root);
    }

    // Pass 1: collect typedefs, structs, function signatures
    const topLevelNodes: TSNode[] = [];
    for (let i = 0; i < root.namedChildCount; i++) {
      const child = root.namedChild(i);
      if (!child) continue;
      topLevelNodes.push(child);

      if (child.type === 'type_definition') {
        this.registerTypeDefinition(child);
      } else if (child.type === 'struct_specifier') {
        this.registerNamedStruct(child);
      } else if (child.type === 'function_definition') {
        this.registerFunctionSignature(child);
      } else if (child.type === 'declaration') {
        // Check if this is a standalone `struct Foo { ... };` or function prototype
        const typeNode = child.childForFieldName('type');
        if (typeNode?.type === 'struct_specifier') {
          this.registerNamedStruct(typeNode);
        }
        for (const decl of child.childrenForFieldName('declarator')) {
          if (decl && decl.type === 'function_declarator') {
            this.registerFunctionPrototype(child, decl);
          }
        }
      }
    }

    // Validate `transform` entry point
    const transformSig = this.funcs.get('transform');
    let entryKind: DctlEntryKind = 'scalar';
    if (!transformSig) {
      this.error(root, 'Missing required DCTL entry point: transform(...)');
    } else if (transformSig.params.length === 7 || transformSig.params.length === 8) {
      const p4 = transformSig.params[4]!;
      entryKind = p4.type === 'texture' ? 'texture' : 'scalar';
    } else {
      this.error(
        root,
        `Unsupported transform() signature with ${transformSig.params.length} parameters (expected 7 or 8)`,
      );
    }

    // Pass 2: emit WGSL sections
    const sections: string[] = [];

    // Bindings & uniform buffer struct
    sections.push(this.emitBindingsAndUniforms());
    sections.push(DCTL_WGSL_PRELUDE);

    // User structs
    if (this.structs.size > 0) {
      const structLines: string[] = ['// ── User Structs ─────────────────────────────────────────────────────────────'];
      for (const s of this.structs.values()) {
        structLines.push(`struct ${s.wgslName} {`);
        for (const f of s.fields) {
          structLines.push(`  ${f.wgslName}: ${this.wgslTypeName(f.type)},`);
        }
        structLines.push('}');
      }
      sections.push(structLines.join('\n'));
    }

    // Top-level constants / variables
    const globalDecls: string[] = [];
    for (const node of topLevelNodes) {
      if (node.type === 'declaration') {
        const declCode = this.emitTopLevelDeclaration(node);
        if (declCode) globalDecls.push(declCode);
      }
    }
    if (globalDecls.length > 0) {
      sections.push(
        `// ── Global Constants ─────────────────────────────────────────────────────────\n${globalDecls.join('\n')}`,
      );
    }

    // Functions
    const funcBlocks: string[] = [];
    for (const node of topLevelNodes) {
      if (node.type === 'function_definition') {
        funcBlocks.push(this.emitFunctionDefinition(node));
      }
    }
    if (funcBlocks.length > 0) {
      sections.push(
        `// ── DCTL Functions ───────────────────────────────────────────────────────────\n${funcBlocks.join('\n\n')}`,
      );
    }

    // Compute entry point
    if (transformSig) {
      sections.push(this.emitComputeEntry(transformSig, entryKind));
    }

    return {
      wgsl: sections.join('\n\n') + '\n',
      entryKind,
      diagnostics: this.diagnostics,
      functions: Array.from(this.funcs.keys()),
      structs: Array.from(this.structs.keys()),
    };
  }

  private emitBindingsAndUniforms(): string {
    const lines: string[] = [
      '// ── WebGPU Bindings & Uniforms ───────────────────────────────────────────────',
      '@group(0) @binding(0) var dctl_input_tex: texture_2d<f32>;',
      '@group(0) @binding(1) var dctl_output_tex: texture_storage_2d<rgba32float, write>;',
      '',
      `struct ${this.uniformLayout.structName} {`,
    ];
    for (const field of this.uniformLayout.fields) {
      lines.push(`  ${field.wgslFieldName}: ${field.wgslType},`);
    }
    // Pad trailing fields if byteSize > fields * 4 (explicit padding keeps layout crystal clear)
    const usedBytes = this.uniformLayout.fields.length * 4;
    const padCount = (this.uniformLayout.byteSize - usedBytes) / 4;
    for (let i = 0; i < padCount; i++) {
      lines.push(`  _pad_${i}: u32,`);
    }
    lines.push('}');
    lines.push(
      `@group(0) @binding(2) var<uniform> dctl_params: ${this.uniformLayout.structName};`,
    );
    return lines.join('\n');
  }

  private emitComputeEntry(sig: FuncSig, entryKind: DctlEntryKind): string {
    const [wgX, wgY] = this.workgroupSize;
    const returnsVec4 = sig.returnType === 'vec4f';
    const hasAlphaArg = sig.params.length === 8;

    const lines: string[] = [
      '// ── Compute Entry Point ──────────────────────────────────────────────────────',
      `@compute @workgroup_size(${wgX}, ${wgY})`,
      'fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
      '  let x = i32(gid.x);',
      '  let y = i32(gid.y);',
      '  if (x >= dctl_params._dctl_width || y >= dctl_params._dctl_height) {',
      '    return;',
      '  }',
      '  let in_px = textureLoad(dctl_input_tex, vec2<i32>(x, y), 0);',
    ];

    if (entryKind === 'texture') {
      const args = hasAlphaArg
        ? 'dctl_params._dctl_width, dctl_params._dctl_height, x, y, 0i, 1i, 2i, 3i'
        : 'dctl_params._dctl_width, dctl_params._dctl_height, x, y, 0i, 1i, 2i';
      lines.push(`  let out_val = ${sig.wgslName}(${args});`);
    } else {
      const args = hasAlphaArg
        ? 'dctl_params._dctl_width, dctl_params._dctl_height, x, y, in_px.x, in_px.y, in_px.z, in_px.w'
        : 'dctl_params._dctl_width, dctl_params._dctl_height, x, y, in_px.x, in_px.y, in_px.z';
      lines.push(`  let out_val = ${sig.wgslName}(${args});`);
    }

    if (returnsVec4) {
      lines.push('  textureStore(dctl_output_tex, vec2<i32>(x, y), out_val);');
    } else {
      lines.push(
        '  textureStore(dctl_output_tex, vec2<i32>(x, y), vec4<f32>(out_val, in_px.w));',
      );
    }
    lines.push('}');
    return lines.join('\n');
  }

  private registerTypeDefinition(node: TSNode): void {
    const typeNode = node.childForFieldName('type');
    const declNode = node.childForFieldName('declarator');
    if (!typeNode || !declNode) return;

    const aliasName = declNode.text.trim();
    if (typeNode.type === 'struct_specifier') {
      const fields = this.parseStructFields(typeNode);
      const wgslName = `dctl_s_${aliasName}`;
      this.structs.set(aliasName, { cName: aliasName, wgslName, fields });
      const tagNode = typeNode.childForFieldName('name');
      if (tagNode && tagNode.text !== aliasName) {
        this.structs.set(tagNode.text, { cName: tagNode.text, wgslName, fields });
      }
      return;
    }

    this.typedefAliases.set(aliasName, this.resolveTypeName(typeNode.text));
  }

  private registerNamedStruct(node: TSNode): void {
    const nameNode = node.childForFieldName('name');
    const bodyNode = node.childForFieldName('body');
    if (!nameNode || !bodyNode) return;
    const cName = nameNode.text.trim();
    if (this.structs.has(cName)) return;
    const fields = this.parseStructFields(node);
    this.structs.set(cName, {
      cName,
      wgslName: `dctl_s_${cName}`,
      fields,
    });
  }

  private parseStructFields(
    structNode: TSNode,
  ): Array<{ name: string; wgslName: string; type: CType }> {
    const body = structNode.childForFieldName('body');
    if (!body) return [];
    const fields: Array<{ name: string; wgslName: string; type: CType }> = [];

    for (let i = 0; i < body.namedChildCount; i++) {
      const fieldDecl = body.namedChild(i);
      if (!fieldDecl || fieldDecl.type !== 'field_declaration') continue;
      const baseType = this.extractBaseType(fieldDecl);
      const declarators = fieldDecl.childrenForFieldName('declarator');
      for (const decl of declarators) {
        if (!decl) continue;
        const { name, type } = this.unwrapDeclarator(decl, baseType);
        fields.push({ name, wgslName: sanitizeIdent(name), type });
      }
    }
    return fields;
  }

  private parseFunctionDeclarator(
    funcDecl: TSNode,
  ): { name: string; params: Array<{ name: string; type: CType }> } | null {
    let cur = funcDecl;
    while (cur.type === 'pointer_declarator' || cur.type === 'parenthesized_declarator') {
      const inner = cur.childForFieldName('declarator') ?? cur.namedChild(0);
      if (!inner) return null;
      cur = inner;
    }
    if (cur.type !== 'function_declarator') return null;

    const nameNode = cur.childForFieldName('declarator');
    const paramList = cur.childForFieldName('parameters');
    if (!nameNode) return null;

    const params: Array<{ name: string; type: CType }> = [];
    if (paramList) {
      for (let i = 0; i < paramList.namedChildCount; i++) {
        const p = paramList.namedChild(i);
        if (!p || p.type !== 'parameter_declaration') continue;
        const baseType = this.extractBaseType(p);
        const pDecl = p.childForFieldName('declarator');
        if (!pDecl) {
          // `void` parameter list
          if (baseType === 'void') continue;
          params.push({ name: `_p${i}`, type: baseType });
        } else {
          const { name, type } = this.unwrapDeclarator(pDecl, baseType);
          params.push({ name, type });
        }
      }
    }

    return { name: nameNode.text.trim(), params };
  }

  private registerFunctionSignature(node: TSNode): void {
    const returnType = this.extractBaseType(node);
    const decl = node.childForFieldName('declarator');
    if (!decl) return;
    const parsed = this.parseFunctionDeclarator(decl);
    if (!parsed) return;
    this.funcs.set(parsed.name, {
      cName: parsed.name,
      wgslName: `dctl_u_${parsed.name}`,
      returnType,
      params: parsed.params,
    });
  }

  private registerFunctionPrototype(declNode: TSNode, funcDecl: TSNode): void {
    const returnType = this.extractBaseType(declNode);
    const parsed = this.parseFunctionDeclarator(funcDecl);
    if (!parsed || this.funcs.has(parsed.name)) return;
    this.funcs.set(parsed.name, {
      cName: parsed.name,
      wgslName: `dctl_u_${parsed.name}`,
      returnType,
      params: parsed.params,
    });
  }

  private emitTopLevelDeclaration(node: TSNode): string | null {
    const baseType = this.extractBaseType(node);
    const declarators = node.childrenForFieldName('declarator');
    if (declarators.length === 0) return null;

    const lines: string[] = [];
    for (const decl of declarators) {
      if (!decl) continue;
      if (decl.type === 'function_declarator') continue; // prototype only

      const { name, type, initNode } = this.unwrapDeclarator(decl, baseType);
      const wgslName = sanitizeIdent(name);

      if (typeof type === 'object' && type.kind === 'array') {
        const { initCode, inferredLen } = this.emitArrayInitializer(
          type,
          initNode,
          [],
        );
        const finalType: CType = {
          kind: 'array',
          elem: type.elem,
          length: type.length || inferredLen,
        };
        // Module-scope `var<private>` allows runtime indexing without WGSL `const` restrictions
        this.globalScope.set(name, { wgslExpr: wgslName, type: finalType });
        lines.push(
          `var<private> ${wgslName}: ${this.wgslTypeName(finalType)} = ${initCode};`,
        );
      } else if (initNode) {
        const stmts: string[] = [];
        const expr = this.coerce(this.emitExpr(initNode, stmts), type);
        this.globalScope.set(name, {
          wgslExpr: wgslName,
          type,
          isConst: true,
        });
        lines.push(
          `const ${wgslName}: ${this.wgslTypeName(type)} = ${expr.code};`,
        );
      } else {
        this.globalScope.set(name, { wgslExpr: wgslName, type });
        lines.push(`var<private> ${wgslName}: ${this.wgslTypeName(type)};`);
      }
    }

    return lines.length > 0 ? lines.join('\n') : null;
  }

  /**
   * Find all parameter names that are mutated (directly, via field/index, or via `&param`)
   * inside a function body so we can emit local `var` shadows (WGSL params are immutable).
   */
  private findMutatedParams(body: TSNode, paramNames: Set<string>): Set<string> {
    const mutated = new Set<string>();

    const rootIdentOfLvalue = (lhs: TSNode | null): string | null => {
      let cur = lhs;
      while (cur) {
        if (cur.type === 'identifier') return cur.text;
        if (cur.type === 'field_expression') cur = cur.childForFieldName('argument');
        else if (cur.type === 'subscript_expression') cur = cur.childForFieldName('argument');
        else if (cur.type === 'parenthesized_expression') cur = cur.namedChild(0);
        else return null;
      }
      return null;
    };

    const walk = (n: TSNode): void => {
      if (n.type === 'assignment_expression') {
        const root = rootIdentOfLvalue(n.childForFieldName('left'));
        if (root && paramNames.has(root)) mutated.add(root);
      } else if (n.type === 'update_expression') {
        const root = rootIdentOfLvalue(n.childForFieldName('argument'));
        if (root && paramNames.has(root)) mutated.add(root);
      } else if (n.type === 'pointer_expression') {
        const op = n.childForFieldName('operator')?.text;
        if (op === '&') {
          const root = rootIdentOfLvalue(n.childForFieldName('argument'));
          if (root && paramNames.has(root)) mutated.add(root);
        }
      }
      for (let i = 0; i < n.namedChildCount; i++) {
        const c = n.namedChild(i);
        if (c) walk(c);
      }
    };

    walk(body);
    return mutated;
  }

  private emitFunctionDefinition(node: TSNode): string {
    const decl = node.childForFieldName('declarator');
    const body = node.childForFieldName('body');
    if (!decl || !body) return '';
    const parsed = this.parseFunctionDeclarator(decl);
    if (!parsed) return '';

    const sig = this.funcs.get(parsed.name)!;
    this.currentReturnType = sig.returnType;
    this.pushScope();

    const valueParamNames = new Set(
      sig.params
        .filter((p) => !(typeof p.type === 'object' && p.type.kind === 'ptr'))
        .map((p) => p.name),
    );
    const mutated = this.findMutatedParams(body, valueParamNames);

    const headerParams: string[] = [];
    const shadowDecls: string[] = [];

    for (const p of sig.params) {
      const wgslName = sanitizeIdent(p.name);
      const wgslType = this.wgslTypeName(p.type);
      if (mutated.has(p.name)) {
        const argName = `_arg_${wgslName}`;
        headerParams.push(`${argName}: ${wgslType}`);
        shadowDecls.push(`  var ${wgslName}: ${wgslType} = ${argName};`);
      } else {
        headerParams.push(`${wgslName}: ${wgslType}`);
      }
      this.declareVar(p.name, { wgslExpr: wgslName, type: p.type });
    }

    const retSuffix =
      sig.returnType === 'void'
        ? ''
        : ` -> ${this.wgslTypeName(sig.returnType)}`;
    const bodyLines = this.emitCompoundBody(body, '  ');
    this.popScope();

    const lines = [
      `fn ${sig.wgslName}(${headerParams.join(', ')})${retSuffix} {`,
      ...shadowDecls,
      ...bodyLines,
      '}',
    ];
    return lines.join('\n');
  }

  private emitCompoundBody(block: TSNode, indent: string): string[] {
    const lines: string[] = [];
    for (let i = 0; i < block.namedChildCount; i++) {
      const stmt = block.namedChild(i);
      if (!stmt) continue;
      lines.push(...this.emitStatement(stmt, indent));
    }
    return lines;
  }

  private emitStatement(node: TSNode, indent: string): string[] {
    switch (node.type) {
      case 'compound_statement': {
        this.pushScope();
        const inner = this.emitCompoundBody(node, indent + '  ');
        this.popScope();
        return [`${indent}{`, ...inner, `${indent}}`];
      }

      case 'declaration':
        return this.emitLocalDeclaration(node, indent);

      case 'expression_statement': {
        const expr = node.namedChild(0);
        if (!expr) return [];
        return this.emitEffectExpr(expr, indent);
      }

      case 'return_statement': {
        const val = node.namedChild(0);
        if (!val) return [`${indent}return;`];
        const stmts: string[] = [];
        const typed = this.coerce(
          this.emitExpr(val, stmts, indent),
          this.currentReturnType,
        );
        return [...stmts, `${indent}return ${typed.code};`];
      }

      case 'if_statement':
        return this.emitIfStatement(node, indent);

      case 'for_statement':
        return this.emitForStatement(node, indent);

      case 'while_statement': {
        const condNode = node.childForFieldName('condition');
        const bodyNode = node.childForFieldName('body');
        if (!condNode || !bodyNode) return [];
        const stmts: string[] = [];
        const cond = this.toBool(this.emitExpr(condNode, stmts, indent));
        const body = this.emitBracedBody(bodyNode, indent);
        if (stmts.length === 0) {
          return [`${indent}while (${cond.code}) {`, ...body, `${indent}}`];
        }
        return [
          `${indent}loop {`,
          ...stmts.map((s) => '  ' + s),
          `${indent}  if (!(${cond.code})) { break; }`,
          ...body,
          `${indent}}`,
        ];
      }

      case 'do_statement': {
        const condNode = node.childForFieldName('condition');
        const bodyNode = node.childForFieldName('body');
        if (!condNode || !bodyNode) return [];
        const body = this.emitBracedBody(bodyNode, indent);
        const stmts: string[] = [];
        const cond = this.toBool(this.emitExpr(condNode, stmts, indent + '  '));
        return [
          `${indent}loop {`,
          ...body,
          ...stmts,
          `${indent}  if (!(${cond.code})) { break; }`,
          `${indent}}`,
        ];
      }

      case 'switch_statement':
        return this.emitSwitchStatement(node, indent);

      case 'break_statement':
        return [`${indent}break;`];

      case 'continue_statement':
        return [`${indent}continue;`];

      case 'comment':
        return [];

      default:
        this.error(node, `Unsupported C statement kind "${node.type}"`);
        return [];
    }
  }

  private emitBracedBody(node: TSNode, indent: string): string[] {
    if (node.type === 'compound_statement') {
      this.pushScope();
      const inner = this.emitCompoundBody(node, indent + '  ');
      this.popScope();
      return inner;
    }
    this.pushScope();
    const inner = this.emitStatement(node, indent + '  ');
    this.popScope();
    return inner;
  }

  private emitIfStatement(node: TSNode, indent: string): string[] {
    const condNode = node.childForFieldName('condition');
    const consNode = node.childForFieldName('consequence');
    const altNode = node.childForFieldName('alternative');
    if (!condNode || !consNode) return [];

    const stmts: string[] = [];
    const cond = this.toBool(this.emitExpr(condNode, stmts, indent));
    const consBody = this.emitBracedBody(consNode, indent);
    const lines = [...stmts, `${indent}if (${cond.code}) {`, ...consBody];

    if (altNode) {
      // In tree-sitter-c, `alternative` is an `else_clause` wrapping the child statement
      const innerAlt =
        altNode.type === 'else_clause' ? altNode.namedChild(0) : altNode;
      if (innerAlt?.type === 'if_statement') {
        const elseIfStmts: string[] = [];
        const elseCondNode = innerAlt.childForFieldName('condition');
        // Check if else-if condition needs hoisted statements; if so, nest inside `else { ... }`
        const testStmts: string[] = [];
        if (elseCondNode) {
          this.emitExpr(elseCondNode, testStmts, indent + '  ');
        }
        if (testStmts.length === 0) {
          const emittedElseIf = this.emitIfStatement(innerAlt, indent);
          lines.push(`${indent}} else ${emittedElseIf[0]!.trimStart()}`);
          lines.push(...emittedElseIf.slice(1));
        } else {
          const emittedElseIf = this.emitIfStatement(innerAlt, indent + '  ');
          lines.push(`${indent}} else {`, ...emittedElseIf, `${indent}}`);
        }
        void elseIfStmts;
      } else if (innerAlt) {
        const altBody = this.emitBracedBody(innerAlt, indent);
        lines.push(`${indent}} else {`, ...altBody, `${indent}}`);
      } else {
        lines.push(`${indent}}`);
      }
    } else {
      lines.push(`${indent}}`);
    }
    return lines;
  }

  private emitForStatement(node: TSNode, indent: string): string[] {
    this.pushScope();
    const initNode = node.childForFieldName('initializer');
    const condNode = node.childForFieldName('condition');
    const updateNode = node.childForFieldName('update');
    const bodyNode = node.childForFieldName('body');

    const lines: string[] = [];
    let hasOuterScope = false;

    let initClause = '';
    if (initNode) {
      if (initNode.type === 'declaration') {
        const decls = this.emitLocalDeclaration(initNode, indent);
        if (decls.length === 1) {
          initClause = decls[0]!.trim().replace(/;$/, '');
        } else {
          // Multiple declarations in for-init: hoist into an enclosing block
          hasOuterScope = true;
          lines.push(`${indent}{`);
          lines.push(...decls.map((l) => '  ' + l));
        }
      } else {
        const eff = this.emitEffectExpr(initNode, indent);
        if (eff.length === 1) {
          initClause = eff[0]!.trim().replace(/;$/, '');
        } else {
          hasOuterScope = true;
          lines.push(`${indent}{`);
          lines.push(...eff.map((l) => '  ' + l));
        }
      }
    }

    const loopIndent = hasOuterScope ? indent + '  ' : indent;
    const condStmts: string[] = [];
    const condClause = condNode
      ? this.toBool(this.emitExpr(condNode, condStmts, loopIndent)).code
      : '';

    const updateLines = updateNode
      ? this.emitEffectExpr(updateNode, loopIndent)
      : [];
    const bodyLines = bodyNode ? this.emitBracedBody(bodyNode, loopIndent) : [];

    if (condStmts.length === 0 && updateLines.length <= 1) {
      const updClause =
        updateLines.length === 1
          ? updateLines[0]!.trim().replace(/;$/, '')
          : '';
      lines.push(
        `${loopIndent}for (${initClause}; ${condClause}; ${updClause}) {`,
        ...bodyLines,
        `${loopIndent}}`,
      );
    } else {
      if (initClause) {
        if (!hasOuterScope) {
          hasOuterScope = true;
          lines.push(`${indent}{`);
        }
        lines.push(`${indent}  ${initClause};`);
      }
      lines.push(`${loopIndent}loop {`);
      if (condClause) {
        lines.push(...condStmts.map((s) => '  ' + s));
        lines.push(`${loopIndent}  if (!(${condClause})) { break; }`);
      }
      lines.push(...bodyLines);
      if (updateLines.length > 0) {
        lines.push(`${loopIndent}  continuing {`);
        lines.push(...updateLines.map((u) => '    ' + u));
        lines.push(`${loopIndent}  }`);
      }
      lines.push(`${loopIndent}}`);
    }

    if (hasOuterScope) {
      lines.push(`${indent}}`);
    }
    this.popScope();
    return lines;
  }

  private emitSwitchStatement(node: TSNode, indent: string): string[] {
    const condNode = node.childForFieldName('condition');
    const bodyNode = node.childForFieldName('body');
    if (!condNode || !bodyNode) return [];

    const stmts: string[] = [];
    const selector = this.coerce(this.emitExpr(condNode, stmts, indent), 'i32');

    const lines = [...stmts, `${indent}switch (${selector.code}) {`];
    let hasDefault = false;

    const caseNodes: TSNode[] = [];
    for (let i = 0; i < bodyNode.namedChildCount; i++) {
      const c = bodyNode.namedChild(i);
      if (c && c.type === 'case_statement') caseNodes.push(c);
    }

    let pendingSelectors: string[] = [];

    const flushCase = (
      selectors: string[],
      isDefault: boolean,
      caseStmts: TSNode[],
    ): void => {
      this.pushScope();
      const emittedBody: string[] = [];
      for (const s of caseStmts) {
        if (s.type === 'break_statement') continue;
        emittedBody.push(...this.emitStatement(s, indent + '    '));
      }
      this.popScope();

      let header: string;
      if (isDefault && selectors.length > 0) {
        header = `case ${selectors.join(', ')}, default:`;
      } else if (isDefault) {
        header = 'default:';
      } else {
        header = `case ${selectors.join(', ')}:`;
      }

      if (emittedBody.length === 0) {
        lines.push(`${indent}  ${header} {}`);
      } else {
        lines.push(`${indent}  ${header} {`, ...emittedBody, `${indent}  }`);
      }
    };

    for (let i = 0; i < caseNodes.length; i++) {
      const cn = caseNodes[i]!;
      const valueNode = cn.childForFieldName('value');
      const isDefault = valueNode === null;
      if (isDefault) hasDefault = true;

      // Statements inside this case_statement (all named children except `value`)
      const caseStmts: TSNode[] = [];
      for (let j = 0; j < cn.namedChildCount; j++) {
        const ch = cn.namedChild(j);
        if (!ch || (valueNode && ch.id === valueNode.id)) continue;
        caseStmts.push(ch);
      }

      if (!isDefault && valueNode) {
        const valExpr = this.coerce(
          this.emitExpr(valueNode, stmts, indent),
          'i32',
        );
        pendingSelectors.push(valExpr.code);
      }

      // If this case has no statements and there's a next case, stack selectors (`case 1, 2:`)
      if (caseStmts.length === 0 && !isDefault && i + 1 < caseNodes.length) {
        continue;
      }

      flushCase(pendingSelectors, isDefault, caseStmts);
      pendingSelectors = [];
    }

    if (pendingSelectors.length > 0) {
      flushCase(pendingSelectors, false, []);
    }

    if (!hasDefault) {
      lines.push(`${indent}  default: {}`);
    }

    lines.push(`${indent}}`);
    return lines;
  }

  private emitLocalDeclaration(node: TSNode, indent: string): string[] {
    const baseType = this.extractBaseType(node);
    const isConstQual = node.children.some(
      (c) => c?.type === 'type_qualifier' && c.text === 'const',
    );
    const declarators = node.childrenForFieldName('declarator');
    const lines: string[] = [];

    for (const decl of declarators) {
      if (!decl) continue;
      const { name, type, initNode } = this.unwrapDeclarator(decl, baseType);
      const wgslName = sanitizeIdent(name);

      if (typeof type === 'object' && type.kind === 'array') {
        const stmts: string[] = [];
        const { initCode, inferredLen } = this.emitArrayInitializer(
          type,
          initNode,
          stmts,
          indent,
        );
        const finalType: CType = {
          kind: 'array',
          elem: type.elem,
          length: type.length || inferredLen,
        };
        this.declareVar(name, { wgslExpr: wgslName, type: finalType });
        lines.push(...stmts);
        if (initNode) {
          lines.push(
            `${indent}var ${wgslName}: ${this.wgslTypeName(finalType)} = ${initCode};`,
          );
        } else {
          lines.push(`${indent}var ${wgslName}: ${this.wgslTypeName(finalType)};`);
        }
        continue;
      }

      this.declareVar(name, { wgslExpr: wgslName, type, isConst: isConstQual });

      if (initNode) {
        const stmts: string[] = [];
        const expr = this.coerce(this.emitExpr(initNode, stmts, indent), type);
        lines.push(...stmts);
        // Use `let` for local `const` scalars/vectors (supports runtime expressions in WGSL!)
        const kw = isConstQual ? 'let' : 'var';
        lines.push(
          `${indent}${kw} ${wgslName}: ${this.wgslTypeName(type)} = ${expr.code};`,
        );
      } else {
        lines.push(`${indent}var ${wgslName}: ${this.wgslTypeName(type)};`);
      }
    }

    return lines;
  }

  private emitArrayInitializer(
    arrType: { kind: 'array'; elem: CType; length: number },
    initNode: TSNode | null,
    stmts: string[],
    indent = '',
  ): { initCode: string; inferredLen: number } {
    if (!initNode || initNode.type !== 'initializer_list') {
      const len = arrType.length || 1;
      return {
        initCode: `array<${this.wgslTypeName(arrType.elem)}, ${len}>()`,
        inferredLen: len,
      };
    }

    const items: string[] = [];
    for (let i = 0; i < initNode.namedChildCount; i++) {
      const elemNode = initNode.namedChild(i);
      if (!elemNode) continue;
      const expr = this.coerce(
        this.emitExpr(elemNode, stmts, indent),
        arrType.elem,
      );
      items.push(expr.code);
    }

    const finalLen = arrType.length || items.length;
    return {
      initCode: `array<${this.wgslTypeName(arrType.elem)}, ${finalLen}>(${items.join(', ')})`,
      inferredLen: finalLen,
    };
  }

  /**
   * Emit an expression used purely for its side effects (statement position),
   * splitting comma expressions (`a = 1, b = 2, c = 3;`) into sequential WGSL statements.
   */
  private emitEffectExpr(node: TSNode, indent: string): string[] {
    if (node.type === 'comma_expression') {
      const left = node.childForFieldName('left');
      const right = node.childForFieldName('right');
      return [
        ...(left ? this.emitEffectExpr(left, indent) : []),
        ...(right ? this.emitEffectExpr(right, indent) : []),
      ];
    }

    if (node.type === 'parenthesized_expression') {
      const inner = node.namedChild(0);
      return inner ? this.emitEffectExpr(inner, indent) : [];
    }

    if (node.type === 'assignment_expression') {
      const stmts: string[] = [];
      const line = this.emitAssignmentStatement(node, stmts, indent);
      return [...stmts, line];
    }

    if (node.type === 'update_expression') {
      const arg = node.childForFieldName('argument');
      const op = node.childForFieldName('operator')?.text;
      if (!arg || !op) return [];
      const stmts: string[] = [];
      const lhs = this.emitLvalue(arg, stmts, indent);
      const delta = lhs.type === 'f32' ? '1.0f' : lhs.type === 'u32' ? '1u' : '1i';
      const assignOp = op === '++' ? '+=' : '-=';
      return [...stmts, `${indent}${lhs.code} ${assignOp} ${delta};`];
    }

    const stmts: string[] = [];
    const expr = this.emitExpr(node, stmts, indent);
    if (expr.type === 'void') {
      return [...stmts, `${indent}${expr.code};`];
    }
    return [...stmts, `${indent}_ = ${expr.code};`];
  }

  private emitAssignmentStatement(
    node: TSNode,
    stmts: string[],
    indent: string,
  ): string {
    const leftNode = node.childForFieldName('left');
    const rightNode = node.childForFieldName('right');
    const op = node.childForFieldName('operator')?.text ?? '=';
    if (!leftNode || !rightNode) return '';

    const lhs = this.emitLvalue(leftNode, stmts, indent);
    const rhsRaw = this.emitExpr(rightNode, stmts, indent);

    if (op === '=') {
      const rhs = this.coerce(rhsRaw, lhs.type);
      return `${indent}${lhs.code} = ${rhs.code};`;
    }

    // Compound assignment on vector with scalar RHS (`rgb += tn_off`, `rgb *= ratio`)
    if (isVec(lhs.type) && !isVec(rhsRaw.type)) {
      const elemT = vecScalarType(lhs.type);
      const scalar = this.coerce(rhsRaw, elemT);
      if (op === '*=' || op === '/=') {
        return `${indent}${lhs.code} ${op} ${scalar.code};`;
      }
      // `+=` and `-=` require explicit vector broadcast in WGSL
      return `${indent}${lhs.code} ${op} ${this.wgslTypeName(lhs.type)}(${scalar.code});`;
    }

    if (op === '<<=' || op === '>>=') {
      const shiftRhs = this.coerce(rhsRaw, 'u32');
      return `${indent}${lhs.code} ${op} ${shiftRhs.code};`;
    }

    const rhs = this.coerce(rhsRaw, lhs.type);
    return `${indent}${lhs.code} ${op} ${rhs.code};`;
  }

  private emitLvalue(
    node: TSNode,
    stmts: string[],
    indent: string,
  ): TypedExpr {
    if (node.type === 'pointer_expression') {
      const op = node.childForFieldName('operator')?.text;
      const arg = node.childForFieldName('argument');
      if (op === '*' && arg) {
        const inner = this.emitExpr(arg, stmts, indent);
        if (typeof inner.type === 'object' && inner.type.kind === 'ptr') {
          return { code: `(*${inner.code})`, type: inner.type.elem };
        }
        return inner;
      }
    }
    return this.emitExpr(node, stmts, indent);
  }

  private toBool(expr: TypedExpr): TypedExpr {
    if (expr.type === 'bool') return expr;
    if (expr.type === 'f32') return { code: `(${expr.code} != 0.0f)`, type: 'bool' };
    if (expr.type === 'u32') return { code: `(${expr.code} != 0u)`, type: 'bool' };
    return { code: `(${expr.code} != 0i)`, type: 'bool' };
  }

  private coerce(expr: TypedExpr, target: CType): TypedExpr {
    if (typeEquals(expr.type, target)) return expr;
    if (target === 'void') return expr;
    if (target === 'bool') return this.toBool(expr);

    if (target === 'texture' && expr.type === 'i32') {
      return { code: expr.code, type: 'texture' };
    }
    if (target === 'i32' && expr.type === 'texture') {
      return { code: expr.code, type: 'i32' };
    }

    if (target === 'f32') {
      if (expr.type === 'i32' || expr.type === 'u32') {
        return { code: `f32(${expr.code})`, type: 'f32' };
      }
      if (expr.type === 'bool') {
        return { code: `select(0.0f, 1.0f, ${expr.code})`, type: 'f32' };
      }
    }

    if (target === 'i32') {
      if (expr.type === 'f32' || expr.type === 'u32') {
        return { code: `i32(${expr.code})`, type: 'i32' };
      }
      if (expr.type === 'bool') {
        return { code: `select(0i, 1i, ${expr.code})`, type: 'i32' };
      }
    }

    if (target === 'u32') {
      if (expr.type === 'i32' || expr.type === 'f32') {
        return { code: `u32(${expr.code})`, type: 'u32' };
      }
      if (expr.type === 'bool') {
        return { code: `select(0u, 1u, ${expr.code})`, type: 'u32' };
      }
    }

    if (isVec(target) && !isVec(expr.type)) {
      const scalar = this.coerce(expr, vecScalarType(target));
      return {
        code: `${this.wgslTypeName(target)}(${scalar.code})`,
        type: target,
      };
    }

    return expr;
  }

  private unifyNumeric(a: CType, b: CType): CType {
    if (typeEquals(a, b)) return a;
    if (isFloatVec(a)) return a;
    if (isFloatVec(b)) return b;
    if (isIntVec(a)) return b === 'f32' ? (a.replace('i', 'f') as VectorType) : a;
    if (isIntVec(b)) return a === 'f32' ? (b.replace('i', 'f') as VectorType) : b;
    if (a === 'f32' || b === 'f32') return 'f32';
    if (a === 'u32' || b === 'u32') return 'u32';
    return 'i32';
  }

  private containsCallOrDiv(node: TSNode): boolean {
    if (node.type === 'call_expression') return true;
    if (node.type === 'binary_expression') {
      const op = node.childForFieldName('operator')?.text;
      if (op === '/' || op === '%') return true;
    }
    for (let i = 0; i < node.namedChildCount; i++) {
      const c = node.namedChild(i);
      if (c && this.containsCallOrDiv(c)) return true;
    }
    return false;
  }

  private emitExpr(node: TSNode, stmts: string[], indent = ''): TypedExpr {
    switch (node.type) {
      case 'parenthesized_expression': {
        const inner = node.namedChild(0);
        if (!inner) return { code: '0i', type: 'i32' };
        const res = this.emitExpr(inner, stmts, indent);
        return { code: `(${res.code})`, type: res.type };
      }

      case 'number_literal': {
        const text = node.text.trim();
        const isHex = text.startsWith('0x') || text.startsWith('0X');
        const isFloat =
          !isHex &&
          (text.includes('.') ||
            /[eE]/.test(text) ||
            /[fF]$/.test(text));
        if (isFloat) {
          return { code: formatFloatLiteral(text), type: 'f32' };
        }
        if (/[uU]$/.test(text)) {
          return { code: `${text.replace(/[uUlL]+$/, '')}u`, type: 'u32' };
        }
        return { code: `${text.replace(/[lL]+$/, '')}i`, type: 'i32' };
      }

      case 'char_literal': {
        const code = decodeCharLiteral(node.text);
        return { code: `${code}i`, type: 'i32' };
      }

      case 'true':
        return { code: 'true', type: 'bool' };

      case 'false':
        return { code: 'false', type: 'bool' };

      case 'identifier': {
        const name = node.text;
        const binding = this.lookupVar(name);
        if (binding) {
          return { code: binding.wgslExpr, type: binding.type };
        }
        this.error(node, `Undeclared identifier "${name}"`);
        return { code: sanitizeIdent(name), type: 'f32' };
      }

      case 'unary_expression': {
        const op = node.childForFieldName('operator')?.text ?? '';
        const argNode = node.childForFieldName('argument');
        if (!argNode) return { code: '0i', type: 'i32' };
        const arg = this.emitExpr(argNode, stmts, indent);
        if (op === '!') {
          const b = this.toBool(arg);
          return { code: `(!${b.code})`, type: 'bool' };
        }
        if (op === '-') {
          return { code: `(-${arg.code})`, type: arg.type };
        }
        if (op === '+') {
          return arg;
        }
        if (op === '~') {
          const iv = this.coerce(arg, 'i32');
          return { code: `(~${iv.code})`, type: 'i32' };
        }
        return arg;
      }

      case 'pointer_expression': {
        const op = node.childForFieldName('operator')?.text ?? '';
        const argNode = node.childForFieldName('argument');
        if (!argNode) return { code: '0i', type: 'i32' };
        const arg = this.emitExpr(argNode, stmts, indent);
        if (op === '&') {
          return { code: `(&${arg.code})`, type: { kind: 'ptr', elem: arg.type } };
        }
        if (op === '*') {
          if (typeof arg.type === 'object' && arg.type.kind === 'ptr') {
            return { code: `(*${arg.code})`, type: arg.type.elem };
          }
          return { code: `(*${arg.code})`, type: arg.type };
        }
        return arg;
      }

      case 'cast_expression': {
        const typeNode = node.childForFieldName('type');
        const valNode = node.childForFieldName('value');
        if (!typeNode || !valNode) return { code: '0f', type: 'f32' };
        const targetType = this.resolveTypeName(typeNode.text);
        const val = this.emitExpr(valNode, stmts, indent);
        return this.coerce(val, targetType);
      }

      case 'binary_expression':
        return this.emitBinaryExpr(node, stmts, indent);

      case 'conditional_expression':
        return this.emitConditionalExpr(node, stmts, indent);

      case 'call_expression':
        return this.emitCallExpr(node, stmts, indent);

      case 'field_expression': {
        const argNode = node.childForFieldName('argument');
        const fieldNode = node.childForFieldName('field');
        if (!argNode || !fieldNode) return { code: '0f', type: 'f32' };
        const base = this.emitExpr(argNode, stmts, indent);
        const fieldName = fieldNode.text;

        // Pointer dereference `p->x`
        let baseType = base.type;
        let baseCode = base.code;
        if (typeof baseType === 'object' && baseType.kind === 'ptr') {
          baseCode = `(*${baseCode})`;
          baseType = baseType.elem;
        }

        if (isVec(baseType)) {
          const scalarT = vecScalarType(baseType);
          const swizzleLen = fieldName.length;
          let resType: CType = scalarT;
          if (swizzleLen === 2) resType = scalarT === 'f32' ? 'vec2f' : 'vec2i';
          else if (swizzleLen === 3) resType = scalarT === 'f32' ? 'vec3f' : 'vec3i';
          else if (swizzleLen === 4) resType = scalarT === 'f32' ? 'vec4f' : 'vec4i';
          return { code: `${baseCode}.${fieldName}`, type: resType };
        }

        if (typeof baseType === 'object' && baseType.kind === 'struct') {
          const sdef = this.structs.get(baseType.name);
          const field = sdef?.fields.find((f) => f.name === fieldName);
          if (field) {
            return { code: `${baseCode}.${field.wgslName}`, type: field.type };
          }
        }

        return { code: `${baseCode}.${sanitizeIdent(fieldName)}`, type: 'f32' };
      }

      case 'subscript_expression': {
        const argNode = node.childForFieldName('argument');
        const idxNode = node.childForFieldName('index');
        if (!argNode || !idxNode) return { code: '0f', type: 'f32' };
        const base = this.emitExpr(argNode, stmts, indent);
        const idx = this.coerce(this.emitExpr(idxNode, stmts, indent), 'i32');
        let elemType: CType = 'f32';
        if (typeof base.type === 'object' && base.type.kind === 'array') {
          elemType = base.type.elem;
        } else if (isVec(base.type)) {
          elemType = vecScalarType(base.type);
        }
        return { code: `${base.code}[${idx.code}]`, type: elemType };
      }

      case 'assignment_expression': {
        // Assignment used inside an expression: hoist statement and yield LHS
        const line = this.emitAssignmentStatement(node, stmts, indent);
        stmts.push(line);
        const leftNode = node.childForFieldName('left')!;
        return this.emitLvalue(leftNode, stmts, indent);
      }

      case 'update_expression': {
        const argNode = node.childForFieldName('argument');
        const op = node.childForFieldName('operator')?.text;
        if (!argNode || !op) return { code: '0i', type: 'i32' };
        const isPrefix = node.child(0)?.text === op;
        const lhs = this.emitLvalue(argNode, stmts, indent);
        const delta = lhs.type === 'f32' ? '1.0f' : lhs.type === 'u32' ? '1u' : '1i';
        const assignOp = op === '++' ? '+=' : '-=';
        if (isPrefix) {
          stmts.push(`${indent}${lhs.code} ${assignOp} ${delta};`);
          return lhs;
        }
        const tmp = this.nextTemp();
        stmts.push(`${indent}let ${tmp}: ${this.wgslTypeName(lhs.type)} = ${lhs.code};`);
        stmts.push(`${indent}${lhs.code} ${assignOp} ${delta};`);
        return { code: tmp, type: lhs.type };
      }

      case 'comma_expression': {
        const left = node.childForFieldName('left');
        const right = node.childForFieldName('right');
        if (left) {
          stmts.push(...this.emitEffectExpr(left, indent));
        }
        return right ? this.emitExpr(right, stmts, indent) : { code: '0i', type: 'i32' };
      }

      default:
        this.error(node, `Unsupported C expression kind "${node.type}"`);
        return { code: '0.0f', type: 'f32' };
    }
  }

  private emitBinaryExpr(
    node: TSNode,
    stmts: string[],
    indent: string,
  ): TypedExpr {
    const leftNode = node.childForFieldName('left');
    const rightNode = node.childForFieldName('right');
    const op = node.childForFieldName('operator')?.text ?? '+';
    if (!leftNode || !rightNode) return { code: '0.0f', type: 'f32' };

    const left = this.emitExpr(leftNode, stmts, indent);
    const right = this.emitExpr(rightNode, stmts, indent);

    if (op === '&&' || op === '||') {
      const lb = this.toBool(left);
      const rb = this.toBool(right);
      return { code: `(${lb.code} ${op} ${rb.code})`, type: 'bool' };
    }

    if (
      op === '==' ||
      op === '!=' ||
      op === '<' ||
      op === '<=' ||
      op === '>' ||
      op === '>='
    ) {
      const common = this.unifyNumeric(left.type, right.type);
      const lc = this.coerce(left, common);
      const rc = this.coerce(right, common);
      return { code: `(${lc.code} ${op} ${rc.code})`, type: 'bool' };
    }

    if (op === '<<' || op === '>>') {
      const lc = left.type === 'u32' ? left : this.coerce(left, 'i32');
      // WGSL requires shift count to be u32
      const rc = this.coerce(right, 'u32');
      return { code: `(${lc.code} ${op} ${rc.code})`, type: lc.type };
    }

    if (op === '&' || op === '|' || op === '^') {
      const common: CType =
        left.type === 'u32' || right.type === 'u32' ? 'u32' : 'i32';
      const lc = this.coerce(left, common);
      const rc = this.coerce(right, common);
      return { code: `(${lc.code} ${op} ${rc.code})`, type: common };
    }

    // Arithmetic (`+`, `-`, `*`, `/`, `%`)
    if (isVec(left.type) && !isVec(right.type)) {
      const scalarT = vecScalarType(left.type);
      const rScalar = this.coerce(right, scalarT);
      if (op === '*' || op === '/') {
        return { code: `(${left.code} ${op} ${rScalar.code})`, type: left.type };
      }
      // `+`, `-`, `%` with vector + scalar require vector splat in WGSL
      const rVec = `${this.wgslTypeName(left.type)}(${rScalar.code})`;
      return { code: `(${left.code} ${op} ${rVec})`, type: left.type };
    }

    if (!isVec(left.type) && isVec(right.type)) {
      const scalarT = vecScalarType(right.type);
      const lScalar = this.coerce(left, scalarT);
      if (op === '*') {
        return { code: `(${lScalar.code} * ${right.code})`, type: right.type };
      }
      const lVec = `${this.wgslTypeName(right.type)}(${lScalar.code})`;
      return { code: `(${lVec} ${op} ${right.code})`, type: right.type };
    }

    const common = this.unifyNumeric(left.type, right.type);
    const lc = this.coerce(left, common);
    const rc = this.coerce(right, common);
    return { code: `(${lc.code} ${op} ${rc.code})`, type: common };
  }

  private emitConditionalExpr(
    node: TSNode,
    stmts: string[],
    indent: string,
  ): TypedExpr {
    const condNode = node.childForFieldName('condition');
    const consNode = node.childForFieldName('consequence');
    const altNode = node.childForFieldName('alternative');
    if (!condNode || !consNode || !altNode) {
      return { code: '0.0f', type: 'f32' };
    }

    const cond = this.toBool(this.emitExpr(condNode, stmts, indent));

    // Hoist to a genuine short-circuiting `if/else` when either branch calls functions or divides
    if (this.containsCallOrDiv(consNode) || this.containsCallOrDiv(altNode)) {
      const tStmts: string[] = [];
      const fStmts: string[] = [];
      const tExpr = this.emitExpr(consNode, tStmts, indent + '  ');
      const fExpr = this.emitExpr(altNode, fStmts, indent + '  ');
      const resType = this.unifyNumeric(tExpr.type, fExpr.type);
      const tc = this.coerce(tExpr, resType);
      const fc = this.coerce(fExpr, resType);

      const tmp = this.nextTemp();
      stmts.push(`${indent}var ${tmp}: ${this.wgslTypeName(resType)};`);
      stmts.push(`${indent}if (${cond.code}) {`);
      stmts.push(...tStmts);
      stmts.push(`${indent}  ${tmp} = ${tc.code};`);
      stmts.push(`${indent}} else {`);
      stmts.push(...fStmts);
      stmts.push(`${indent}  ${tmp} = ${fc.code};`);
      stmts.push(`${indent}}`);
      return { code: tmp, type: resType };
    }

    const tExpr = this.emitExpr(consNode, stmts, indent);
    const fExpr = this.emitExpr(altNode, stmts, indent);
    const resType = this.unifyNumeric(tExpr.type, fExpr.type);
    const tc = this.coerce(tExpr, resType);
    const fc = this.coerce(fExpr, resType);
    // WGSL select(falseVal, trueVal, cond) has REVERSED branch order vs C ternary
    return {
      code: `select(${fc.code}, ${tc.code}, ${cond.code})`,
      type: resType,
    };
  }

  private emitCallExpr(
    node: TSNode,
    stmts: string[],
    indent: string,
  ): TypedExpr {
    const fnNode = node.childForFieldName('function');
    const argsNode = node.childForFieldName('arguments');
    if (!fnNode) return { code: '0.0f', type: 'f32' };

    const fnName = fnNode.text.trim();
    const rawArgs: TSNode[] = [];
    if (argsNode) {
      for (let i = 0; i < argsNode.namedChildCount; i++) {
        const a = argsNode.namedChild(i);
        if (a) rawArgs.push(a);
      }
    }

    // 1. User-defined functions take precedence over built-ins (e.g. `smoothstep` in PrimeraSkin!)
    const userSig = this.funcs.get(fnName);
    if (userSig) {
      const emittedArgs = rawArgs.map((argNode, idx) => {
        const typed = this.emitExpr(argNode, stmts, indent);
        const paramSpec = userSig.params[idx];
        return paramSpec ? this.coerce(typed, paramSpec.type).code : typed.code;
      });
      return {
        code: `${userSig.wgslName}(${emittedArgs.join(', ')})`,
        type: userSig.returnType,
      };
    }

    // 2. Overloaded `_mix(a, b, t)`
    if (fnName === '_mix' || fnName === 'mix') {
      if (rawArgs.length !== 3) {
        this.error(node, `${fnName} expects 3 arguments`);
        return { code: '0.0f', type: 'f32' };
      }
      const a = this.emitExpr(rawArgs[0]!, stmts, indent);
      const b = this.emitExpr(rawArgs[1]!, stmts, indent);
      const t = this.coerce(this.emitExpr(rawArgs[2]!, stmts, indent), 'f32');
      const mixType = this.unifyNumeric(a.type, b.type);
      const ac = this.coerce(a, mixType);
      const bc = this.coerce(b, mixType);
      let helper = 'dctl_mix_f';
      if (mixType === 'vec2f') helper = 'dctl_mix_v2';
      else if (mixType === 'vec3f') helper = 'dctl_mix_v3';
      else if (mixType === 'vec4f') helper = 'dctl_mix_v4';
      return {
        code: `${helper}(${ac.code}, ${bc.code}, ${t.code})`,
        type: mixType,
      };
    }

    // 3. Standard DCTL built-ins
    const builtin = BUILTIN_FUNCS[fnName];
    if (builtin) {
      const emittedArgs = rawArgs.map((argNode, idx) => {
        const typed = this.emitExpr(argNode, stmts, indent);
        const expected = builtin.argTypes[idx];
        return expected ? this.coerce(typed, expected).code : typed.code;
      });
      return {
        code: `${builtin.wgslFn}(${emittedArgs.join(', ')})`,
        type: builtin.retType,
      };
    }

    this.error(node, `Unknown function "${fnName}"`);
    const fallbackArgs = rawArgs.map((a) => this.emitExpr(a, stmts, indent).code);
    return { code: `dctl_u_${fnName}(${fallbackArgs.join(', ')})`, type: 'f32' };
  }
}
