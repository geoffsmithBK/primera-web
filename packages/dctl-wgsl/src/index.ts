import { DctlWgslCodegen } from './codegen.ts';
import { initDctlParser, isDctlParserReady, parseCSource } from './parser.ts';
import { preprocessDctl } from './preprocess.ts';
import type {
  DctlCompileOptions,
  DctlCompileResult,
  DctlDiagnostic,
  DctlUiSchema,
} from './types.ts';
import { buildUniformLayout } from './uiSchema.ts';

export * from './types.ts';
export { initDctlParser, isDctlParserReady, type DctlParserInitOptions } from './parser.ts';
export { preprocessDctl } from './preprocess.ts';
export { buildUniformLayout } from './uiSchema.ts';

function runDctlPortabilityLint(
  source: string,
  preprocessedCode: string,
  schema: DctlUiSchema,
): DctlDiagnostic[] {
  const hints: DctlDiagnostic[] = [];
  const sourceLines = source.split(/\r?\n/);

  const findLineFor = (needle: string): number => {
    for (let i = 0; i < sourceLines.length; i++) {
      if (sourceLines[i]!.includes(needle)) return i + 1;
    }
    return 1;
  };

  // 1. Check slider default bounds and unused UI parameters
  for (const param of schema.params) {
    if (
      (param.type === 'SLIDER_FLOAT' || param.type === 'SLIDER_INT') &&
      (param.default < param.min || param.default > param.max)
    ) {
      hints.push({
        severity: 'warning',
        stage: 'lint',
        line: findLineFor(param.name),
        column: 1,
        message: `UI param "${param.name}" default (${param.default}) is outside [${param.min}, ${param.max}]`,
      });
    }
    const identRe = new RegExp(`\\b${param.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`);
    if (!identRe.test(preprocessedCode)) {
      hints.push({
        severity: 'info',
        stage: 'lint',
        line: findLineFor(param.name),
        column: 1,
        message: `UI param "${param.name}" is declared in DEFINE_UI_PARAMS but never referenced in active code`,
      });
    }
  }

  return hints;
}

/**
 * Compile a DaVinci Resolve `.dctl` source string into a complete WebGPU WGSL
 * compute shader, typed UI schema, uniform buffer layout/packer, and developer telemetry.
 *
 * Requires `await initDctlParser(...)` to have been called once beforehand.
 */
export function compileDctl(
  source: string,
  options: DctlCompileOptions = {},
): DctlCompileResult {
  const tStart = performance.now();

  const tPre0 = performance.now();
  const pre = preprocessDctl(source, options);
  const preprocessMs = performance.now() - tPre0;

  const { layout, packUniforms } = buildUniformLayout(pre.schema);
  const diagnostics: DctlDiagnostic[] = [...pre.diagnostics];

  const tParse0 = performance.now();
  const tree = parseCSource(pre.code);
  const parseMs = performance.now() - tParse0;

  try {
    const tCodegen0 = performance.now();
    const codegen = new DctlWgslCodegen(
      pre.schema,
      layout,
      options.workgroupSize ?? [16, 16],
    );
    const out = codegen.compile(tree.rootNode);
    const codegenMs = performance.now() - tCodegen0;

    diagnostics.push(...out.diagnostics);

    // Add non-blocking developer lint hints when there are no hard errors
    const hasErrors = diagnostics.some((d) => d.severity === 'error');
    if (!hasErrors) {
      diagnostics.push(...runDctlPortabilityLint(source, pre.code, pre.schema));
    }

    const totalMs = performance.now() - tStart;
    return {
      ok: !hasErrors,
      wgsl: out.wgsl,
      preprocessedCode: pre.code,
      schema: pre.schema,
      uniformLayout: layout,
      entryKind: out.entryKind,
      diagnostics,
      timings: {
        preprocessMs,
        parseMs,
        codegenMs,
        totalMs,
      },
      stats: {
        sourceLines: source.split(/\r?\n/).length,
        preprocessedLines: pre.code.split(/\r?\n/).length,
        wgslLines: out.wgsl.split(/\r?\n/).length,
        paramCount: pre.schema.params.length,
        uniformByteSize: layout.byteSize,
        macroCount: pre.macroCount,
        functions: out.functions,
        structs: out.structs,
      },
      packUniforms,
    };
  } finally {
    tree.delete();
  }
}

/**
 * Convenience async helper that initializes the parser if needed and compiles a DCTL.
 */
export async function compileDctlAsync(
  source: string,
  options: DctlCompileOptions = {},
): Promise<DctlCompileResult> {
  if (!isDctlParserReady()) {
    await initDctlParser();
  }
  return compileDctl(source, options);
}
