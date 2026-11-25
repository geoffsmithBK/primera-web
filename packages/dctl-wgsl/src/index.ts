import { DctlWgslCodegen } from './codegen.ts';
import { initDctlParser, isDctlParserReady, parseCSource } from './parser.ts';
import { preprocessDctl } from './preprocess.ts';
import type { DctlCompileOptions, DctlCompileResult } from './types.ts';
import { buildUniformLayout } from './uiSchema.ts';

export * from './types.ts';
export { initDctlParser, isDctlParserReady, type DctlParserInitOptions } from './parser.ts';
export { preprocessDctl } from './preprocess.ts';
export { buildUniformLayout } from './uiSchema.ts';

/**
 * Compile a DaVinci Resolve `.dctl` source string into a complete WebGPU WGSL
 * compute shader, typed UI schema, and uniform buffer layout/packer.
 *
 * Requires `await initDctlParser(...)` to have been called once beforehand.
 */
export function compileDctl(
  source: string,
  options: DctlCompileOptions = {},
): DctlCompileResult {
  const pre = preprocessDctl(source, options);
  const { layout, packUniforms } = buildUniformLayout(pre.schema);
  const diagnostics = [...pre.diagnostics];

  const tree = parseCSource(pre.code);
  try {
    const codegen = new DctlWgslCodegen(
      pre.schema,
      layout,
      options.workgroupSize ?? [16, 16],
    );
    const out = codegen.compile(tree.rootNode);
    diagnostics.push(...out.diagnostics);

    const hasErrors = diagnostics.some((d) => d.severity === 'error');
    return {
      ok: !hasErrors,
      wgsl: out.wgsl,
      schema: pre.schema,
      uniformLayout: layout,
      entryKind: out.entryKind,
      diagnostics,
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
