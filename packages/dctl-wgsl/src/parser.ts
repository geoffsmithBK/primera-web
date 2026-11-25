import { Language, Parser, type Tree } from 'web-tree-sitter';

export interface DctlParserInitOptions {
  /** URL or path to `web-tree-sitter/tree-sitter.wasm` (required in browser bundles) */
  runtimeWasmUrl?: string;
  /** URL, path, or raw bytes of `tree-sitter-c/tree-sitter-c.wasm` */
  cWasmUrl?: string | Uint8Array;
}

let initPromise: Promise<Language> | null = null;
let cachedLanguage: Language | null = null;

async function resolveNodeWasmPaths(): Promise<{
  runtimeWasmPath: string;
  cWasmPath: string;
}> {
  // Dynamic import keeps browser bundlers (Vite) completely free of Node builtins
  const modName = 'node:module';
  const { createRequire } = (await import(
    /* @vite-ignore */ modName
  )) as typeof import('node:module');

  const req = createRequire(import.meta.url);
  const runtimeWasmPath = req.resolve('web-tree-sitter/tree-sitter.wasm');
  const cWasmPath = req.resolve('tree-sitter-c/tree-sitter-c.wasm');
  return { runtimeWasmPath, cWasmPath };
}

/**
 * Initialize `web-tree-sitter` and load the `tree-sitter-c` WASM grammar.
 * Safe to call multiple times; subsequent calls reuse the loaded grammar.
 */
export async function initDctlParser(
  options: DctlParserInitOptions = {},
): Promise<void> {
  if (cachedLanguage) return;
  if (!initPromise) {
    initPromise = (async () => {
      let runtimeLocate: string | undefined = options.runtimeWasmUrl;
      let cSource: string | Uint8Array | undefined = options.cWasmUrl;

      if (!runtimeLocate || !cSource) {
        if (typeof process !== 'undefined' && process.versions?.node) {
          const resolved = await resolveNodeWasmPaths();
          runtimeLocate ??= resolved.runtimeWasmPath;
          cSource ??= resolved.cWasmPath;
        } else {
          throw new Error(
            'In a browser environment, call initDctlParser({ runtimeWasmUrl, cWasmUrl }) before compiling DCTLs.',
          );
        }
      }

      const wasmUrl = runtimeLocate;
      await Parser.init({
        locateFile() {
          return wasmUrl;
        },
      });

      const lang = await Language.load(cSource);
      cachedLanguage = lang;
      return lang;
    })().catch((err) => {
      initPromise = null;
      throw err;
    });
  }
  await initPromise;
}

export function isDctlParserReady(): boolean {
  return cachedLanguage !== null;
}

export function parseCSource(code: string): Tree {
  if (!cachedLanguage) {
    throw new Error(
      'DCTL parser not initialized. Await initDctlParser() before calling compileDctl().',
    );
  }
  const parser = new Parser();
  parser.setLanguage(cachedLanguage);
  const tree = parser.parse(code);
  parser.delete();
  if (!tree) {
    throw new Error('tree-sitter-c failed to produce a syntax tree.');
  }
  return tree;
}
