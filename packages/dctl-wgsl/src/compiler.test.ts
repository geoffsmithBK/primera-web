import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';
import { compileDctl, initDctlParser } from './index.ts';

const __dirname = dirname(fileURLToPath(import.meta.url));
const FIXTURES_DIR = join(__dirname, '..', 'fixtures');

function loadFixture(relPath: string): string {
  return readFileSync(join(FIXTURES_DIR, relPath), 'utf8');
}

describe('@primera/dctl-wgsl compiler', () => {
  beforeAll(async () => {
    await initDctlParser();
  });

  describe('Day-1 zero-edit acceptance corpus (Primera Suite + OpenDRT)', () => {
    it('compiles Primera.dctl cleanly with complete UI schema', () => {
      const src = loadFixture('primera/Primera.dctl');
      const res = compileDctl(src);

      expect(res.diagnostics.filter((d) => d.severity === 'error')).toEqual([]);
      expect(res.ok).toBe(true);
      expect(res.entryKind).toBe('scalar');
      expect(res.schema.params).toHaveLength(14);
      expect(res.schema.enumConstants['TF_ACESCCT']).toBe(4);
      expect(res.wgsl).toContain('@compute @workgroup_size(16, 16)');
      expect(res.wgsl).toContain('fn dctl_u_transform');
      expect(res.wgsl).toContain('fn dctl_u_render_chart');
      expect(res.wgsl).toContain('default: {}'); // synthesized for chart switch
    });

    it('compiles PrimeraHue.dctl cleanly preserving UTF-8 emoji labels', () => {
      const src = loadFixture('primera/PrimeraHue.dctl');
      const res = compileDctl(src);

      expect(res.diagnostics.filter((d) => d.severity === 'error')).toEqual([]);
      expect(res.ok).toBe(true);
      expect(res.entryKind).toBe('scalar');
      expect(res.schema.params).toHaveLength(17);

      const softSq = res.schema.params.find((p) => p.name === 'p_soft_squeeze');
      expect(softSq?.label).toBe('Soft 🗜️');
      expect(softSq?.type).toBe('CHECK_BOX');
      expect(res.wgsl).toContain('fn dctl_u_smoothstep');
      expect(res.wgsl).toContain('fn dctl_u_tetra_interp');
    });

    it('compiles PrimeraSplit.dctl cleanly with mutable params and boolean int checks', () => {
      const src = loadFixture('primera/PrimeraSplit.dctl');
      const res = compileDctl(src);

      expect(res.diagnostics.filter((d) => d.severity === 'error')).toEqual([]);
      expect(res.ok).toBe(true);
      expect(res.entryKind).toBe('scalar');
      expect(res.schema.params).toHaveLength(21);
      expect(res.wgsl).toContain('dctl_mix_v3');
      expect(res.wgsl).toContain('var rgb: vec3<f32> = _arg_rgb;');
    });

    it('compiles PrimeraSkin.dctl cleanly with __TEXTURE__, 37-tap pooling, and local arrays', () => {
      const src = loadFixture('primera/PrimeraSkin.dctl');
      const res = compileDctl(src);

      expect(res.diagnostics.filter((d) => d.severity === 'error')).toEqual([]);
      expect(res.ok).toBe(true);
      expect(res.entryKind).toBe('texture');
      expect(res.schema.params).toHaveLength(11);
      // Local const arrays must be emitted as `var` for runtime indexing in WGSL
      expect(res.wgsl).toContain('var ring_counts: array<i32, 3> = array<i32, 3>(8i, 12i, 16i);');
      expect(res.wgsl).toContain('dctl_tex2d(');
      // Bitwise shift RHS must be u32
      expect(res.wgsl).toContain('>> u32(');
      // Mutated param `zone` in `zone_color` must be shadowed
      expect(res.wgsl).toContain('var zone: f32 = _arg_zone;');
    });

    it('compiles OpenDRT.dctl (1,211 lines) verbatim with tooltips, structs, and presets', () => {
      const src = loadFixture('opendrt/OpenDRT.dctl');
      const res = compileDctl(src);

      expect(res.diagnostics.filter((d) => d.severity === 'error')).toEqual([]);
      expect(res.ok).toBe(true);
      expect(res.entryKind).toBe('scalar');
      // 2 input + 5 tonescale + 5 preset controls = 12 active UI params
      expect(res.schema.params).toHaveLength(12);
      expect(res.schema.enumConstants['i_ap1']).toBe(2);
      expect(res.schema.enumConstants['ioetf_linear']).toBe(0);
      expect(res.schema.enumConstants['ioetf_acescct']).toBe(3);
      expect(res.schema.enumConstants['srgb']).toBe(1);
      expect(res.schema.enumConstants['displayp3']).toBe(2);

      // Tooltips resolved from #if __RESOLVE_VER_MAJOR__ block by UI label
      const peakLum = res.schema.params.find((p) => p.name === 'tn_Lp');
      expect(peakLum?.tooltip).toContain('Peak display luminance in nits');
      const lookPreset = res.schema.params.find((p) => p.name === 'look_preset');
      expect(lookPreset?.tooltip).toContain('STANDARD:');

      // Struct float3x3 and escaped `clamp` local var
      expect(res.wgsl).toContain('struct dctl_s_float3x3 {');
      expect(res.wgsl).toContain('var v_clamp: i32;');
      // Vector + scalar broadcast
      expect(res.wgsl).toContain('rgb += vec3<f32>(tn_off);');

      // Uniform packing test
      const buf = res.packUniforms(
        { in_gamut: 2, in_oetf: 0, display_encoding_preset: 1, tn_Lp: 100.0 },
        1920,
        1080,
      );
      expect(buf.byteLength % 16).toBe(0);
      const view = new DataView(buf);
      expect(view.getInt32(0, true)).toBe(1920);
      expect(view.getInt32(4, true)).toBe(1080);
      // in_gamut is field index 2 -> byte offset 8
      expect(view.getInt32(8, true)).toBe(2);
      // in_oetf is field index 3 -> byte offset 12
      expect(view.getInt32(12, true)).toBe(0);
    });
  });

  describe('General C99 / DCTL features & diagnostics', () => {
    it('supports pointers (out parameters), virtual #include headers, and function-like macros', () => {
      const res = compileDctl(
        `
        #include "math_util.h"
        DEFINE_UI_PARAMS(gain, Gain, DCTLUI_SLIDER_FLOAT, 1.0, 0.0, 4.0, 0.01)

        __DEVICE__ void scale_channel(float val, float g, float* out) {
          *out = SCALE(val, g);
        }

        __DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B) {
          float r, g, b;
          scale_channel(p_R, gain, &r);
          scale_channel(p_G, gain, &g);
          scale_channel(p_B, gain, &b);
          return make_float3(r, g, b);
        }
        `,
        {
          headers: {
            'math_util.h': '#define SCALE(x, k) ((x) * (k))',
          },
        },
      );

      expect(res.diagnostics.filter((d) => d.severity === 'error')).toEqual([]);
      expect(res.ok).toBe(true);
      expect(res.wgsl).toContain('out: ptr<function, f32>');
      expect(res.wgsl).toContain('(*out) =');
      expect(res.wgsl).toContain('(&r)');
    });

    it('emits line-numbered diagnostics for syntax and missing-include errors', () => {
      const res = compileDctl(`
        #include "does_not_exist.h"
        __DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B) {
          return make_float3(unknown_var, p_G, p_B);
        }
      `);
      expect(res.ok).toBe(false);
      expect(res.diagnostics.some((d) => d.message.includes('does_not_exist.h') && d.line === 2 && d.stage === 'preprocess')).toBe(true);
      expect(res.diagnostics.some((d) => d.message.includes('unknown_var') && d.line === 4 && d.stage === 'codegen')).toBe(true);
    });

    it('emits developer telemetry (preprocessed C, timings, stats) and non-blocking portability lint hints', () => {
      const res = compileDctl(`
        #define GAIN_BIAS 0.0f
        DEFINE_UI_PARAMS(used_gain, Gain, DCTLUI_SLIDER_FLOAT, 1.0, 0.0, 2.0, 0.01)
        DEFINE_UI_PARAMS(unused_knob, Unused, DCTLUI_SLIDER_FLOAT, 5.0, 0.0, 1.0, 0.01)
        __DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B) {
          return make_float3(p_R * used_gain + GAIN_BIAS, p_G * used_gain, p_B * used_gain);
        }
      `);
      expect(res.ok).toBe(true);
      expect(res.preprocessedCode).toContain('0.0f');
      expect(res.timings.totalMs).toBeGreaterThanOrEqual(0);
      expect(res.stats.functions).toContain('transform');
      expect(res.stats.uniformByteSize).toBe(16);
      expect(res.diagnostics.some((d) => d.stage === 'lint' && d.severity === 'warning' && d.message.includes('outside'))).toBe(true);
      expect(res.diagnostics.some((d) => d.stage === 'lint' && d.severity === 'info' && d.message.includes('never referenced'))).toBe(true);
    });
  });
});
