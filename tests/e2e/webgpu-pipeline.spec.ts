import { expect, test } from '@playwright/test';

interface EngineHandle {
  renderFrame: () => Promise<{
    width: number;
    height: number;
    dispatchedPasses: number;
    canvasColorSpace: string;
    exportProfile: string;
    diagnosticsByNode: Record<string, Array<{ severity: string; message: string }>>;
    displayTexture: unknown;
    sceneLinearTexture: unknown;
  } | null>;
  getExecutor: () => {
    readbackTexture: (tex: unknown) => Promise<Float32Array>;
    pool: { getStats: () => { totalAllocated: number; liveCheckedOut: number; recycleHits: number } };
  } | null;
  getLastExecution: () => {
    width: number;
    height: number;
    dispatchedPasses: number;
    canvasColorSpace: string;
    exportProfile: string;
    diagnosticsByNode: Record<string, Array<{ severity: string; message: string }>>;
    displayTexture: unknown;
    sceneLinearTexture: unknown;
  } | null;
  loadDecodedImage: (img: {
    width: number;
    height: number;
    data: Float32Array;
    format: 'png' | 'tiff';
    bitDepth: 8 | 16 | 32;
    channels: number;
    isFloat: boolean;
    fileName?: string;
  }, idt?: string) => void;
  loadImageBytes: (bytes: Uint8Array, fileName: string) => Promise<{
    width: number;
    height: number;
    format: string;
    bitDepth: number;
    exrColorSpaceHint?: string;
  }>;
  exportStill: (
    opts: {
      format: 'png16' | 'tiff16' | 'tiff32f' | 'exr16f' | 'exr32f';
      colorSpace: 'display' | 'acescg' | 'aces2065_1';
      exrCompression?: 'zip' | 'zips' | 'none';
    },
    triggerDownload?: boolean,
  ) => Promise<{ bytes: Uint8Array; fileName: string; mimeType: string }>;
  exportCubeLut: (
    opts: {
      size: 17 | 33 | 65;
      inputSpace: 'acescg' | 'acescct' | 'aces2065_1' | 'dwg_linear' | 'dwg_intermediate';
      includeDisplayTransform: boolean;
      title?: string;
    },
    triggerDownload?: boolean,
  ) => Promise<{
    cubeText: string;
    size: number;
    fileName: string;
    byteLength: number;
    hasSpatialWarning: boolean;
  }>;
  loadCubeLutText: (fileName: string, cubeText: string) => void;
  refreshPixelHealth: () => Promise<{
    grading: { nanCount: number; infCount: number; negCount: number; totalPixels: number } | null;
    scene: { nanCount: number; infCount: number; negCount: number; totalPixels: number } | null;
  } | null>;
}

test.describe('Primera Web — Real WebGPU End-to-End Pipeline', () => {
  test('compiles and executes all 5 DCTLs (Primera Suite + OpenDRT) with GPU pixel verification and exports', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/');

    // Wait for WebGPU engine + initial frame to finish
    await page.waitForFunction(
      () => {
        const eng = (window as unknown as { __PRIMERA_ENGINE__?: EngineHandle }).__PRIMERA_ENGINE__;
        return Boolean(eng && eng.getLastExecution());
      },
      null,
      { timeout: 25_000 },
    );

    // Confirm zero compiler or WGSL errors on initial boot (Primera + OpenDRT)
    // AND verify step wedge is strictly monotonic across all 13 stops (regression check for Metal atan2(0,0) NaN!)
    const initialCheck = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      const exec = eng.getLastExecution()!;
      const disp = await eng.getExecutor()!.readbackTexture(exec.displayTexture);
      const wedgeSamples: number[] = [];
      const sampleY = 40;
      for (let step = 0; step < 13; step++) {
        const sampleX = Math.floor(((step + 0.5) / 13) * exec.width);
        const idx = (sampleY * exec.width + sampleX) * 4;
        wedgeSamples.push(disp[idx]!);
      }
      return {
        diags: exec.diagnosticsByNode ?? {},
        wedgeSamples,
      };
    });
    for (const [nodeId, diags] of Object.entries(initialCheck.diags)) {
      const errs = diags.filter((d) => d.severity === 'error');
      expect(errs, `Errors on node ${nodeId}`).toEqual([]);
    }
    // Every stop in the 13-stop wedge must be finite and monotonically non-decreasing (no NaN dropouts!)
    for (let i = 0; i < initialCheck.wedgeSamples.length; i++) {
      expect(Number.isFinite(initialCheck.wedgeSamples[i])).toBe(true);
      if (i > 0) {
        expect(initialCheck.wedgeSamples[i]).toBeGreaterThanOrEqual(
          initialCheck.wedgeSamples[i - 1]! - 1e-4,
        );
      }
    }
    // Bar 6 (0 stops = exact 0.18 mid-grey) must be ~0.3867, NOT black/NaN!
    expect(initialCheck.wedgeSamples[6]).toBeCloseTo(0.3867, 2);

    // Capture screenshot of initial Studio UI (Calibration ACEScg still + Primera + OpenDRT + Parade Scope)
    await page.screenshot({ path: 'test-results/studio-initial.png' });

    // Verify full-width 33%-height bottom dock (Scopes extending to right edge, Inspector scrolling above dock)
    for (const size of [
      { width: 1280, height: 720 },
      { width: 1440, height: 900 },
    ]) {
      await page.setViewportSize(size);
      await page.waitForTimeout(150);
      const layout = await page.evaluate(() => {
        const dock = document.querySelector('.studio-dock')?.getBoundingClientRect();
        const vp = document.querySelector('.viewport-canvas-wrap')?.getBoundingClientRect();
        const scopes = document.querySelector('.scopes-pane')?.getBoundingClientRect();
        const scopesCanvas = document.querySelector('.scopes-canvas-wrap')?.getBoundingClientRect();
        const insp = document.querySelector('.inspector-pane')?.getBoundingClientRect();
        const inspBody = document.querySelector('.inspector-body');
        return {
          innerW: window.innerWidth,
          innerH: window.innerHeight,
          dockBottom: dock?.bottom ?? 0,
          dockTop: dock?.top ?? 0,
          dockHeight: dock?.height ?? 0,
          vpHeight: vp?.height ?? 0,
          scopesRight: scopes?.right ?? 0,
          scopesHeight: scopesCanvas?.height ?? 0,
          inspBottom: insp?.bottom ?? 0,
          inspScrollable: inspBody ? inspBody.scrollHeight > inspBody.clientHeight : false,
        };
      });
      expect(layout.dockBottom).toBeLessThanOrEqual(layout.innerH + 1);
      // Dock defaults to 33% of browser window height
      expect(layout.dockHeight).toBeGreaterThanOrEqual(Math.round(size.height * 0.33) - 4);
      expect(layout.dockHeight).toBeLessThanOrEqual(Math.round(size.height * 0.33) + 4);
      // Scopes panel extends all the way to the right edge of the browser window
      expect(layout.scopesRight).toBeGreaterThanOrEqual(layout.innerW - 2);
      // Inspector sits above the dock and scrolls vertically for overflow sliders
      expect(layout.inspBottom).toBeLessThanOrEqual(layout.dockTop + 1);
      expect(layout.inspScrollable).toBe(true);
      expect(layout.scopesHeight).toBeGreaterThanOrEqual(150);
      expect(layout.vpHeight).toBeGreaterThanOrEqual(200);
    }

    // Verify draggable bottom dock splitter & right inspector rail splitter
    const dockSep = page.getByRole('separator', { name: 'Resize bottom dock' });
    const dockBox = (await dockSep.boundingBox())!;
    const beforeDockH = await page.evaluate(
      () => document.querySelector('.studio-dock')!.getBoundingClientRect().height,
    );
    await page.mouse.move(dockBox.x + dockBox.width / 2, dockBox.y + dockBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(dockBox.x + dockBox.width / 2, dockBox.y - 100, { steps: 6 });
    await page.mouse.up();
    const afterDockH = await page.evaluate(
      () => document.querySelector('.studio-dock')!.getBoundingClientRect().height,
    );
    expect(afterDockH).toBeGreaterThan(beforeDockH + 70);

    const inspSep = page.getByRole('separator', { name: 'Resize inspector panel' });
    const inspBox = (await inspSep.boundingBox())!;
    const beforeInspW = await page.evaluate(
      () => document.querySelector('.inspector-pane')!.getBoundingClientRect().width,
    );
    await page.mouse.move(inspBox.x + inspBox.width / 2, inspBox.y + inspBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(inspBox.x - 90, inspBox.y + inspBox.height / 2, { steps: 6 });
    await page.mouse.up();
    const afterInspW = await page.evaluate(
      () => document.querySelector('.inspector-pane')!.getBoundingClientRect().width,
    );
    expect(afterInspW).toBeGreaterThan(beforeInspW + 60);

    await page.screenshot({ path: 'test-results/studio-resized-panes.png' });

    // Double-click splitters to reset back to defaults cleanly
    await dockSep.dblclick();
    await inspSep.dblclick();

    // Cycle through all 4 Primera Suite tools + all 4 GPU scope modes
    for (const [presetBtn, scopeBtn] of [
      ['Hue', 'Vectorscope'],
      ['Split', 'Waveform'],
      ['Skin', 'CIE 1931'],
      ['Primera', 'Parade'],
    ] as const) {
      await page.getByRole('button', { name: presetBtn, exact: true }).click();
      await page.getByRole('button', { name: scopeBtn, exact: true }).click();

      const execInfo = await page.evaluate(async () => {
        const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
        const res = await eng.renderFrame();
        return {
          diags: res?.diagnosticsByNode ?? {},
          width: res?.width ?? 0,
          height: res?.height ?? 0,
        };
      });

      expect(execInfo.width).toBe(1280);
      expect(execInfo.height).toBe(720);
      for (const [nodeId, diags] of Object.entries(execInfo.diags)) {
        const errs = diags.filter((d) => d.severity === 'error');
        expect(errs, `Errors after switching to ${presetBtn} on node ${nodeId}`).toEqual([]);
      }
    }

    // Verify CIE 1931 scope controls: toggle all 6 comparison spaces + Scene/Viewer tap and capture screenshot
    await page.getByRole('button', { name: 'CIE 1931', exact: true }).click();
    await page.getByLabel('DWG', { exact: true }).check();
    await page.getByLabel('ACES AP0', { exact: true }).check();
    await page.getByRole('button', { name: 'Scene', exact: true }).click();
    await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      await eng.renderFrame();
    });
    await page.screenshot({ path: 'test-results/studio-cie1931.png' });
    await page.getByRole('button', { name: 'Viewer', exact: true }).click();
    await page.getByRole('button', { name: 'Parade', exact: true }).click();

    // Switch to PrimeraSkin with 37-tap Soften + Show Mask + Legend to verify __TEXTURE__ / _tex2D in real WebGPU
    await page.getByRole('button', { name: 'Skin', exact: true }).click();
    await page.getByLabel('Soften', { exact: true }).fill('0.6');
    await page.getByLabel('Show Mask').check();
    await page.getByLabel('Legend').check();
    await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      await eng.renderFrame();
    });
    await page.screenshot({ path: 'test-results/studio-primeraskin-mask.png' });

    // Switch back to Primera and run exact numerical GPU pixel verification on a controlled 64x64 ACEScg 32f patch image
    await page.getByRole('button', { name: 'Primera', exact: true }).click();

    const pixelChecks = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      const w = 64;
      const h = 64;
      const data = new Float32Array(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        // Left half: exact 0.18 ACEScg mid-grey; Right half: 4.0 HDR linear highlight
        const x = i % w;
        const v = x < 32 ? 0.18 : 4.0;
        data[i * 4 + 0] = v;
        data[i * 4 + 1] = v;
        data[i * 4 + 2] = v;
        data[i * 4 + 3] = 1.0;
      }
      eng.loadDecodedImage(
        {
          width: w,
          height: h,
          data,
          format: 'tiff',
          bitDepth: 32,
          channels: 4,
          isFloat: true,
          fileName: 'patch_64.tif',
        },
        'acescg',
      );

      const exec0 = await eng.renderFrame();
      const executor = eng.getExecutor()!;
      const scene0 = await executor.readbackTexture(exec0!.sceneLinearTexture);
      const disp0 = await executor.readbackTexture(exec0!.displayTexture);

      // Verify full-res 16-bit PNG display export, 32-bit float ACEScg TIFF, and 16-bit half-float ACES2065-1 EXR
      const pngExport = await eng.exportStill(
        { format: 'png16', colorSpace: 'display' },
        false,
      );
      const tiff32Export = await eng.exportStill(
        { format: 'tiff32f', colorSpace: 'acescg' },
        false,
      );
      const exr16Export = await eng.exportStill(
        { format: 'exr16f', colorSpace: 'aces2065_1', exrCompression: 'zip' },
        false,
      );

      // Verify PNG magic + cICP chunk presence
      const pngMagicOk =
        pngExport.bytes[0] === 0x89 &&
        pngExport.bytes[1] === 0x50 &&
        pngExport.bytes[2] === 0x4e &&
        pngExport.bytes[3] === 0x47;
      const pngTextHeader = new TextDecoder('latin1').decode(
        pngExport.bytes.slice(0, 128),
      );
      const hasCicp = pngTextHeader.includes('cICP');

      // Verify TIFF magic (`II*\0`)
      const tiffMagicOk =
        tiff32Export.bytes[0] === 0x49 &&
        tiff32Export.bytes[1] === 0x49 &&
        tiff32Export.bytes[2] === 0x2a &&
        tiff32Export.bytes[3] === 0x00;

      // Verify OpenEXR magic (`76 2F 31 01`) and round-trip re-ingest with AP0 auto-detection
      const exrMagicOk =
        exr16Export.bytes[0] === 0x76 &&
        exr16Export.bytes[1] === 0x2f &&
        exr16Export.bytes[2] === 0x31 &&
        exr16Export.bytes[3] === 0x01;
      const redecodedExr = await eng.loadImageBytes(exr16Export.bytes, exr16Export.fileName);
      const exrRoundTripExec = await eng.renderFrame();
      const exrScene = await executor.readbackTexture(exrRoundTripExec!.sceneLinearTexture);

      // Restore ACEScg patch for downstream tests
      eng.loadDecodedImage(
        {
          width: w,
          height: h,
          data,
          format: 'tiff',
          bitDepth: 32,
          channels: 4,
          isFloat: true,
          fileName: 'patch_64.tif',
        },
        'acescg',
      );
      await eng.renderFrame();

      const poolStats = executor.pool.getStats();

      return {
        midSceneRgb: [scene0[0]!, scene0[1]!, scene0[2]!],
        hdrSceneRgb: [scene0[40 * 4]!, scene0[40 * 4 + 1]!, scene0[40 * 4 + 2]!],
        midDispRgb: [disp0[0]!, disp0[1]!, disp0[2]!],
        hdrDispRgb: [disp0[40 * 4]!, disp0[40 * 4 + 1]!, disp0[40 * 4 + 2]!],
        pngMagicOk,
        hasCicp,
        tiffMagicOk,
        exrMagicOk,
        exrFormat: redecodedExr.format,
        exrHint: redecodedExr.exrColorSpaceHint,
        exrMidRgb: [exrScene[0]!, exrScene[1]!, exrScene[2]!],
        exrHdrRgb: [exrScene[40 * 4]!, exrScene[40 * 4 + 1]!, exrScene[40 * 4 + 2]!],
        pngSize: pngExport.bytes.byteLength,
        tiffSize: tiff32Export.bytes.byteLength,
        poolStats,
      };
    });

    // 1. Neutral Primera round-trip preserves 0.18 ACEScg mid-grey & 4.0 HDR highlights
    expect(pixelChecks.midSceneRgb[0]).toBeCloseTo(0.18, 3);
    expect(pixelChecks.midSceneRgb[1]).toBeCloseTo(0.18, 3);
    expect(pixelChecks.midSceneRgb[2]).toBeCloseTo(0.18, 3);
    expect(pixelChecks.hdrSceneRgb[0]).toBeCloseTo(4.0, 2);

    // 2. OpenDRT Standard + sRGB Display (Bright Surround tn_su=2) maps 0.18 ACEScg mid-grey -> ~0.123 linear -> ~0.3867 piece-wise sRGB
    expect(pixelChecks.midDispRgb[0]).toBeCloseTo(0.3867, 2);
    expect(pixelChecks.midDispRgb[0]).toBeCloseTo(pixelChecks.midDispRgb[1]!, 3);
    expect(pixelChecks.midDispRgb[0]).toBeCloseTo(pixelChecks.midDispRgb[2]!, 3);

    // 3. OpenDRT compresses 4.0 linear highlight smoothly below 1.0 without clipping to >1 or NaN
    expect(pixelChecks.hdrDispRgb[0]).toBeGreaterThan(0.75);
    expect(pixelChecks.hdrDispRgb[0]).toBeLessThanOrEqual(1.0);

    // 4. Exports are valid 16-bit PNG (with cICP color tag), 32-bit float TIFF, and 16-bit half-float ACES2065-1 EXR
    expect(pixelChecks.pngMagicOk).toBe(true);
    expect(pixelChecks.hasCicp).toBe(true);
    expect(pixelChecks.tiffMagicOk).toBe(true);
    expect(pixelChecks.exrMagicOk).toBe(true);
    expect(pixelChecks.exrFormat).toBe('exr');
    expect(pixelChecks.exrHint).toBe('aces2065_1');
    expect(pixelChecks.exrMidRgb[0]).toBeCloseTo(0.18, 2);
    expect(pixelChecks.exrHdrRgb[0]).toBeCloseTo(4.0, 1);
    expect(pixelChecks.pngSize).toBeGreaterThan(100);
    expect(pixelChecks.tiffSize).toBeGreaterThan(64 * 64 * 12);

    // 5. Texture pool actively recycles textures
    expect(pixelChecks.poolStats.recycleHits).toBeGreaterThan(0);

    // 6. Test Exposure +1 stop in Primera doubles linear 0.18 -> 0.36
    await page.getByLabel('Exposure Stops value').fill('1');
    const expCheck = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      const exec = await eng.renderFrame();
      const scene = await eng.getExecutor()!.readbackTexture(exec!.sceneLinearTexture);
      return {
        midAfterPlus1Stop: scene[0]!,
        dispatchedPasses: exec!.dispatchedPasses,
      };
    });
    expect(expCheck.midAfterPlus1Stop).toBeCloseTo(0.36, 2);

    // 7. Dirty-subtree check: switching OpenDRT Look Preset must skip upstream IDT & Primera passes
    await page.getByLabel('OpenDRT Look Preset').selectOption('6'); // Umbra
    const dirtyCheck = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      const exec = await eng.renderFrame();
      return { dispatchedPasses: exec!.dispatchedPasses };
    });
    // Should only re-run OpenDRT + TRC (<= 2 passes; 0 if already rendered by rAF before evaluate!)
    expect(dirtyCheck.dispatchedPasses).toBeLessThanOrEqual(2);

    // 8. Bake +1 stop Primera grade to a 33^3 ACEScct .cube LUT, reset Primera, load the baked .cube back onto the 3D LUT node, and verify exact round-trip (0.18 -> 0.36)!
    const baked = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      return eng.exportCubeLut(
        {
          size: 33,
          inputSpace: 'acescct',
          includeDisplayTransform: false,
          title: 'Primera Plus1Stop Test',
        },
        false,
      );
    });
    expect(baked.size).toBe(33);
    expect(baked.cubeText).toContain('TITLE "Primera Plus1Stop Test"');
    expect(baked.cubeText).toContain('LUT_3D_SIZE 33');

    // Reset Primera back to neutral (0 exposure) and apply the baked .cube LUT on the 3D LUT node
    await page.getByRole('button', { name: 'Reset' }).click();
    const lutRoundTrip = await page.evaluate(async (cubeText) => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      eng.loadCubeLutText('Plus1Stop_Baked.cube', cubeText);
      const exec = await eng.renderFrame();
      const scene = await eng.getExecutor()!.readbackTexture(exec!.sceneLinearTexture);
      return {
        midRgb: [scene[0]!, scene[1]!, scene[2]!],
        diags: exec!.diagnosticsByNode,
      };
    }, baked.cubeText);
    expect(lutRoundTrip.diags['lut'] ?? []).toEqual([]);
    expect(lutRoundTrip.midRgb[0]).toBeCloseTo(0.36, 2);
    expect(lutRoundTrip.midRgb[1]).toBeCloseTo(0.36, 2);
    expect(lutRoundTrip.midRgb[2]).toBeCloseTo(0.36, 2);

    // 9. Verify GPU tetrahedral vs trilinear interpolation on asymmetric 2x2x2 cube in linear ACEScg
    const interpCheck = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      const w = 16;
      const h = 16;
      const data = new Float32Array(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        data[i * 4 + 0] = 0.5;
        data[i * 4 + 1] = 0.5;
        data[i * 4 + 2] = 0.5;
        data[i * 4 + 3] = 1.0;
      }
      eng.loadDecodedImage(
        {
          width: w,
          height: h,
          data,
          format: 'tiff',
          bitDepth: 32,
          channels: 4,
          isFloat: true,
          fileName: 'mid05.tif',
        },
        'acescg',
      );
      const asymmetricCube = [
        'TITLE "Neutral Diagonal GPU Test"',
        'LUT_3D_SIZE 2',
        '0.0 0.0 0.0',
        '1.0 0.4 0.0',
        '0.0 1.0 0.0',
        '1.0 1.0 0.0',
        '0.0 0.0 1.0',
        '1.0 0.0 1.0',
        '0.0 1.0 1.0',
        '1.0 1.0 1.0',
      ].join('\n');
      eng.loadCubeLutText('asymmetric.cube', asymmetricCube);
      await eng.renderFrame();
      return true;
    });
    expect(interpCheck).toBe(true);

    // Switch LUT working space to ACEScg Linear so [0.5, 0.5, 0.5] hits exact cube center
    await page.getByLabel('LUT Working Space').selectOption('acescg');
    const tetPixel = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      const exec = await eng.renderFrame();
      const scene = await eng.getExecutor()!.readbackTexture(exec!.sceneLinearTexture);
      return [scene[0]!, scene[1]!, scene[2]!];
    });
    // Tetrahedral strictly preserves neutral diagonal: [0.5, 0.5, 0.5]
    expect(tetPixel[0]).toBeCloseTo(0.5, 3);
    expect(tetPixel[1]).toBeCloseTo(0.5, 3);
    expect(tetPixel[2]).toBeCloseTo(0.5, 3);

    // Switch to Trilinear: green channel bleeds to 0.55
    await page.getByLabel('LUT Interpolation Mode').selectOption('trilinear');
    const triPixel = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      const exec = await eng.renderFrame();
      const scene = await eng.getExecutor()!.readbackTexture(exec!.sceneLinearTexture);
      return [scene[0]!, scene[1]!, scene[2]!];
    });
    expect(triPixel[0]).toBeCloseTo(0.5, 3);
    expect(triPixel[1]).toBeCloseTo(0.55, 3);
    expect(triPixel[2]).toBeCloseTo(0.5, 3);

    // 10. Verify DCTL Developer Workbench: live DCTL edit -> GPU NaN detection -> overlay -> WGSL/Uniforms tabs
    await page.getByRole('button', { name: 'DCTL Dev' }).click();
    await page.getByRole('tab', { name: 'Source' }).click();
    const nanDctl = [
      'DEFINE_UI_PARAMS(gain, Gain, DCTLUI_SLIDER_FLOAT, 1.0, 0.0, 4.0, 0.01)',
      '__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B) {',
      '  float z = 0.0f;',
      '  if (p_X < p_Width / 2) return make_float3(z / z, p_G, p_B);',
      '  return make_float3(p_R * gain, p_G * gain, p_B * gain);',
      '}',
    ].join('\n');
    await page.getByLabel('Live DCTL Source Editor').fill(nanDctl);
    await page.getByRole('button', { name: 'Compile & Run' }).click();
    await page.getByRole('tab', { name: /Health & Diag/ }).click();
    await page.getByRole('button', { name: 'NaN / Inf', exact: true }).click();

    const nanHealth = await page.evaluate(async () => {
      const eng = (window as unknown as { __PRIMERA_ENGINE__: EngineHandle }).__PRIMERA_ENGINE__;
      await eng.renderFrame();
      return eng.refreshPixelHealth();
    });
    expect(nanHealth?.grading?.nanCount).toBe(128); // left half of 16x16 image = 8*16 = 128 NaN pixels!
    await page.screenshot({ path: 'test-results/studio-dctl-dev.png' });

    // Inspect WGSL, Preproc C, and Uniforms tabs cleanly
    await page.getByRole('tab', { name: 'WGSL' }).click();
    await expect(page.locator('.dev-code-pre')).toContainText('dctl_u_transform');
    await page.getByRole('tab', { name: 'Preproc C' }).click();
    await page.getByRole('tab', { name: 'Uniforms' }).click();
    await expect(page.locator('.dev-ubo-table')).toContainText('gain');

    // 11. Verify zero console errors & zero uncaught page errors throughout entire session
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
