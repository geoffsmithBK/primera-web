import type { IdtId } from '@primera/color';
import { initDctlParser } from '@primera/dctl-wgsl';
import {
  DagExecutor,
  decodeStillImage,
  encodePng16,
  encodeTiffImage,
  GpuScopesRenderer,
  initGpuContext,
  ViewportRenderer,
  WebGpuUnsupportedError,
  type DecodedImage,
  type ExecutionResult,
  type GpuContext,
} from '@primera/engine';
import runtimeWasmUrl from 'web-tree-sitter/tree-sitter.wasm?url';
import cWasmUrl from 'tree-sitter-c/tree-sitter-c.wasm?url';
import { generateCalibrationStill } from '../presets.ts';
import { useGradingStore } from '../store/gradingStore.ts';

export interface ExportStillOptions {
  format: 'png16' | 'tiff16' | 'tiff32f';
  colorSpace: 'display' | 'acescg' | 'aces2065_1';
  compressTiff?: boolean;
}

/**
 * Non-React WebGPU RenderController.
 *
 * Performance invariant: React NEVER sits in the frame render loop.
 * Parameter sliders mutate `useGradingStore` -> this controller subscribes directly
 * to `renderRevision`, coalesces updates into a single `requestAnimationFrame`,
 * updates GPU uniform buffers, executes the dirty DAG subtree, and presents both
 * the Viewport and GPU Compute Scopes.
 */
export class StudioRenderController {
  private gpu: GpuContext | null = null;
  private executor: DagExecutor | null = null;
  private viewportRenderer: ViewportRenderer | null = null;
  private scopesRenderer: GpuScopesRenderer | null = null;

  private viewportCanvas: HTMLCanvasElement | null = null;
  private scopeCanvas: HTMLCanvasElement | null = null;

  private rafId: number | null = null;
  private isRendering = false;
  private pendingRerender = false;
  private lastExecution: ExecutionResult | null = null;
  private unsubscribeStore: (() => void) | null = null;
  private initialized = false;
  private probing = false;

  public async initialize(
    viewportCanvas: HTMLCanvasElement,
    scopeCanvas: HTMLCanvasElement,
  ): Promise<void> {
    if (this.initialized) return;
    this.initialized = true;
    this.viewportCanvas = viewportCanvas;
    this.scopeCanvas = scopeCanvas;

    const store = useGradingStore.getState();

    try {
      await initDctlParser({ runtimeWasmUrl, cWasmUrl });
      const gpu = await initGpuContext();
      this.gpu = gpu;
      this.executor = new DagExecutor(gpu.device);
      this.viewportRenderer = new ViewportRenderer(
        gpu.device,
        viewportCanvas,
        gpu.preferredCanvasFormat,
      );
      this.scopesRenderer = new GpuScopesRenderer(
        gpu.device,
        scopeCanvas,
        gpu.preferredCanvasFormat,
      );

      gpu.device.lost.then((info) => {
        useGradingStore
          .getState()
          ._setGpuStatus('error', `WebGPU device lost: ${info.message || info.reason}`);
      });

      // Compile initial DCTL schemas before first frame so Inspector populates immediately
      await this.syncSchemasForGraph();

      // Load built-in 32-bit float ACEScg calibration still
      const calibration = generateCalibrationStill();
      this.loadDecodedImage(calibration, 'acescg');

      store._setGpuStatus('ready', null, gpu.supportsFloat32Filterable);

      // Subscribe directly to renderRevision outside React
      let prevRev = useGradingStore.getState().renderRevision;
      this.unsubscribeStore = useGradingStore.subscribe((state) => {
        if (state.renderRevision !== prevRev) {
          prevRev = state.renderRevision;
          this.scheduleFrame();
        }
      });

      // Expose read-only test handle for automated Playwright WebGPU verification
      (window as unknown as Record<string, unknown>).__PRIMERA_ENGINE__ = this;

      this.scheduleFrame();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (err instanceof WebGpuUnsupportedError) {
        store._setGpuStatus('unsupported', msg);
      } else {
        store._setGpuStatus('error', msg);
      }
    }
  }

  private async syncSchemasForGraph(): Promise<void> {
    if (!this.executor) return;
    const state = useGradingStore.getState();
    for (const node of state.graph.nodes) {
      if (node.type === 'dctl' || (node.type === 'display_transform' && node.drtKind === 'dctl')) {
        const prog = await this.executor.ensureDctlProgram(node.source, node.label);
        state._setNodeSchema(node.id, prog.compileResult.schema);
      }
    }
  }

  public scheduleFrame(): void {
    if (this.rafId !== null) return;
    this.rafId = requestAnimationFrame(() => {
      this.rafId = null;
      void this.renderFrame();
    });
  }

  public async renderFrame(): Promise<ExecutionResult | null> {
    if (!this.executor || !this.viewportRenderer || !this.scopesRenderer) {
      return null;
    }
    if (!this.executor.hasSourceImage()) return null;

    if (this.isRendering) {
      this.pendingRerender = true;
      return this.lastExecution;
    }

    this.isRendering = true;
    const t0 = performance.now();
    try {
      const state = useGradingStore.getState();

      // Ensure schemas stay synced when user switches presets or drops a custom DCTL
      for (const node of state.graph.nodes) {
        if (node.type === 'dctl' || (node.type === 'display_transform' && node.drtKind === 'dctl')) {
          const prog = await this.executor.ensureDctlProgram(node.source, node.label);
          if (state.dctlSchemas[node.id] !== prog.compileResult.schema) {
            state._setNodeSchema(node.id, prog.compileResult.schema);
          }
        }
      }

      const exec = await this.executor.execute(state.graph, {
        includeUngradedComparison: state.viewport.splitEnabled,
      });
      this.lastExecution = exec;

      const vpW = Math.max(1, this.viewportCanvas?.width ?? 1);
      const vpH = Math.max(1, this.viewportCanvas?.height ?? 1);
      this.viewportRenderer.render(
        exec.displayTexture,
        exec.ungradedDisplayTexture,
        vpW,
        vpH,
        {
          ...state.viewport,
          canvasColorSpace: exec.canvasColorSpace,
        },
      );

      const scW = Math.max(1, this.scopeCanvas?.width ?? 1);
      const scH = Math.max(1, this.scopeCanvas?.height ?? 1);
      this.scopesRenderer.render(
        exec.displayTexture,
        state.scopeMode,
        scW,
        scH,
        state.scopeGain,
      );

      const elapsed = performance.now() - t0;
      const poolStats = this.executor.pool.getStats();

      // Only update React store diagnostics/stats when changed to keep React idle
      state._setDiagnostics(exec.diagnosticsByNode);
      state._setRenderStats({
        lastDispatchedPasses: exec.dispatchedPasses,
        lastFrameMs: elapsed,
        poolAllocated: poolStats.totalAllocated,
        poolRecycled: poolStats.recycleHits,
        canvasColorSpace: exec.canvasColorSpace,
        exportProfile: exec.exportProfile,
      });

      return exec;
    } finally {
      this.isRendering = false;
      if (this.pendingRerender) {
        this.pendingRerender = false;
        this.scheduleFrame();
      }
    }
  }

  public loadDecodedImage(image: DecodedImage, suggestedIdt?: IdtId): void {
    if (!this.executor) return;
    this.executor.uploadSourceImage(image);
    const store = useGradingStore.getState();

    const idt: IdtId =
      suggestedIdt ??
      (image.isFloat
        ? 'acescg'
        : image.colorProfileHint === 'display-p3'
          ? 'display_p3'
          : 'srgb_texture');

    store._setImageMeta({
      width: image.width,
      height: image.height,
      format: image.format,
      bitDepth: image.bitDepth,
      isFloat: image.isFloat,
      fileName: image.fileName ?? 'Untitled',
      colorProfileHint: image.colorProfileHint,
    });
    store.setSourceIdt(idt);
    store.resetViewport();
  }

  public async loadImageBytes(
    bytes: ArrayBuffer | Uint8Array,
    fileName: string,
  ): Promise<DecodedImage> {
    const decoded = decodeStillImage(bytes, fileName);
    this.loadDecodedImage(decoded);
    return decoded;
  }

  public async loadImageFile(file: File): Promise<void> {
    if (/\.dctl$/i.test(file.name)) {
      const text = await file.text();
      useGradingStore.getState().loadCustomDctl(file.name, text);
      return;
    }
    const buf = await file.arrayBuffer();
    await this.loadImageBytes(buf, file.name);
  }

  public async probeAtCanvasUv(uvX: number, uvY: number): Promise<void> {
    if (
      this.probing ||
      !this.executor ||
      !this.viewportRenderer ||
      !this.viewportCanvas ||
      !this.lastExecution
    ) {
      return;
    }
    const { viewport } = useGradingStore.getState();
    const pt = this.viewportRenderer.canvasUvToImagePixel(
      uvX,
      uvY,
      this.viewportCanvas.width,
      this.viewportCanvas.height,
      this.lastExecution.width,
      this.lastExecution.height,
      viewport.zoom,
      viewport.panX,
      viewport.panY,
    );
    if (!pt) {
      useGradingStore.getState().setPixelProbe(null);
      return;
    }

    this.probing = true;
    try {
      const result = await this.executor.probePixel(
        pt.x,
        pt.y,
        this.lastExecution.sceneLinearTexture,
        this.lastExecution.displayTexture,
      );
      useGradingStore.getState().setPixelProbe(result);
    } finally {
      this.probing = false;
    }
  }

  /**
   * Export full-resolution 16-bit PNG, 16-bit integer TIFF, or 32-bit float TIFF
   * directly from the `rgba32float` GPU pipeline without 8-bit browser canvas crushing.
   */
  public async exportStill(
    options: ExportStillOptions,
    triggerDownload = true,
  ): Promise<{ bytes: Uint8Array; fileName: string; mimeType: string }> {
    if (!this.executor) {
      throw new Error('GPU engine not initialized');
    }

    const state = useGradingStore.getState();
    const exec = await this.executor.execute(state.graph);

    let pixels: Float32Array;
    if (options.colorSpace === 'display') {
      pixels = await this.executor.readbackTexture(exec.displayTexture);
    } else if (options.colorSpace === 'acescg') {
      pixels = await this.executor.readbackTexture(exec.sceneLinearTexture, {
        from: state.graph.workingSpace,
        to: 'acescg',
      });
    } else {
      pixels = await this.executor.readbackTexture(exec.sceneLinearTexture, {
        from: state.graph.workingSpace,
        to: 'aces2065_1',
      });
    }

    const baseName = (state.imageMeta?.fileName ?? 'primera_grade').replace(
      /\.(png|tif|tiff)$/i,
      '',
    );

    let bytes: Uint8Array;
    let ext: string;
    let mimeType: string;

    if (options.format === 'png16') {
      bytes = encodePng16(exec.width, exec.height, pixels, {
        profile: options.colorSpace === 'display' ? exec.exportProfile : 'none',
      });
      ext = 'png';
      mimeType = 'image/png';
    } else if (options.format === 'tiff16') {
      bytes = encodeTiffImage(exec.width, exec.height, pixels, {
        bitDepth: 16,
        compress: options.compressTiff ?? false,
      });
      ext = 'tif';
      mimeType = 'image/tiff';
    } else {
      bytes = encodeTiffImage(exec.width, exec.height, pixels, {
        bitDepth: 32,
        compress: options.compressTiff ?? false,
      });
      ext = 'tif';
      mimeType = 'image/tiff';
    }

    const spaceSuffix =
      options.colorSpace === 'display'
        ? exec.exportProfile === 'display-p3'
          ? 'DisplayP3'
          : 'sRGB'
        : options.colorSpace === 'acescg'
          ? 'ACEScg_32f'
          : 'ACES2065-1_32f';
    const fileName = `${baseName}_${spaceSuffix}.${ext}`;

    if (triggerDownload && typeof document !== 'undefined') {
      const blob = new Blob([bytes.buffer as ArrayBuffer], { type: mimeType });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = fileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    }

    return { bytes, fileName, mimeType };
  }

  public getExecutor(): DagExecutor | null {
    return this.executor;
  }

  public getLastExecution(): ExecutionResult | null {
    return this.lastExecution;
  }

  public destroy(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.unsubscribeStore?.();
    this.viewportRenderer?.destroy();
    this.scopesRenderer?.destroy();
    this.executor?.destroy();
    this.initialized = false;
  }
}

export const studioController = new StudioRenderController();
