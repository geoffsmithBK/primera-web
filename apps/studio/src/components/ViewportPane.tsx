import { useEffect, useRef, useState } from 'react';
import { studioController } from '../engine/renderController.ts';
import { useGradingStore } from '../store/gradingStore.ts';

interface ViewportPaneProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
}

export function ViewportPane({ canvasRef }: ViewportPaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const dragStateRef = useRef<{
    mode: 'none' | 'pan' | 'split';
    startX: number;
    startY: number;
    startPanX: number;
    startPanY: number;
  }>({ mode: 'none', startX: 0, startY: 0, startPanX: 0, startPanY: 0 });

  const viewport = useGradingStore((s) => s.viewport);
  const pixelProbe = useGradingStore((s) => s.pixelProbe);
  const renderStats = useGradingStore((s) => s.renderStats);
  const gpuStatus = useGradingStore((s) => s.gpuStatus);
  const gpuError = useGradingStore((s) => s.gpuError);
  const graph = useGradingStore((s) => s.graph);
  const debugViewMode = useGradingStore((s) => s.debugViewMode);

  const setViewport = useGradingStore((s) => s.setViewport);
  const resetViewport = useGradingStore((s) => s.resetViewport);
  const setDebugViewMode = useGradingStore((s) => s.setDebugViewMode);

  // Sync canvas backing size with DPR via ResizeObserver
  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const updateSize = () => {
      const rect = container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(rect.width * dpr));
      const h = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        studioController.scheduleFrame();
      }
    };

    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(container);
    return () => ro.disconnect();
  }, [canvasRef]);

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    const nextZoom = Math.min(12, Math.max(0.25, viewport.zoom * factor));
    setViewport({ zoom: nextZoom });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const uvX = (e.clientX - rect.left) / Math.max(1, rect.width);

    if (
      viewport.splitEnabled &&
      Math.abs(uvX - viewport.splitPosition) < 0.03
    ) {
      dragStateRef.current = {
        mode: 'split',
        startX: e.clientX,
        startY: e.clientY,
        startPanX: viewport.panX,
        startPanY: viewport.panY,
      };
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    if (e.button === 0 || e.button === 1) {
      dragStateRef.current = {
        mode: 'pan',
        startX: e.clientX,
        startY: e.clientY,
        startPanX: viewport.panX,
        startPanY: viewport.panY,
      };
      e.currentTarget.setPointerCapture(e.pointerId);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const uvX = (e.clientX - rect.left) / Math.max(1, rect.width);
    const uvY = (e.clientY - rect.top) / Math.max(1, rect.height);

    const drag = dragStateRef.current;
    if (drag.mode === 'split') {
      setViewport({ splitPosition: Math.min(0.98, Math.max(0.02, uvX)) });
      return;
    }
    if (drag.mode === 'pan') {
      const dx = (e.clientX - drag.startX) / Math.max(1, rect.width);
      const dy = (e.clientY - drag.startY) / Math.max(1, rect.height);
      setViewport({
        panX: drag.startPanX + dx,
        panY: drag.startPanY + dy,
      });
      return;
    }

    void studioController.probeAtCanvasUv(uvX, uvY);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    dragStateRef.current.mode = 'none';
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    try {
      await studioController.loadImageFile(file);
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    }
  };

  const spaceLabel = graph.workingSpace === 'acescg' ? 'ACEScg' : 'DWG';

  return (
    <section
      className={`viewport-pane ${isDragOver ? 'is-drag-over' : ''}`}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragOver(true);
      }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={handleDrop}
    >
      <div ref={containerRef} className="viewport-canvas-wrap">
        <canvas
          ref={canvasRef}
          className="viewport-canvas"
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => useGradingStore.getState().setPixelProbe(null)}
          onDoubleClick={() => resetViewport()}
        />

        {gpuStatus !== 'ready' && (
          <div className="viewport-overlay">
            <div className="overlay-card">
              <h3>
                {gpuStatus === 'initializing'
                  ? 'Initializing WebGPU & DCTL Compiler…'
                  : gpuStatus === 'unsupported'
                    ? 'WebGPU Required'
                    : 'GPU Engine Error'}
              </h3>
              {gpuError && <p className="overlay-error">{gpuError}</p>}
            </div>
          </div>
        )}

        {isDragOver && (
          <div className="drop-banner">
            Drop PNG, TIFF, OpenEXR (.exr), .dctl, or .cube LUT
          </div>
        )}

        {viewport.splitEnabled && (
          <div className="split-labels">
            <span className="split-tag">ORIGINAL (OpenDRT)</span>
            <span className="split-tag split-tag-graded">GRADED (OpenDRT)</span>
          </div>
        )}
      </div>

      <div className="viewport-hud">
        <div className="hud-group">
          <button
            className="hud-btn"
            onClick={() => resetViewport()}
            title="Fit to viewport (0)"
          >
            Fit
          </button>
          <button
            className="hud-btn"
            onClick={() => setViewport({ zoom: 1, panX: 0, panY: 0 })}
          >
            100%
          </button>
          <button
            className="hud-btn"
            onClick={() => setViewport({ zoom: 2 })}
          >
            200%
          </button>
          <span className="hud-readout">{Math.round(viewport.zoom * 100)}%</span>
          <label className="hud-check" title="TPDF 8-bit display dithering">
            <input
              type="checkbox"
              checked={viewport.dither}
              onChange={(e) => setViewport({ dither: e.target.checked })}
            />
            Dither
          </label>
          <span className="hud-badge">
            {renderStats.canvasColorSpace === 'display-p3' ? 'Display P3' : 'sRGB'} · rgba32f
          </span>
          {debugViewMode !== 'normal' && (
            <button
              className="hud-btn hud-btn-warn"
              onClick={() => setDebugViewMode('normal')}
              title="Click to return to Normal display view"
            >
              Overlay: {debugViewMode === 'nan_inf' ? 'NaN/Inf' : debugViewMode === 'negative' ? 'Negative' : 'False Color'} ✕
            </button>
          )}
        </div>

        <div className="hud-probe">
          {pixelProbe ? (
            <>
              <span className="probe-coord">
                ({pixelProbe.x}, {pixelProbe.y})
              </span>
              <span className="probe-vals">
                {spaceLabel}:{' '}
                {pixelProbe.sceneLinear.map((v) => v.toFixed(3)).join(' ')}
              </span>
              <span className="probe-vals">
                Disp:{' '}
                {pixelProbe.displayRgb.map((v) => v.toFixed(3)).join(' ')}
              </span>
            </>
          ) : (
            <span className="probe-hint">
              Drop PNG/TIFF/EXR/DCTL/CUBE · Scroll zoom · Drag pan
            </span>
          )}
        </div>
      </div>
    </section>
  );
}
