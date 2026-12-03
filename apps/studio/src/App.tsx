import { useCallback, useEffect, useRef, useState } from 'react';
import { DctlDevPane } from './components/DctlDevPane.tsx';
import { ExportModal } from './components/ExportModal.tsx';
import { InspectorPane } from './components/InspectorPane.tsx';
import { NodeGraphPane } from './components/NodeGraphPane.tsx';
import { ScopesPane } from './components/ScopesPane.tsx';
import { TopBar } from './components/TopBar.tsx';
import { ViewportPane } from './components/ViewportPane.tsx';
import { studioController } from './engine/renderController.ts';
import { useGradingStore } from './store/gradingStore.ts';

const LAYOUT_STORAGE_KEY = 'primera_studio_layout_v2';
const DEFAULT_DOCK_RATIO = 0.33;
const DEFAULT_INSPECTOR_WIDTH = 340;
const DEFAULT_DEV_WIDTH = 420;
const MIN_DOCK_HEIGHT = 140;
const MIN_VIEWPORT_HEIGHT = 200;
const MIN_INSPECTOR_WIDTH = 260;
const MIN_DEV_WIDTH = 300;
const MIN_LEFT_WIDTH = 420;

function clampDockHeight(h: number): number {
  const maxH = Math.max(MIN_DOCK_HEIGHT, window.innerHeight - 44 - MIN_VIEWPORT_HEIGHT);
  return Math.round(Math.min(maxH, Math.max(MIN_DOCK_HEIGHT, h)));
}

function defaultDockHeight(): number {
  return clampDockHeight(Math.round(window.innerHeight * DEFAULT_DOCK_RATIO));
}

function clampInspectorWidth(w: number): number {
  const maxW = Math.min(680, Math.max(MIN_INSPECTOR_WIDTH, window.innerWidth - MIN_LEFT_WIDTH));
  return Math.round(Math.min(maxW, Math.max(MIN_INSPECTOR_WIDTH, w)));
}

function clampDevWidth(w: number, inspectorW: number): number {
  const maxW = Math.min(660, Math.max(MIN_DEV_WIDTH, window.innerWidth - inspectorW - 360));
  return Math.round(Math.min(maxW, Math.max(MIN_DEV_WIDTH, w)));
}

function loadSavedLayout(): {
  dockHeight: number;
  dockIsCustom: boolean;
  inspectorWidth: number;
} {
  try {
    const raw = localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<{
        dockHeight: number;
        dockIsCustom: boolean;
        inspectorWidth: number;
      }>;
      const dockIsCustom = parsed.dockIsCustom === true && typeof parsed.dockHeight === 'number';
      return {
        dockHeight: dockIsCustom
          ? clampDockHeight(parsed.dockHeight!)
          : defaultDockHeight(),
        dockIsCustom,
        inspectorWidth: clampInspectorWidth(
          typeof parsed.inspectorWidth === 'number'
            ? parsed.inspectorWidth
            : DEFAULT_INSPECTOR_WIDTH,
        ),
      };
    }
  } catch {
    // Ignore storage failures
  }
  return {
    dockHeight: defaultDockHeight(),
    dockIsCustom: false,
    inspectorWidth: clampInspectorWidth(DEFAULT_INSPECTOR_WIDTH),
  };
}

export function App() {
  const viewportCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scopeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [exportOpen, setExportOpen] = useState(false);

  const devPanelOpen = useGradingStore((s) => s.devPanelOpen);

  const initialLayout = useRef(loadSavedLayout());
  const [dockHeight, setDockHeight] = useState(initialLayout.current.dockHeight);
  const [dockIsCustom, setDockIsCustom] = useState(initialLayout.current.dockIsCustom);
  const dockIsCustomRef = useRef(dockIsCustom);
  dockIsCustomRef.current = dockIsCustom;

  const [inspectorWidth, setInspectorWidth] = useState(
    initialLayout.current.inspectorWidth,
  );
  const [devWidth, setDevWidth] = useState(() =>
    clampDevWidth(DEFAULT_DEV_WIDTH, initialLayout.current.inspectorWidth),
  );
  const [activeSplitter, setActiveSplitter] = useState<'dock' | 'inspector' | 'dev' | null>(
    null,
  );

  // Persist user layout preferences
  useEffect(() => {
    try {
      localStorage.setItem(
        LAYOUT_STORAGE_KEY,
        JSON.stringify({ dockHeight, dockIsCustom, inspectorWidth }),
      );
    } catch {
      // Ignore storage quota errors
    }
  }, [dockHeight, dockIsCustom, inspectorWidth]);

  // Keep dock at 33% of window height by default (or clamped if user dragged it) on window resize
  useEffect(() => {
    const onResize = () => {
      setDockHeight((h) =>
        dockIsCustomRef.current ? clampDockHeight(h) : defaultDockHeight(),
      );
      setInspectorWidth((w) => clampInspectorWidth(w));
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  // Initialize WebGPU engine once both canvases mount
  useEffect(() => {
    if (!viewportCanvasRef.current || !scopeCanvasRef.current) return;
    void studioController.initialize(
      viewportCanvasRef.current,
      scopeCanvasRef.current,
    );
  }, []);

  // Grading keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'SELECT' ||
          target.tagName === 'TEXTAREA')
      ) {
        return;
      }

      const store = useGradingStore.getState();
      if ((e.key === 'd' || e.key === 'D') && (e.shiftKey || e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        const targetId =
          store.selectedNodeId === 'source' ? 'grade' : store.selectedNodeId;
        store.toggleNodeBypass(targetId);
      } else if (e.key === 's' || e.key === 'S') {
        if (!e.ctrlKey && !e.metaKey) {
          store.setViewport({ splitEnabled: !store.viewport.splitEnabled });
        }
      } else if (e.key === '0') {
        store.resetViewport();
      } else if (e.key === '1') {
        store.setViewport({ zoom: 1, panX: 0, panY: 0 });
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleDockSplitterDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      const target = e.currentTarget;
      target.setPointerCapture(e.pointerId);
      setActiveSplitter('dock');

      const startY = e.clientY;
      const startH = dockHeight;

      const onMove = (ev: PointerEvent) => {
        const delta = startY - ev.clientY;
        setDockIsCustom(true);
        setDockHeight(clampDockHeight(startH + delta));
      };
      const onUp = () => {
        setActiveSplitter(null);
        target.removeEventListener('pointermove', onMove);
        target.removeEventListener('pointerup', onUp);
        target.removeEventListener('pointercancel', onUp);
      };

      target.addEventListener('pointermove', onMove);
      target.addEventListener('pointerup', onUp);
      target.addEventListener('pointercancel', onUp);
    },
    [dockHeight],
  );

  const handleDockReset = useCallback(() => {
    setDockIsCustom(false);
    setDockHeight(defaultDockHeight());
  }, []);

  const handleInspectorSplitterDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      const target = e.currentTarget;
      target.setPointerCapture(e.pointerId);
      setActiveSplitter('inspector');

      const startX = e.clientX;
      const startW = inspectorWidth;

      const onMove = (ev: PointerEvent) => {
        const delta = startX - ev.clientX;
        setInspectorWidth(clampInspectorWidth(startW + delta));
      };
      const onUp = () => {
        setActiveSplitter(null);
        target.removeEventListener('pointermove', onMove);
        target.removeEventListener('pointerup', onUp);
        target.removeEventListener('pointercancel', onUp);
      };

      target.addEventListener('pointermove', onMove);
      target.addEventListener('pointerup', onUp);
      target.addEventListener('pointercancel', onUp);
    },
    [inspectorWidth],
  );

  const handleDevSplitterDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      const target = e.currentTarget;
      target.setPointerCapture(e.pointerId);
      setActiveSplitter('dev');

      const startX = e.clientX;
      const startW = devWidth;

      const onMove = (ev: PointerEvent) => {
        const delta = startX - ev.clientX;
        setDevWidth(clampDevWidth(startW + delta, inspectorWidth));
      };
      const onUp = () => {
        setActiveSplitter(null);
        target.removeEventListener('pointermove', onMove);
        target.removeEventListener('pointerup', onUp);
        target.removeEventListener('pointercancel', onUp);
      };

      target.addEventListener('pointermove', onMove);
      target.addEventListener('pointerup', onUp);
      target.addEventListener('pointercancel', onUp);
    },
    [devWidth, inspectorWidth],
  );

  const mainGridColumns = devPanelOpen
    ? `minmax(0, 1fr) 5px ${clampDevWidth(devWidth, inspectorWidth)}px 5px ${inspectorWidth}px`
    : `minmax(0, 1fr) 5px ${inspectorWidth}px`;

  return (
    <div
      className={`studio-shell ${activeSplitter ? `is-resizing-${activeSplitter === 'dev' ? 'inspector' : activeSplitter}` : ''}`}
    >
      <TopBar onOpenExport={() => setExportOpen(true)} />
      <div className="studio-workspace">
        <main
          className="studio-main"
          style={{
            gridTemplateColumns: mainGridColumns,
          }}
        >
          <ViewportPane canvasRef={viewportCanvasRef} />
          {devPanelOpen && (
            <>
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize DCTL developer workbench"
                title="Drag to resize DCTL Dev Workbench (double-click to reset)"
                className={`splitter splitter-v ${activeSplitter === 'dev' ? 'is-dragging' : ''}`}
                onPointerDown={handleDevSplitterDown}
                onDoubleClick={() =>
                  setDevWidth(clampDevWidth(DEFAULT_DEV_WIDTH, inspectorWidth))
                }
              />
              <DctlDevPane />
            </>
          )}
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize inspector panel"
            title="Drag to resize DCTL Inspector (double-click to reset)"
            className={`splitter splitter-v ${activeSplitter === 'inspector' ? 'is-dragging' : ''}`}
            onPointerDown={handleInspectorSplitterDown}
            onDoubleClick={() =>
              setInspectorWidth(clampInspectorWidth(DEFAULT_INSPECTOR_WIDTH))
            }
          />
          <InspectorPane />
        </main>
        <div
          role="separator"
          aria-orientation="horizontal"
          aria-label="Resize bottom dock"
          title="Drag to resize Node Graph & Scopes (double-click to reset to 33%)"
          className={`splitter splitter-h ${activeSplitter === 'dock' ? 'is-dragging' : ''}`}
          onPointerDown={handleDockSplitterDown}
          onDoubleClick={handleDockReset}
        />
        <div className="studio-dock" style={{ height: `${dockHeight}px` }}>
          <NodeGraphPane />
          <ScopesPane canvasRef={scopeCanvasRef} />
        </div>
      </div>
      <ExportModal open={exportOpen} onClose={() => setExportOpen(false)} />
    </div>
  );
}
