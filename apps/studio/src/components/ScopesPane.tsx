import type { ScopeMode } from '@primera/engine';
import { useEffect, useRef } from 'react';
import { studioController } from '../engine/renderController.ts';
import { useGradingStore } from '../store/gradingStore.ts';

interface ScopesPaneProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
}

const SCOPE_TABS: Array<{ id: ScopeMode; label: string }> = [
  { id: 'waveform', label: 'Waveform' },
  { id: 'parade', label: 'Parade' },
  { id: 'vectorscope', label: 'Vectorscope' },
  { id: 'histogram', label: 'Histogram' },
];

export function ScopesPane({ canvasRef }: ScopesPaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const scopeMode = useGradingStore((s) => s.scopeMode);
  const scopeGain = useGradingStore((s) => s.scopeGain);
  const setScopeMode = useGradingStore((s) => s.setScopeMode);
  const setScopeGain = useGradingStore((s) => s.setScopeGain);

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

  return (
    <div className="scopes-pane">
      <div className="dock-header">
        <div className="scope-tabs">
          {SCOPE_TABS.map((tab) => (
            <button
              key={tab.id}
              className={`scope-tab ${scopeMode === tab.id ? 'is-active' : ''}`}
              onClick={() => setScopeMode(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <label className="scope-gain">
          <span>Gain</span>
          <input
            type="range"
            min={0.25}
            max={3.0}
            step={0.05}
            value={scopeGain}
            onChange={(e) => setScopeGain(Number(e.target.value))}
          />
        </label>
      </div>

      <div ref={containerRef} className="scopes-canvas-wrap">
        <canvas ref={canvasRef} className="scopes-canvas" />
      </div>
    </div>
  );
}
