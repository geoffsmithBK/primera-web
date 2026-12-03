import type { CieGamutId, ScopeMode } from '@primera/engine';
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
  { id: 'cie1931', label: 'CIE 1931' },
];

const CIE_GAMUT_OPTIONS: Array<{
  id: CieGamutId;
  label: string;
  color: string;
  tooltip: string;
}> = [
  { id: 'rec709', label: 'Rec.709', color: '#ebf0fa', tooltip: 'Rec.709 / sRGB (D65)' },
  { id: 'p3', label: 'P3', color: '#f0b542', tooltip: 'Display P3 (D65)' },
  { id: 'rec2020', label: 'Rec.2020', color: '#3dd4e8', tooltip: 'ITU-R BT.2020 (D65)' },
  { id: 'dwg', label: 'DWG', color: '#c785ff', tooltip: 'DaVinci Wide Gamut (D65)' },
  { id: 'ap1', label: 'ACES AP1', color: '#52db8a', tooltip: 'ACEScg / ACEScct (AP1, D60)' },
  { id: 'ap0', label: 'ACES AP0', color: '#ff6b6b', tooltip: 'ACES2065-1 (AP0, D60)' },
];

export function ScopesPane({ canvasRef }: ScopesPaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const scopeMode = useGradingStore((s) => s.scopeMode);
  const scopeGain = useGradingStore((s) => s.scopeGain);
  const cieGamuts = useGradingStore((s) => s.cieGamuts);
  const cieSource = useGradingStore((s) => s.cieSource);
  const graphWorkingSpace = useGradingStore((s) => s.graph.workingSpace);
  const setScopeMode = useGradingStore((s) => s.setScopeMode);
  const setScopeGain = useGradingStore((s) => s.setScopeGain);
  const toggleCieGamut = useGradingStore((s) => s.toggleCieGamut);
  const setCieSource = useGradingStore((s) => s.setCieSource);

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
  }, [canvasRef, scopeMode]);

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

      <div className="scopes-body">
        <div ref={containerRef} className="scopes-canvas-wrap">
          <canvas ref={canvasRef} className="scopes-canvas" />
        </div>

        {scopeMode === 'cie1931' && (
          <div className="cie-controls" aria-label="CIE 1931 Gamut Overlays">
            <div className="cie-source-toggle" role="group" aria-label="CIE Plot Source">
              <button
                className={`cie-src-btn ${cieSource === 'display' ? 'is-active' : ''}`}
                onClick={() => setCieSource('display')}
                title="Plot the viewer's rendered display gamut (post-OpenDRT)"
              >
                Viewer
              </button>
              <button
                className={`cie-src-btn ${cieSource === 'scene' ? 'is-active' : ''}`}
                onClick={() => setCieSource('scene')}
                title={`Plot pre-DRT scene-referred working space (${graphWorkingSpace === 'acescg' ? 'ACEScg AP1' : 'DWG Linear'})`}
              >
                Scene
              </button>
            </div>

            <div className="cie-gamut-list">
              {CIE_GAMUT_OPTIONS.map((g) => (
                <label key={g.id} className="cie-gamut-item" title={g.tooltip}>
                  <input
                    type="checkbox"
                    checked={cieGamuts[g.id]}
                    onChange={() => toggleCieGamut(g.id)}
                  />
                  <span
                    className="cie-swatch"
                    style={{ backgroundColor: g.color }}
                  />
                  <span>{g.label}</span>
                </label>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
