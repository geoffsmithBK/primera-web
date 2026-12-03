import type { DctlDiagnostic } from '@primera/dctl-wgsl';
import type { TextureHealthStats, ViewportDebugMode } from '@primera/engine';
import { useEffect, useMemo, useRef, useState } from 'react';
import { studioController } from '../engine/renderController.ts';
import { useGradingStore } from '../store/gradingStore.ts';

type DevTab = 'health' | 'source' | 'wgsl' | 'preproc' | 'uniforms';

const DEBUG_VIEW_MODES: Array<{ id: ViewportDebugMode; label: string; hint: string }> = [
  { id: 'normal', label: 'Normal', hint: 'Standard OpenDRT display view' },
  {
    id: 'nan_inf',
    label: 'NaN / Inf',
    hint: 'Highlights NaN pixels in magenta (#FF00E6) and ±Inf in cyan (#00FFFF)',
  },
  {
    id: 'negative',
    label: 'Negative',
    hint: 'Highlights negative channels (< 0.0) in DCTL working space or scene linear',
  },
  {
    id: 'false_color',
    label: 'False Color',
    hint: 'Scene-linear exposure stops around 0.18 mid-grey (Green=0 EV, Pink=+1 EV, Red=>+4 EV)',
  },
];

function fmtFloat(v: number): string {
  if (Number.isNaN(v)) return 'NaN';
  if (!Number.isFinite(v)) return v > 0 ? '+Inf' : '-Inf';
  return v.toFixed(4);
}

function fmtRgb(rgb: readonly [number, number, number]): string {
  return `${fmtFloat(rgb[0])}  ${fmtFloat(rgb[1])}  ${fmtFloat(rgb[2])}`;
}

function HealthTable({
  title,
  stats,
}: {
  title: string;
  stats: TextureHealthStats | null;
}) {
  if (!stats) {
    return (
      <div className="dev-card">
        <div className="dev-card-title">{title}</div>
        <div className="dev-muted">Waiting for GPU analysis…</div>
      </div>
    );
  }
  const hasNan = stats.nanCount > 0;
  const hasInf = stats.infCount > 0;
  const hasNeg = stats.negCount > 0;

  return (
    <div className="dev-card">
      <div className="dev-card-title">
        <span>{title}</span>
        <span className="dev-mono-dim">{stats.totalPixels.toLocaleString()} px</span>
      </div>
      <div className="health-grid">
        <div className={`health-metric ${hasNan ? 'is-danger' : 'is-ok'}`}>
          <span className="health-k">NaN</span>
          <span className="health-v">{stats.nanCount.toLocaleString()}</span>
        </div>
        <div className={`health-metric ${hasInf ? 'is-danger' : 'is-ok'}`}>
          <span className="health-k">±Inf</span>
          <span className="health-v">{stats.infCount.toLocaleString()}</span>
        </div>
        <div className={`health-metric ${hasNeg ? 'is-warn' : ''}`}>
          <span className="health-k">&lt; 0.0</span>
          <span className="health-v">{stats.negCount.toLocaleString()}</span>
        </div>
        <div className="health-metric">
          <span className="health-k">&gt; 1.0</span>
          <span className="health-v">{stats.aboveOneCount.toLocaleString()}</span>
        </div>
      </div>
      <div className="health-minmax">
        <div>
          <span className="dev-label-dim">Min RGB:</span>{' '}
          <code>{fmtRgb(stats.minRgb)}</code>
        </div>
        <div>
          <span className="dev-label-dim">Max RGB:</span>{' '}
          <code>{fmtRgb(stats.maxRgb)}</code>
        </div>
      </div>
    </div>
  );
}

function NumberedCodeView({
  code,
  highlightLines,
}: {
  code: string;
  highlightLines?: Set<number>;
}) {
  const lines = useMemo(() => code.split('\n'), [code]);
  return (
    <div className="dev-code-scroll">
      <pre className="dev-code-pre">
        {lines.map((line, i) => {
          const ln = i + 1;
          const isHl = highlightLines?.has(ln) ?? false;
          return (
            <div key={ln} className={`dev-code-line ${isHl ? 'is-hl' : ''}`}>
              <span className="dev-ln">{ln}</span>
              <span className="dev-lc">{line || ' '}</span>
            </div>
          );
        })}
      </pre>
    </div>
  );
}

export function DctlDevPane() {
  const graph = useGradingStore((s) => s.graph);
  const selectedNodeId = useGradingStore((s) => s.selectedNodeId);
  const dctlDebugByNode = useGradingStore((s) => s.dctlDebugByNode);
  const debugViewMode = useGradingStore((s) => s.debugViewMode);
  const pixelHealth = useGradingStore((s) => s.pixelHealth);
  const pixelProbe = useGradingStore((s) => s.pixelProbe);

  const setDevPanelOpen = useGradingStore((s) => s.setDevPanelOpen);
  const setDebugViewMode = useGradingStore((s) => s.setDebugViewMode);
  const updateNodeDctlSource = useGradingStore((s) => s.updateNodeDctlSource);

  const [targetNodeId, setTargetNodeId] = useState<'grade' | 'output'>(
    selectedNodeId === 'output' ? 'output' : 'grade',
  );
  const [activeTab, setActiveTab] = useState<DevTab>('health');
  const [draftSource, setDraftSource] = useState('');
  const [copiedMsg, setCopiedMsg] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  // Follow node selection when switching between Grading DCTL and OpenDRT
  useEffect(() => {
    if (selectedNodeId === 'grade' || selectedNodeId === 'output') {
      setTargetNodeId(selectedNodeId);
    }
  }, [selectedNodeId]);

  const targetNode = graph.nodes.find((n) => n.id === targetNodeId);
  const liveSource =
    targetNode && (targetNode.type === 'dctl' || targetNode.type === 'display_transform')
      ? targetNode.source
      : '';
  const debugInfo = dctlDebugByNode[targetNodeId];

  // Sync editor draft when node/preset changes
  useEffect(() => {
    setDraftSource(liveSource);
  }, [liveSource, targetNodeId]);

  const isDirty = draftSource !== liveSource;
  const sourceLines = useMemo(() => liveSource.split(/\r?\n/), [liveSource]);

  const diagnostics: DctlDiagnostic[] = debugInfo?.diagnostics ?? [];
  const errCount = diagnostics.filter((d) => d.severity === 'error').length;
  const warnCount = diagnostics.filter((d) => d.severity === 'warning').length;

  const wgslErrorLines = useMemo(() => {
    const s = new Set<number>();
    for (const d of diagnostics) {
      if (d.stage === 'wgsl' && d.line > 0) s.add(d.line);
    }
    return s;
  }, [diagnostics]);

  const handleApplySource = () => {
    updateNodeDctlSource(targetNodeId, draftSource);
  };

  const handleJumpToLine = (line: number, stage?: DctlDiagnostic['stage']) => {
    if (stage === 'wgsl') {
      setActiveTab('wgsl');
      return;
    }
    setActiveTab('source');
    setTimeout(() => {
      const ta = textareaRef.current;
      if (!ta) return;
      const lines = ta.value.split('\n');
      let pos = 0;
      for (let i = 0; i < Math.min(Math.max(0, line - 1), lines.length); i++) {
        pos += lines[i]!.length + 1;
      }
      const lineLen = lines[Math.max(0, line - 1)]?.length ?? 0;
      ta.focus();
      ta.setSelectionRange(pos, pos + lineLen);
      // Scroll line into view cleanly
      const lineHeight = 17;
      ta.scrollTop = Math.max(0, (line - 6) * lineHeight);
    }, 30);
  };

  const handleCopy = async (text: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedMsg(`Copied ${label}`);
      setTimeout(() => setCopiedMsg(null), 1800);
    } catch {
      setCopiedMsg('Clipboard unavailable');
      setTimeout(() => setCopiedMsg(null), 1800);
    }
  };

  const handleDownloadDctl = () => {
    const base = (targetNode?.label ?? 'custom').replace(/[^a-zA-Z0-9._-]+/g, '_');
    const blob = new Blob([draftSource], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${base}.dctl`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };

  // Compute scene-linear EV relative to 0.18 mid-grey for hover probe
  const probeEv = useMemo(() => {
    if (!pixelProbe) return null;
    const [r, g, b] = pixelProbe.sceneLinear;
    const y = 0.272229 * r + 0.674082 * g + 0.053689 * b;
    if (!Number.isFinite(y) || y <= 0) return null;
    return Math.log2(y / 0.18);
  }, [pixelProbe]);

  return (
    <section className="dev-pane" aria-label="DCTL Developer Workbench">
      <div className="dev-header">
        <div className="dev-header-left">
          <span className="dev-title">DCTL DEV</span>
          <select
            className="select-input select-compact"
            aria-label="Debug target DCTL node"
            value={targetNodeId}
            onChange={(e) => setTargetNodeId(e.target.value as 'grade' | 'output')}
          >
            <option value="grade">02 · {graph.nodes.find((n) => n.id === 'grade')?.label ?? 'Grading'}</option>
            <option value="output">04 · {graph.nodes.find((n) => n.id === 'output')?.label ?? 'OpenDRT'}</option>
          </select>
          {debugInfo && (
            <span className={`dev-status-pill ${debugInfo.ok ? 'is-ok' : 'is-err'}`}>
              {debugInfo.ok ? `OK · ${debugInfo.timings.totalMs.toFixed(1)}ms` : `${errCount} ERR`}
            </span>
          )}
        </div>
        <button
          className="btn-mini"
          onClick={() => setDevPanelOpen(false)}
          title="Close DCTL Developer Workbench"
        >
          ✕
        </button>
      </div>

      <div className="dev-tabs" role="tablist">
        <button
          role="tab"
          aria-selected={activeTab === 'health'}
          className={`dev-tab ${activeTab === 'health' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('health')}
        >
          Health & Diag
          {(errCount > 0 || (pixelHealth.grading?.nanCount ?? 0) > 0) && (
            <span className="dev-dot-err" />
          )}
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'source'}
          className={`dev-tab ${activeTab === 'source' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('source')}
        >
          Source{isDirty ? ' *' : ''}
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'wgsl'}
          className={`dev-tab ${activeTab === 'wgsl' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('wgsl')}
        >
          WGSL
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'preproc'}
          className={`dev-tab ${activeTab === 'preproc' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('preproc')}
        >
          Preproc C
        </button>
        <button
          role="tab"
          aria-selected={activeTab === 'uniforms'}
          className={`dev-tab ${activeTab === 'uniforms' ? 'is-active' : ''}`}
          onClick={() => setActiveTab('uniforms')}
        >
          Uniforms
        </button>
      </div>

      {activeTab === 'health' && (
        <div className="dev-body">
          {/* Viewport Debug Overlay Mode */}
          <div className="dev-card">
            <div className="dev-card-title">
              <span>Viewport Debug Overlay</span>
              <button
                className="btn-mini"
                onClick={() => void studioController.refreshPixelHealth()}
                title="Re-run GPU pixel health pass"
              >
                ↻ Analyze
              </button>
            </div>
            <div className="dev-mode-pills">
              {DEBUG_VIEW_MODES.map((m) => (
                <button
                  key={m.id}
                  className={`preset-pill ${debugViewMode === m.id ? 'is-active' : ''}`}
                  title={m.hint}
                  onClick={() => setDebugViewMode(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>
            {debugViewMode === 'nan_inf' && (
              <div className="dev-legend">
                <span className="legend-chip" style={{ color: '#ff33eb' }}>■ NaN</span>
                <span className="legend-chip" style={{ color: '#00f5ff' }}>■ ±Inf</span>
              </div>
            )}
            {debugViewMode === 'false_color' && (
              <div className="dev-legend">
                <span className="legend-chip" style={{ color: '#8f5cff' }}>■ &lt;-5EV</span>
                <span className="legend-chip" style={{ color: '#27c4e6' }}>■ Shadow</span>
                <span className="legend-chip" style={{ color: '#3cd45c' }}>■ 18% (0EV)</span>
                <span className="legend-chip" style={{ color: '#f28fb8' }}>■ +1EV Skin</span>
                <span className="legend-chip" style={{ color: '#f5d62e' }}>■ +3EV</span>
                <span className="legend-chip" style={{ color: '#f22424' }}>■ &gt;+4EV</span>
              </div>
            )}
          </div>

          {/* Live GPU Pixel Health */}
          <HealthTable
            title={`DCTL Output Health (${pixelHealth.gradingSpaceName.toUpperCase()})`}
            stats={pixelHealth.grading}
          />
          <HealthTable
            title={`Scene Linear Health (${graph.workingSpace === 'acescg' ? 'ACEScg' : 'DWG'})`}
            stats={pixelHealth.scene}
          />

          {/* Live Cursor Pipeline Trace */}
          <div className="dev-card">
            <div className="dev-card-title">
              <span>Pixel Pipeline Trace</span>
              {pixelProbe && (
                <span className="dev-mono-dim">
                  ({pixelProbe.x}, {pixelProbe.y})
                  {probeEv !== null ? ` · ${probeEv >= 0 ? '+' : ''}${probeEv.toFixed(2)} EV` : ''}
                </span>
              )}
            </div>
            {pixelProbe ? (
              <div className="probe-trace">
                <div className="probe-trace-row">
                  <span className="dev-label-dim">
                    {pixelProbe.gradingSpaceName.toUpperCase()}:
                  </span>
                  <code>{fmtRgb(pixelProbe.gradingSpace)}</code>
                </div>
                <div className="probe-trace-row">
                  <span className="dev-label-dim">Scene Lin:</span>
                  <code>{fmtRgb(pixelProbe.sceneLinear)}</code>
                </div>
                <div className="probe-trace-row">
                  <span className="dev-label-dim">Display 0–1:</span>
                  <code>{fmtRgb(pixelProbe.displayRgb)}</code>
                </div>
                <div className="probe-trace-row">
                  <span className="dev-label-dim">Display 10b:</span>
                  <code>
                    {pixelProbe.displayRgb
                      .map((v) =>
                        Number.isFinite(v)
                          ? Math.round(Math.min(1, Math.max(0, v)) * 1023)
                          : 'NaN',
                      )
                      .join('  ')}
                  </code>
                </div>
              </div>
            ) : (
              <div className="dev-muted">Hover over the viewport to trace per-pixel floats.</div>
            )}
          </div>

          {/* Diagnostics */}
          <div className="dev-card">
            <div className="dev-card-title">
              <span>Compiler & Shader Diagnostics</span>
              <span className="dev-mono-dim">
                {errCount}E · {warnCount}W · {diagnostics.length - errCount - warnCount}I
              </span>
            </div>
            {diagnostics.length === 0 ? (
              <div className="dev-ok-msg">
                Zero compiler, lint, or WebGPU WGSL validation diagnostics.
              </div>
            ) : (
              <div className="dev-diag-list">
                {diagnostics.map((d, idx) => {
                  const snippet =
                    d.stage !== 'wgsl' && d.line > 0 && d.line <= sourceLines.length
                      ? sourceLines[d.line - 1]?.trim()
                      : undefined;
                  return (
                    <button
                      key={idx}
                      className={`dev-diag-row diag-sev-${d.severity}`}
                      onClick={() => handleJumpToLine(d.line, d.stage)}
                      title="Click to jump to line"
                    >
                      <div className="dev-diag-head">
                        <span className={`dev-stage-tag stage-${d.stage ?? 'codegen'}`}>
                          {(d.stage ?? 'codegen').toUpperCase()}
                        </span>
                        <span className="dev-diag-loc">
                          L{d.line}:{d.column}
                        </span>
                        <span className="dev-diag-msg">{d.message}</span>
                      </div>
                      {snippet && <code className="dev-diag-snippet">{snippet}</code>}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Compiler Telemetry */}
          {debugInfo && (
            <div className="dev-card">
              <div className="dev-card-title">
                <span>Compiler Telemetry</span>
                <span className="dev-mono-dim">{debugInfo.entryKind} entry</span>
              </div>
              <div className="dev-stats-grid">
                <div>
                  <span className="dev-label-dim">Preprocess:</span>{' '}
                  <code>{debugInfo.timings.preprocessMs.toFixed(2)}ms</code>
                </div>
                <div>
                  <span className="dev-label-dim">Parse (C99):</span>{' '}
                  <code>{debugInfo.timings.parseMs.toFixed(2)}ms</code>
                </div>
                <div>
                  <span className="dev-label-dim">Codegen:</span>{' '}
                  <code>{debugInfo.timings.codegenMs.toFixed(2)}ms</code>
                </div>
                <div>
                  <span className="dev-label-dim">Lines:</span>{' '}
                  <code>
                    {debugInfo.stats.sourceLines} → {debugInfo.stats.wgslLines} WGSL
                  </code>
                </div>
                <div>
                  <span className="dev-label-dim">Functions / Structs:</span>{' '}
                  <code>
                    {debugInfo.stats.functions.length} fn · {debugInfo.stats.structs.length} struct
                  </code>
                </div>
                <div>
                  <span className="dev-label-dim">UBO / Macros:</span>{' '}
                  <code>
                    {debugInfo.stats.uniformByteSize} B · {debugInfo.stats.macroCount} #def
                  </code>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {activeTab === 'source' && (
        <div className="dev-editor-wrap">
          <div className="dev-subbar">
            <span className="dev-mono-dim">
              {draftSource.split('\n').length} lines · ⌘/Ctrl+Enter to compile
            </span>
            <div className="dev-subbar-actions">
              {isDirty && (
                <button
                  className="btn-mini"
                  onClick={() => setDraftSource(liveSource)}
                >
                  Revert
                </button>
              )}
              <button className="btn-mini" onClick={handleDownloadDctl}>
                Download .dctl
              </button>
              <button
                className="btn-mini btn-mini-accent"
                onClick={handleApplySource}
              >
                Compile & Run
              </button>
            </div>
          </div>
          <textarea
            ref={textareaRef}
            className="dev-source-editor"
            aria-label="Live DCTL Source Editor"
            spellCheck={false}
            value={draftSource}
            onChange={(e) => setDraftSource(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                e.preventDefault();
                handleApplySource();
              }
            }}
          />
        </div>
      )}

      {activeTab === 'wgsl' && (
        <div className="dev-code-tab">
          <div className="dev-subbar">
            <span className="dev-mono-dim">
              {debugInfo?.stats.wgslLines ?? 0} lines ·{' '}
              {debugInfo?.entryKind ?? 'scalar'} compute shader
            </span>
            <div className="dev-subbar-actions">
              {copiedMsg && <span className="dev-copied">{copiedMsg}</span>}
              <button
                className="btn-mini"
                onClick={() => void handleCopy(debugInfo?.wgsl ?? '', 'WGSL')}
              >
                Copy WGSL
              </button>
            </div>
          </div>
          <NumberedCodeView
            code={debugInfo?.wgsl ?? '// No compiled WGSL available'}
            highlightLines={wgslErrorLines}
          />
        </div>
      )}

      {activeTab === 'preproc' && (
        <div className="dev-code-tab">
          <div className="dev-subbar">
            <span className="dev-mono-dim">
              {debugInfo?.stats.preprocessedLines ?? 0} lines ·{' '}
              {debugInfo?.stats.macroCount ?? 0} macros expanded
            </span>
            <div className="dev-subbar-actions">
              {copiedMsg && <span className="dev-copied">{copiedMsg}</span>}
              <button
                className="btn-mini"
                onClick={() =>
                  void handleCopy(debugInfo?.preprocessedCode ?? '', 'Preprocessed C')
                }
              >
                Copy C
              </button>
            </div>
          </div>
          <NumberedCodeView
            code={debugInfo?.preprocessedCode ?? '// No preprocessed C available'}
          />
        </div>
      )}

      {activeTab === 'uniforms' && (
        <div className="dev-body">
          <div className="dev-card">
            <div className="dev-card-title">
              <span>Uniform Buffer ABI Layout</span>
              <span className="dev-mono-dim">
                {debugInfo?.uniformLayout.byteSize ?? 0} bytes (16B aligned)
              </span>
            </div>
            {debugInfo ? (
              <div className="dev-ubo-wrap">
                <table className="dev-ubo-table">
                  <thead>
                    <tr>
                      <th>Off</th>
                      <th>DCTL Param</th>
                      <th>Type</th>
                      <th>Value</th>
                      <th>Hex (LE)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {debugInfo.uniformLayout.fields.map((f, idx) => {
                      const liveVal =
                        f.name === '__dctl_width'
                          ? useGradingStore.getState().imageMeta?.width ?? 0
                          : f.name === '__dctl_height'
                            ? useGradingStore.getState().imageMeta?.height ?? 0
                            : targetNode &&
                                (targetNode.type === 'dctl' ||
                                  targetNode.type === 'display_transform') &&
                                targetNode.params[f.name] !== undefined
                              ? targetNode.params[f.name]!
                              : f.defaultValue;
                      return (
                        <tr key={f.wgslFieldName}>
                          <td className="dev-mono-dim">+{f.offsetBytes}</td>
                          <td>
                            <code>{f.name}</code>
                          </td>
                          <td className="dev-type-cell">{f.wgslType}</td>
                          <td className="dev-num-cell">
                            {f.wgslType === 'i32'
                              ? Math.trunc(liveVal)
                              : Number(liveVal).toFixed(4)}
                          </td>
                          <td className="dev-hex-cell">
                            {debugInfo.packedUniformHex[idx] ?? '—'}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="dev-muted">No uniform layout available.</div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
