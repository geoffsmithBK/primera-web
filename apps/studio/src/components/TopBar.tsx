import {
  getOpenDrtDisplayMeta,
  IDT_LIST,
  type DisplayTrcMode,
  type IdtId,
} from '@primera/color';
import type { DisplayTransformNode, SourceNode } from '@primera/engine';
import { useRef } from 'react';
import { studioController } from '../engine/renderController.ts';
import { useGradingStore } from '../store/gradingStore.ts';

interface TopBarProps {
  onOpenExport: () => void;
}

const OPENDRT_LOOK_LABELS = [
  'Standard',
  'Arriba',
  'Sylvan',
  'Colorful',
  'Aery',
  'Dystopic',
  'Umbra',
];

export function TopBar({ onOpenExport }: TopBarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const graph = useGradingStore((s) => s.graph);
  const imageMeta = useGradingStore((s) => s.imageMeta);
  const viewport = useGradingStore((s) => s.viewport);
  const renderStats = useGradingStore((s) => s.renderStats);
  const gpuStatus = useGradingStore((s) => s.gpuStatus);
  const devPanelOpen = useGradingStore((s) => s.devPanelOpen);
  const diagnosticsByNode = useGradingStore((s) => s.diagnosticsByNode);
  const pixelHealth = useGradingStore((s) => s.pixelHealth);

  const setSourceIdt = useGradingStore((s) => s.setSourceIdt);
  const setWorkingSpace = useGradingStore((s) => s.setWorkingSpace);
  const setNodeParam = useGradingStore((s) => s.setNodeParam);
  const toggleNodeBypass = useGradingStore((s) => s.toggleNodeBypass);
  const setDisplayTrcMode = useGradingStore((s) => s.setDisplayTrcMode);
  const setViewport = useGradingStore((s) => s.setViewport);
  const setDevPanelOpen = useGradingStore((s) => s.setDevPanelOpen);

  const totalErrors = Object.values(diagnosticsByNode).reduce(
    (sum, list) => sum + list.filter((d) => d.severity === 'error').length,
    0,
  );
  const totalNans =
    (pixelHealth.grading?.nanCount ?? 0) + (pixelHealth.grading?.infCount ?? 0);

  const sourceNode = graph.nodes.find((n): n is SourceNode => n.type === 'source');
  const gradeNode = graph.nodes.find((n) => n.id === 'grade');
  const outputNode = graph.nodes.find(
    (n): n is DisplayTransformNode => n.type === 'display_transform',
  );

  const lookIdx = Math.trunc(outputNode?.params['look_preset'] ?? 0);
  const displayIdx = Math.trunc(outputNode?.params['display_encoding_preset'] ?? 1);
  const displayMeta = getOpenDrtDisplayMeta(displayIdx);
  const gradeBypassed = gradeNode?.type === 'dctl' ? gradeNode.bypass : false;

  const groupedIdts = {
    'Display / Stills': IDT_LIST.filter((d) => d.category === 'Display / Stills'),
    'ACES / Working': IDT_LIST.filter((d) => d.category === 'ACES / Working'),
    'Camera Log': IDT_LIST.filter((d) => d.category === 'Camera Log'),
  };

  return (
    <header className="topbar">
      <div className="topbar-group">
        <div className="brand">
          <span className="brand-dot" />
          <span className="brand-name">PRIMERA</span>
          <span className="brand-tag">WEB</span>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".png,.tif,.tiff,.exr,.dctl,.cube"
          style={{ display: 'none' }}
          onChange={async (e) => {
            const file = e.target.files?.[0];
            if (file) {
              try {
                await studioController.loadImageFile(file);
              } catch (err) {
                alert(err instanceof Error ? err.message : String(err));
              }
            }
            e.target.value = '';
          }}
        />
        <button
          className="btn btn-secondary"
          onClick={() => fileInputRef.current?.click()}
          title="Open PNG, TIFF, OpenEXR (.exr), custom .dctl, or .cube LUT"
        >
          Open Still / LUT
        </button>

        {imageMeta && (
          <div className="meta-pill" title={`${imageMeta.fileName} (${imageMeta.width}×${imageMeta.height})`}>
            <span className="meta-filename">{imageMeta.fileName}</span>
            <span className="meta-spec">
              {imageMeta.width}×{imageMeta.height} · {imageMeta.bitDepth}b
              {imageMeta.isFloat ? 'f' : ''}
            </span>
          </div>
        )}
      </div>

      <div className="topbar-group">
        <label className="inline-control">
          <span className="inline-label">IDT</span>
          <select
            className="select-input select-idt"
            aria-label="Input Device Transform"
            value={sourceNode?.idt ?? 'acescg'}
            onChange={(e) => setSourceIdt(e.target.value as IdtId)}
          >
            {Object.entries(groupedIdts).map(([group, items]) => (
              <optgroup key={group} label={group}>
                {items.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>

        <label className="inline-control">
          <span className="inline-label">Space</span>
          <select
            className="select-input select-compact"
            aria-label="Working Space"
            value={graph.workingSpace}
            onChange={(e) =>
              setWorkingSpace(e.target.value as 'acescg' | 'dwg_linear')
            }
          >
            <option value="acescg">ACEScg/cct</option>
            <option value="dwg_linear">DWG/DI</option>
          </select>
        </label>

        <label className="inline-control">
          <span className="inline-label">DRT</span>
          <select
            className="select-input select-compact"
            aria-label="OpenDRT Look Preset"
            value={lookIdx}
            onChange={(e) =>
              setNodeParam('output', 'look_preset', Number(e.target.value))
            }
          >
            {OPENDRT_LOOK_LABELS.map((lbl, idx) => (
              <option key={lbl} value={idx}>
                {lbl}
              </option>
            ))}
          </select>
        </label>

        <label className="inline-control">
          <span className="inline-label">Out</span>
          <select
            className="select-input select-compact"
            aria-label="OpenDRT Display Encoding"
            value={displayIdx}
            onChange={(e) =>
              setNodeParam(
                'output',
                'display_encoding_preset',
                Number(e.target.value),
              )
            }
          >
            <option value={0}>Rec.1886 2.4</option>
            <option value={1}>sRGB 2.2</option>
            <option value={2}>Display P3</option>
            {displayIdx >= 3 && (
              <option value={displayIdx}>{displayMeta.label}</option>
            )}
          </select>
        </label>

        <label className="inline-control" title="macOS ColorSync piece-wise sRGB TRC compensation vs raw OpenDRT pure power EOTF">
          <span className="inline-label">TRC</span>
          <select
            className="select-input select-compact"
            aria-label="Display TRC Mode"
            value={outputNode?.trcMode ?? 'colorsync_srgb'}
            onChange={(e) => setDisplayTrcMode(e.target.value as DisplayTrcMode)}
          >
            <option value="colorsync_srgb">ColorSync</option>
            <option value="direct_opendrt">Direct</option>
          </select>
        </label>
      </div>

      <div className="topbar-group">
        <button
          className={`btn btn-toggle ${gradeBypassed ? 'is-active-warn' : ''}`}
          onClick={() => toggleNodeBypass('grade')}
          title="Bypass grading node (Shift+D)"
        >
          {gradeBypassed ? 'Bypassed' : 'Bypass'}
        </button>

        <button
          className={`btn btn-toggle ${viewport.splitEnabled ? 'is-active' : ''}`}
          onClick={() =>
            setViewport({ splitEnabled: !viewport.splitEnabled })
          }
          title="Toggle A/B split wipe (S)"
        >
          A/B Split
        </button>

        <button
          className={`btn btn-toggle ${
            totalErrors > 0 || totalNans > 0
              ? 'is-active-warn'
              : devPanelOpen
                ? 'is-active'
                : ''
          }`}
          onClick={() => setDevPanelOpen(!devPanelOpen)}
          title="Toggle DCTL Developer Workbench (Live Source, WGSL, Uniforms, NaN/Inf Health)"
        >
          DCTL Dev
          {(totalErrors > 0 || totalNans > 0) && (
            <span className="dev-btn-badge">
              {totalErrors > 0 ? `${totalErrors}E` : 'NaN'}
            </span>
          )}
        </button>

        <button
          className="btn btn-primary"
          disabled={gpuStatus !== 'ready'}
          onClick={onOpenExport}
        >
          Export…
        </button>

        <span className="perf-badge" title="Last GPU submission time and dispatched compute passes">
          {renderStats.lastFrameMs.toFixed(1)}ms · {renderStats.lastDispatchedPasses}p
        </span>
      </div>
    </header>
  );
}
