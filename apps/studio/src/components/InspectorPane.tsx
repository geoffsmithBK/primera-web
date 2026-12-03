import {
  WORKING_SPACES,
  type DisplayTrcMode,
  type WorkingSpaceId,
} from '@primera/color';
import type { DctlUiParam } from '@primera/dctl-wgsl';
import type {
  DctlNode,
  DisplayTransformNode,
  Lut3dNode,
  LutInterpolationMode,
  SourceNode,
} from '@primera/engine';
import { useRef } from 'react';
import { studioController } from '../engine/renderController.ts';
import { LUT_PRESETS, PRIMERA_PRESETS } from '../presets.ts';
import { useGradingStore } from '../store/gradingStore.ts';

function computeStep(param: { min: number; max: number; step: number }): number {
  if (param.step > 0) return param.step;
  const span = Math.abs(param.max - param.min);
  return span > 0 ? Number((span / 200).toPrecision(2)) : 0.001;
}

function decimalsForStep(step: number): number {
  if (step >= 1) return 0;
  if (step >= 0.1) return 1;
  if (step >= 0.01) return 2;
  if (step >= 0.001) return 3;
  return 4;
}

interface ParamControlProps {
  nodeId: string;
  param: DctlUiParam;
  value: number;
}

function ParamControl({ nodeId, param, value }: ParamControlProps) {
  const setNodeParam = useGradingStore((s) => s.setNodeParam);

  if (param.type === 'CHECK_BOX') {
    const checked = Math.trunc(value) !== 0;
    return (
      <div className="param-row param-row-check" title={param.tooltip}>
        <label className="param-check-label">
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) => setNodeParam(nodeId, param.name, e.target.checked ? 1 : 0)}
          />
          <span>{param.label}</span>
          {param.tooltip && <span className="tooltip-dot" title={param.tooltip}>?</span>}
        </label>
      </div>
    );
  }

  if (param.type === 'COMBO_BOX') {
    const idx = Math.trunc(value);
    return (
      <div className="param-row param-row-combo" title={param.tooltip}>
        <div className="param-header">
          <span className="param-label">
            {param.label}
            {param.tooltip && <span className="tooltip-dot" title={param.tooltip}>?</span>}
          </span>
        </div>
        <select
          className="select-input select-full"
          aria-label={param.label}
          value={idx}
          onChange={(e) => setNodeParam(nodeId, param.name, Number(e.target.value))}
        >
          {param.labels.map((lbl, i) => (
            <option key={`${param.name}_${i}`} value={i}>
              {lbl}
            </option>
          ))}
        </select>
      </div>
    );
  }

  if (param.type === 'VALUE_BOX') {
    return (
      <div className="param-row" title={param.tooltip}>
        <div className="param-header">
          <span
            className="param-label"
            onDoubleClick={() => setNodeParam(nodeId, param.name, param.default)}
          >
            {param.label}
          </span>
          <input
            type="number"
            className="param-num"
            value={Number.isFinite(value) ? value : param.default}
            step={0.01}
            onChange={(e) => {
              const n = Number(e.target.value);
              if (Number.isFinite(n)) setNodeParam(nodeId, param.name, n);
            }}
          />
        </div>
      </div>
    );
  }

  // SLIDER_FLOAT or SLIDER_INT
  const step = computeStep(param);
  const decimals = param.type === 'SLIDER_INT' ? 0 : decimalsForStep(step);
  const isModified = Math.abs(value - param.default) > step * 0.1;

  return (
    <div className="param-row" title={param.tooltip}>
      <div className="param-header">
        <span
          className={`param-label ${isModified ? 'is-modified' : ''}`}
          onDoubleClick={() => setNodeParam(nodeId, param.name, param.default)}
          title={
            param.tooltip
              ? `${param.tooltip}\n\n(Double-click to reset)`
              : 'Double-click to reset to default'
          }
        >
          {param.label}
          {param.tooltip && <span className="tooltip-dot">?</span>}
        </span>
        <input
          type="number"
          className="param-num"
          aria-label={`${param.label} value`}
          value={Number(value.toFixed(decimals))}
          min={param.min}
          max={param.max}
          step={step}
          onChange={(e) => {
            const n = Number(e.target.value);
            if (Number.isFinite(n)) {
              setNodeParam(
                nodeId,
                param.name,
                param.type === 'SLIDER_INT' ? Math.trunc(n) : n,
              );
            }
          }}
        />
      </div>
      <input
        type="range"
        className="param-slider"
        aria-label={param.label}
        min={param.min}
        max={param.max}
        step={step}
        value={value}
        onDoubleClick={() => setNodeParam(nodeId, param.name, param.default)}
        onChange={(e) => {
          const n = Number(e.target.value);
          setNodeParam(
            nodeId,
            param.name,
            param.type === 'SLIDER_INT' ? Math.trunc(n) : n,
          );
        }}
      />
    </div>
  );
}

export function InspectorPane() {
  const dctlInputRef = useRef<HTMLInputElement | null>(null);
  const cubeInputRef = useRef<HTMLInputElement | null>(null);

  const graph = useGradingStore((s) => s.graph);
  const selectedNodeId = useGradingStore((s) => s.selectedNodeId);
  const dctlSchemas = useGradingStore((s) => s.dctlSchemas);
  const lutMetaByNode = useGradingStore((s) => s.lutMetaByNode);
  const diagnosticsByNode = useGradingStore((s) => s.diagnosticsByNode);

  const setSelectedNodeId = useGradingStore((s) => s.setSelectedNodeId);
  const selectPrimeraPreset = useGradingStore((s) => s.selectPrimeraPreset);
  const selectLutPreset = useGradingStore((s) => s.selectLutPreset);
  const setLutIntensity = useGradingStore((s) => s.setLutIntensity);
  const setLutWorkingSpace = useGradingStore((s) => s.setLutWorkingSpace);
  const setLutInterpolation = useGradingStore((s) => s.setLutInterpolation);
  const resetLutNode = useGradingStore((s) => s.resetLutNode);
  const resetNodeParams = useGradingStore((s) => s.resetNodeParams);
  const toggleNodeBypass = useGradingStore((s) => s.toggleNodeBypass);
  const setDisplayTrcMode = useGradingStore((s) => s.setDisplayTrcMode);
  const setDevPanelOpen = useGradingStore((s) => s.setDevPanelOpen);

  const node = graph.nodes.find((n) => n.id === selectedNodeId) ?? graph.nodes[1]!;
  const schema = dctlSchemas[node.id];
  const lutMeta = lutMetaByNode[node.id];
  const diagnostics = diagnosticsByNode[node.id] ?? [];

  const isOutputOpenDrt =
    node.type === 'display_transform' && node.dctlId === 'opendrt';

  const visibleParams = (schema?.params ?? []).filter((p) => {
    // OpenDRT input gamut & transfer function are automatically locked to the scene-referred working space
    if (isOutputOpenDrt && (p.name === 'in_gamut' || p.name === 'in_oetf')) {
      return false;
    }
    return true;
  });

  return (
    <aside className="inspector-pane">
      <div className="inspector-node-tabs">
        <button
          className={`node-tab ${node.id === 'grade' ? 'is-active' : ''}`}
          onClick={() => setSelectedNodeId('grade')}
        >
          Grading DCTL
        </button>
        <button
          className={`node-tab ${node.id === 'lut' ? 'is-active' : ''}`}
          onClick={() => setSelectedNodeId('lut')}
        >
          3D LUT
        </button>
        <button
          className={`node-tab ${node.id === 'output' ? 'is-active' : ''}`}
          onClick={() => setSelectedNodeId('output')}
        >
          OpenDRT
        </button>
      </div>

      {node.type === 'dctl' && (
        <div className="preset-bar">
          <div className="preset-pills">
            {PRIMERA_PRESETS.map((preset) => (
              <button
                key={preset.id}
                className={`preset-pill ${node.dctlId === preset.id ? 'is-active' : ''}`}
                onClick={() => selectPrimeraPreset(preset.id)}
              >
                {preset.shortLabel}
              </button>
            ))}
          </div>
          <input
            ref={dctlInputRef}
            type="file"
            accept=".dctl"
            style={{ display: 'none' }}
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (file) await studioController.loadImageFile(file);
              e.target.value = '';
            }}
          />
          <button
            className="btn-mini"
            onClick={() => dctlInputRef.current?.click()}
            title="Load a custom Resolve .dctl file"
          >
            + .dctl
          </button>
        </div>
      )}

      {node.type === 'lut3d' && (
        <div className="preset-bar">
          <div className="preset-pills">
            {LUT_PRESETS.map((preset) => (
              <button
                key={preset.id}
                className={`preset-pill ${node.lutId === preset.id ? 'is-active' : ''}`}
                onClick={() => selectLutPreset(preset.id)}
              >
                {preset.shortLabel}
              </button>
            ))}
          </div>
          <input
            ref={cubeInputRef}
            type="file"
            accept=".cube"
            style={{ display: 'none' }}
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (file) await studioController.loadImageFile(file);
              e.target.value = '';
            }}
          />
          <button
            className="btn-mini"
            onClick={() => cubeInputRef.current?.click()}
            title="Load a 1D or 3D .cube LUT file"
          >
            + .cube
          </button>
        </div>
      )}

      <div className="inspector-header">
        <div>
          <h2 className="inspector-title">{node.label}</h2>
          <div className="inspector-subtitle">
            {node.type === 'source' && `Input Transform: ${(node as SourceNode).idt}`}
            {node.type === 'dctl' &&
              `Working Space: ${(node as DctlNode).workingSpace.toUpperCase()} (auto-framed)`}
            {node.type === 'lut3d' &&
              `Space: ${WORKING_SPACES[(node as Lut3dNode).workingSpace].label}`}
            {node.type === 'display_transform' &&
              `Input Sync: ${graph.workingSpace === 'acescg' ? 'ACEScg Linear' : 'DWG Linear'} (locked)`}
          </div>
        </div>

        {(node.type === 'dctl' || node.type === 'lut3d' || node.type === 'display_transform') && (
          <div className="inspector-actions">
            {(node.type === 'dctl' || node.type === 'display_transform') && (
              <button
                className="btn-mini"
                onClick={() => setDevPanelOpen(true)}
                title="Open DCTL Developer Workbench for this node"
              >
                Dev
              </button>
            )}
            <button
              className={`btn-mini ${node.bypass ? 'is-warn' : ''}`}
              onClick={() => toggleNodeBypass(node.id)}
            >
              {node.bypass ? 'Bypassed' : 'Bypass'}
            </button>
            <button
              className="btn-mini"
              onClick={() =>
                node.type === 'lut3d'
                  ? resetLutNode(node.id)
                  : resetNodeParams(node.id)
              }
            >
              Reset
            </button>
          </div>
        )}
      </div>

      {diagnostics.length > 0 && (
        <div className="diag-box">
          <div className="diag-title">
            {node.type === 'lut3d' ? '.cube LUT Diagnostics' : 'DCTL Compiler Diagnostics'}
          </div>
          {diagnostics.map((d, idx) => (
            <div key={idx} className={`diag-item diag-${d.severity}`}>
              L{d.line}:{d.column} — {d.message}
            </div>
          ))}
        </div>
      )}

      <div className="inspector-body">
        {node.type === 'lut3d' && (
          <>
            {node.cubeText && lutMeta ? (
              <div className="lut-meta-card">
                <div className="lut-meta-row">
                  <span className="lut-meta-label">LUT</span>
                  <span className="lut-meta-val" title={node.fileName ?? lutMeta.title}>
                    {lutMeta.title}
                  </span>
                </div>
                <div className="lut-meta-row">
                  <span className="lut-meta-label">Lattice</span>
                  <span className="lut-meta-val">
                    {lutMeta.kind === '3d'
                      ? `${lutMeta.size}×${lutMeta.size}×${lutMeta.size} 3D`
                      : `${lutMeta.size} 1D`}{' '}
                    · [{lutMeta.domainMin[0].toFixed(2)}..{lutMeta.domainMax[0].toFixed(2)}]
                  </span>
                </div>
              </div>
            ) : (
              <p className="inspector-empty">
                No `.cube` LUT loaded (pass-through). Pick a starter preset above,
                click <strong>+ .cube</strong>, or drag-and-drop any 1D/3D{' '}
                <code>.cube</code> file onto the viewport.
              </p>
            )}

            <div className="param-row">
              <div className="param-header">
                <span
                  className={`param-label ${Math.abs(node.intensity - 1) > 0.005 ? 'is-modified' : ''}`}
                  onDoubleClick={() => setLutIntensity(node.id, 1.0)}
                  title="Blend between bypass (0.0) and full LUT (1.0). Double-click to reset."
                >
                  LUT Intensity
                </span>
                <input
                  type="number"
                  className="param-num"
                  aria-label="LUT Intensity value"
                  value={Number(node.intensity.toFixed(2))}
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={(e) => {
                    const n = Number(e.target.value);
                    if (Number.isFinite(n)) setLutIntensity(node.id, n);
                  }}
                />
              </div>
              <input
                type="range"
                className="param-slider"
                aria-label="LUT Intensity"
                min={0}
                max={1}
                step={0.01}
                value={node.intensity}
                onDoubleClick={() => setLutIntensity(node.id, 1.0)}
                onChange={(e) => setLutIntensity(node.id, Number(e.target.value))}
              />
            </div>

            <div className="param-row param-row-combo">
              <div className="param-header">
                <span className="param-label">
                  LUT Working Space
                  <span
                    className="tooltip-dot"
                    title="Scene-referred color space the LUT expects. Exact analytical transforms are inserted automatically at the node boundary."
                  >
                    ?
                  </span>
                </span>
              </div>
              <select
                className="select-input select-full"
                aria-label="LUT Working Space"
                value={node.workingSpace}
                onChange={(e) =>
                  setLutWorkingSpace(node.id, e.target.value as WorkingSpaceId)
                }
              >
                {Object.values(WORKING_SPACES).map((ws) => (
                  <option key={ws.id} value={ws.id}>
                    {ws.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="param-row param-row-combo">
              <div className="param-header">
                <span className="param-label">
                  3D Interpolation
                  <span
                    className="tooltip-dot"
                    title="Tetrahedral (6-tetrahedra) preserves neutral greys and avoids trilinear chroma bleed; matches DaVinci Resolve & OCIO."
                  >
                    ?
                  </span>
                </span>
              </div>
              <select
                className="select-input select-full"
                aria-label="LUT Interpolation Mode"
                value={node.interpolation}
                onChange={(e) =>
                  setLutInterpolation(node.id, e.target.value as LutInterpolationMode)
                }
              >
                <option value="tetrahedral">Tetrahedral (Resolve / OCIO)</option>
                <option value="trilinear">Trilinear</option>
              </select>
            </div>
          </>
        )}

        {isOutputOpenDrt && (
          <div className="param-row param-row-combo">
            <div className="param-header">
              <span className="param-label">
                Viewport & Export TRC
                <span
                  className="tooltip-dot"
                  title="ColorSync Accurate remaps OpenDRT pure 2.2/2.4 power output into exact IEC piece-wise sRGB TRC so macOS browsers, Preview, and WebGPU canvas match physical light with zero shadow lift."
                >
                  ?
                </span>
              </span>
            </div>
            <select
              className="select-input select-full"
              value={(node as DisplayTransformNode).trcMode}
              onChange={(e) =>
                setDisplayTrcMode(e.target.value as DisplayTrcMode)
              }
            >
              <option value="colorsync_srgb">
                ColorSync Accurate (Piece-wise sRGB TRC)
              </option>
              <option value="direct_opendrt">
                Direct OpenDRT EOTF (Pass-Through)
              </option>
            </select>
          </div>
        )}

        {(node.type === 'dctl' || node.type === 'display_transform') &&
          visibleParams.map((param) => {
            const val =
              node.params[param.name] !== undefined
                ? node.params[param.name]!
                : param.default;
            return (
              <ParamControl
                key={`${node.id}:${param.name}`}
                nodeId={node.id}
                param={param}
                value={val}
              />
            );
          })}

        {node.type === 'source' && (
          <p className="inspector-empty">
            Configure the Input Device Transform (IDT) and scene-referred timeline
            working space in the top bar. Drop any 8/16-bit PNG, 16-bit/32-bit
            float TIFF, or 16f/32f OpenEXR onto the viewport to ingest without 8-bit crushing.
          </p>
        )}
      </div>
    </aside>
  );
}
