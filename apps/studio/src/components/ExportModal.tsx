import { WORKING_SPACES, type WorkingSpaceId } from '@primera/color';
import { useEffect, useState } from 'react';
import {
  studioController,
  type ExportStillOptions,
} from '../engine/renderController.ts';
import { useGradingStore } from '../store/gradingStore.ts';

interface ExportModalProps {
  open: boolean;
  onClose: () => void;
}

type ExportTab = 'still' | 'cube';

export function ExportModal({ open, onClose }: ExportModalProps) {
  const imageMeta = useGradingStore((s) => s.imageMeta);
  const renderStats = useGradingStore((s) => s.renderStats);
  const graph = useGradingStore((s) => s.graph);

  const defaultLogSpace: WorkingSpaceId =
    graph.workingSpace === 'acescg' ? 'acescct' : 'dwg_intermediate';

  const [tab, setTab] = useState<ExportTab>('still');
  // Still export state
  const [format, setFormat] = useState<ExportStillOptions['format']>('png16');
  const [colorSpace, setColorSpace] =
    useState<ExportStillOptions['colorSpace']>('display');
  const [compressTiff, setCompressTiff] = useState(false);
  const [exrCompression, setExrCompression] =
    useState<NonNullable<ExportStillOptions['exrCompression']>>('zip');

  // .cube LUT export state
  const [lutSize, setLutSize] = useState<17 | 33 | 65>(33);
  const [lutInputSpace, setLutInputSpace] = useState<WorkingSpaceId>(defaultLogSpace);
  const [includeDrt, setIncludeDrt] = useState(false);
  const [lutTitle, setLutTitle] = useState('');

  const [exporting, setExporting] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [warning, setWarning] = useState<string | null>(null);

  // Sync default LUT input space whenever modal opens or working space switches
  useEffect(() => {
    if (open) {
      setLutInputSpace(graph.workingSpace === 'acescg' ? 'acescct' : 'dwg_intermediate');
      setStatus(null);
      setWarning(null);
    }
  }, [open, graph.workingSpace]);

  if (!open) return null;

  const isSceneReferred = colorSpace !== 'display';
  const isExr = format === 'exr16f' || format === 'exr32f';
  const hasSpatialDctlActive = graph.nodes.some(
    (n) => n.type === 'dctl' && !n.bypass && n.dctlId === 'primera_skin',
  );

  const handleExportStill = async () => {
    setExporting(true);
    setStatus(null);
    setWarning(null);
    try {
      const effectiveFormat =
        isSceneReferred && (format === 'png16' || format === 'tiff16')
          ? 'exr16f'
          : format;
      const res = await studioController.exportStill({
        format: effectiveFormat,
        colorSpace,
        compressTiff,
        exrCompression,
      });
      setStatus(
        `Exported ${res.fileName} (${(res.bytes.byteLength / (1024 * 1024)).toFixed(2)} MB)`,
      );
    } catch (err) {
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  const handleExportCube = async () => {
    setExporting(true);
    setStatus(null);
    setWarning(null);
    try {
      const res = await studioController.exportCubeLut({
        size: lutSize,
        inputSpace: lutInputSpace,
        includeDisplayTransform: includeDrt,
        title: lutTitle || undefined,
      });
      const sizeStr =
        res.byteLength >= 1024 * 1024
          ? `${(res.byteLength / (1024 * 1024)).toFixed(2)} MB`
          : `${(res.byteLength / 1024).toFixed(1)} KB`;
      setStatus(`Exported ${res.fileName} (${res.size}³ · ${sizeStr})`);
      if (res.hasSpatialWarning) {
        setWarning(
          'Note: Spatial texture operations (e.g. PrimeraSkin blur) are evaluated per lattice point and cannot be captured as spatial filters in a 3D LUT.',
        );
      }
    } catch (err) {
      setStatus(err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3>Export Grade</h3>
          <button className="btn-mini" onClick={onClose}>
            ✕
          </button>
        </div>

        <div className="modal-tabs">
          <button
            className={`modal-tab ${tab === 'still' ? 'is-active' : ''}`}
            onClick={() => {
              setTab('still');
              setStatus(null);
              setWarning(null);
            }}
          >
            Still Image
          </button>
          <button
            className={`modal-tab ${tab === 'cube' ? 'is-active' : ''}`}
            onClick={() => {
              setTab('cube');
              setStatus(null);
              setWarning(null);
            }}
          >
            3D LUT (.cube)
          </button>
        </div>

        {tab === 'still' ? (
          <div className="modal-body">
            {imageMeta && (
              <div className="export-summary">
                Resolution: <strong>{imageMeta.width} × {imageMeta.height}</strong> ·
                GPU Readback from <code>rgba32float</code>
              </div>
            )}

            <label className="export-field">
              <span>Color Encoding</span>
              <select
                className="select-input select-full"
                value={colorSpace}
                onChange={(e) => {
                  const next = e.target.value as ExportStillOptions['colorSpace'];
                  setColorSpace(next);
                  if (next !== 'display' && (format === 'png16' || format === 'tiff16')) {
                    setFormat('exr16f');
                  } else if (next === 'display' && (format === 'exr16f' || format === 'exr32f')) {
                    setFormat('png16');
                  }
                }}
              >
                <option value="display">
                  Display-Referred (Post-OpenDRT ·{' '}
                  {renderStats.exportProfile === 'display-p3' ? 'Display P3' : 'sRGB'})
                </option>
                <option value="acescg">
                  Scene-Referred Linear ACEScg (Pre-OpenDRT)
                </option>
                <option value="aces2065_1">
                  Scene-Referred Linear ACES2065-1 AP0 (Pre-OpenDRT)
                </option>
              </select>
            </label>

            <label className="export-field">
              <span>File Format</span>
              <select
                className="select-input select-full"
                value={format}
                onChange={(e) =>
                  setFormat(e.target.value as ExportStillOptions['format'])
                }
              >
                {!isSceneReferred && (
                  <>
                    <option value="png16">16-bit PNG (with sRGB / Display P3 cICP)</option>
                    <option value="tiff16">16-bit Integer TIFF</option>
                  </>
                )}
                <option value="exr16f">
                  16-bit Half-Float OpenEXR (ACES / VFX Standard)
                </option>
                <option value="exr32f">
                  32-bit Float OpenEXR (Full Precision)
                </option>
                <option value="tiff32f">32-bit IEEE Float TIFF (unclamped)</option>
              </select>
            </label>

            {isExr && (
              <label className="export-field">
                <span>OpenEXR Compression</span>
                <select
                  className="select-input select-full"
                  value={exrCompression}
                  onChange={(e) =>
                    setExrCompression(
                      e.target.value as NonNullable<ExportStillOptions['exrCompression']>,
                    )
                  }
                >
                  <option value="zip">ZIP (16-scanline Lossless · Recommended)</option>
                  <option value="zips">ZIPS (Single-scanline Lossless)</option>
                  <option value="none">Uncompressed (SMPTE ST 2065-4 ACES)</option>
                </select>
              </label>
            )}

            {(format === 'tiff16' || format === 'tiff32f') && (
              <label className="export-check">
                <input
                  type="checkbox"
                  checked={compressTiff}
                  onChange={(e) => setCompressTiff(e.target.checked)}
                />
                <span>Deflate (ZIP) lossless TIFF compression</span>
              </label>
            )}

            {status && <div className="export-status">{status}</div>}
          </div>
        ) : (
          <div className="modal-body">
            <div className="export-summary">
              Evaluates a <strong>{lutSize}×{lutSize}×{lutSize}</strong> identity lattice
              through the live <code>rgba32float</code> WebGPU pipeline into a DaVinci
              Resolve / Adobe <code>.cube</code> file.
            </div>

            <label className="export-field">
              <span>LUT Scope</span>
              <select
                className="select-input select-full"
                aria-label="LUT Export Scope"
                value={includeDrt ? 'show' : 'look'}
                onChange={(e) => setIncludeDrt(e.target.value === 'show')}
              >
                <option value="look">
                  Creative Look LUT (Pre-DRT: {WORKING_SPACES[lutInputSpace].id.toUpperCase()} →{' '}
                  {WORKING_SPACES[lutInputSpace].id.toUpperCase()})
                </option>
                <option value="show">
                  Display / Show LUT (Includes OpenDRT ·{' '}
                  {renderStats.exportProfile === 'display-p3' ? 'Display P3' : 'sRGB'})
                </option>
              </select>
            </label>

            <label className="export-field">
              <span>LUT Input Space (Domain [0..1])</span>
              <select
                className="select-input select-full"
                aria-label="LUT Export Input Space"
                value={lutInputSpace}
                onChange={(e) => setLutInputSpace(e.target.value as WorkingSpaceId)}
              >
                <option value="acescct">ACEScct (Log AP1) — Recommended for ACES</option>
                <option value="dwg_intermediate">
                  DaVinci Intermediate (Log) — Recommended for DWG
                </option>
                <option value="acescg">ACEScg (Linear AP1)</option>
                <option value="dwg_linear">DaVinci Wide Gamut (Linear)</option>
                <option value="aces2065_1">ACES2065-1 (Linear AP0)</option>
              </select>
            </label>

            <label className="export-field">
              <span>Cube Size</span>
              <select
                className="select-input select-full"
                aria-label="LUT Cube Size"
                value={lutSize}
                onChange={(e) => setLutSize(Number(e.target.value) as 17 | 33 | 65)}
              >
                <option value={17}>17 × 17 × 17 (4,913 pts · Lightweight)</option>
                <option value={33}>33 × 33 × 33 (35,937 pts · Industry Standard)</option>
                <option value={65}>65 × 65 × 65 (274,625 pts · Mastering)</option>
              </select>
            </label>

            <label className="export-field">
              <span>LUT Title (Optional)</span>
              <input
                type="text"
                className="select-input select-full"
                aria-label="LUT Title"
                placeholder="Primera Web Look"
                value={lutTitle}
                onChange={(e) => setLutTitle(e.target.value)}
              />
            </label>

            {hasSpatialDctlActive && (
              <div className="export-warn">
                Active node <strong>PrimeraSkin</strong> uses spatial texture sampling;
                3D LUTs capture point-wise color transforms only.
              </div>
            )}

            {warning && <div className="export-warn">{warning}</div>}
            {status && <div className="export-status">{status}</div>}
          </div>
        )}

        <div className="modal-footer">
          <button className="btn btn-secondary" onClick={onClose}>
            Close
          </button>
          <button
            className="btn btn-primary"
            disabled={exporting}
            onClick={tab === 'still' ? handleExportStill : handleExportCube}
          >
            {exporting
              ? tab === 'still'
                ? 'Exporting…'
                : 'Baking LUT…'
              : tab === 'still'
                ? 'Export Still'
                : 'Export .cube LUT'}
          </button>
        </div>
      </div>
    </div>
  );
}
