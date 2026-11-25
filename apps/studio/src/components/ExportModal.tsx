import { useState } from 'react';
import {
  studioController,
  type ExportStillOptions,
} from '../engine/renderController.ts';
import { useGradingStore } from '../store/gradingStore.ts';

interface ExportModalProps {
  open: boolean;
  onClose: () => void;
}

export function ExportModal({ open, onClose }: ExportModalProps) {
  const [format, setFormat] = useState<ExportStillOptions['format']>('png16');
  const [colorSpace, setColorSpace] =
    useState<ExportStillOptions['colorSpace']>('display');
  const [compressTiff, setCompressTiff] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [status, setStatus] = useState<string | null>(null);

  const imageMeta = useGradingStore((s) => s.imageMeta);
  const renderStats = useGradingStore((s) => s.renderStats);

  if (!open) return null;

  const isSceneReferred = colorSpace !== 'display';

  const handleExport = async () => {
    setExporting(true);
    setStatus(null);
    try {
      const effectiveFormat = isSceneReferred ? 'tiff32f' : format;
      const res = await studioController.exportStill({
        format: effectiveFormat,
        colorSpace,
        compressTiff,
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

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3>Export Full-Resolution Still</h3>
          <button className="btn-mini" onClick={onClose}>
            ✕
          </button>
        </div>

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
                if (next !== 'display') setFormat('tiff32f');
              }}
            >
              <option value="display">
                Display-Referred (Post-OpenDRT ·{' '}
                {renderStats.exportProfile === 'display-p3' ? 'Display P3' : 'sRGB'})
              </option>
              <option value="acescg">
                Scene-Referred Linear ACEScg (Pre-OpenDRT, 32f TIFF)
              </option>
              <option value="aces2065_1">
                Scene-Referred Linear ACES2065-1 AP0 (Pre-OpenDRT, 32f TIFF)
              </option>
            </select>
          </label>

          <label className="export-field">
            <span>File Format</span>
            <select
              className="select-input select-full"
              value={isSceneReferred ? 'tiff32f' : format}
              disabled={isSceneReferred}
              onChange={(e) =>
                setFormat(e.target.value as ExportStillOptions['format'])
              }
            >
              <option value="png16">16-bit PNG (with sRGB / Display P3 cICP)</option>
              <option value="tiff16">16-bit Integer TIFF</option>
              <option value="tiff32f">32-bit IEEE Float TIFF (unclamped)</option>
            </select>
          </label>

          {(format !== 'png16' || isSceneReferred) && (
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

        <div className="modal-footer">
          <button className="btn btn-secondary" onClick={onClose}>
            Close
          </button>
          <button
            className="btn btn-primary"
            disabled={exporting}
            onClick={handleExport}
          >
            {exporting ? 'Exporting…' : 'Export Still'}
          </button>
        </div>
      </div>
    </div>
  );
}
