import {
  getPrimeraTfIndex,
  type DisplayTrcMode,
  type IdtId,
  type WorkingSpaceId,
} from '@primera/color';
import type { DctlDiagnostic, DctlUiSchema } from '@primera/dctl-wgsl';
import type {
  DctlNode,
  DisplayTransformNode,
  GraphDocument,
  PixelProbeResult,
  ScopeMode,
  SourceNode,
} from '@primera/engine';
import { create } from 'zustand';
import {
  OPENDRT_PRESET,
  PRIMERA_PRESETS,
  type PrimeraPresetId,
} from '../presets.ts';

export interface LoadedImageMeta {
  width: number;
  height: number;
  format: 'png' | 'tiff';
  bitDepth: 8 | 16 | 32;
  isFloat: boolean;
  fileName: string;
  colorProfileHint?: 'srgb' | 'display-p3';
}

export interface ViewportState {
  zoom: number;
  panX: number;
  panY: number;
  splitEnabled: boolean;
  splitPosition: number;
  dither: boolean;
}

export interface RenderStats {
  lastDispatchedPasses: number;
  lastFrameMs: number;
  poolAllocated: number;
  poolRecycled: number;
  canvasColorSpace: PredefinedColorSpace;
  exportProfile: 'srgb' | 'display-p3' | 'none';
}

export interface GradingStoreState {
  graph: GraphDocument;
  selectedNodeId: string;
  dctlSchemas: Record<string, DctlUiSchema>;
  diagnosticsByNode: Record<string, DctlDiagnostic[]>;
  imageMeta: LoadedImageMeta | null;
  gpuStatus: 'initializing' | 'ready' | 'unsupported' | 'error';
  gpuError: string | null;
  supportsFloat32Filterable: boolean;
  viewport: ViewportState;
  scopeMode: ScopeMode;
  scopeGain: number;
  pixelProbe: PixelProbeResult | null;
  renderStats: RenderStats;
  /** Incrementing counter bumped whenever GPU render must re-run */
  renderRevision: number;

  // Actions
  setSelectedNodeId: (id: string) => void;
  setSourceIdt: (idt: IdtId) => void;
  setWorkingSpace: (space: 'acescg' | 'dwg_linear') => void;
  setNodeParam: (nodeId: string, paramName: string, value: number) => void;
  setNodeParamsBatch: (nodeId: string, params: Record<string, number>) => void;
  resetNodeParams: (nodeId: string) => void;
  toggleNodeBypass: (nodeId: string) => void;
  setDisplayTrcMode: (mode: DisplayTrcMode) => void;
  selectPrimeraPreset: (presetId: PrimeraPresetId) => void;
  loadCustomDctl: (name: string, source: string) => void;
  setViewport: (partial: Partial<ViewportState>) => void;
  resetViewport: () => void;
  setScopeMode: (mode: ScopeMode) => void;
  setScopeGain: (gain: number) => void;
  setPixelProbe: (probe: PixelProbeResult | null) => void;

  // Engine internal status updaters (do not bump renderRevision)
  _setGpuStatus: (
    status: GradingStoreState['gpuStatus'],
    error?: string | null,
    supportsFloat32Filterable?: boolean,
  ) => void;
  _setImageMeta: (meta: LoadedImageMeta) => void;
  _setNodeSchema: (nodeId: string, schema: DctlUiSchema) => void;
  _setDiagnostics: (byNode: Record<string, DctlDiagnostic[]>) => void;
  _setRenderStats: (stats: RenderStats) => void;
}

function createInitialGraph(): GraphDocument {
  const primera = PRIMERA_PRESETS[0]!;
  const sourceNode: SourceNode = {
    id: 'source',
    type: 'source',
    label: 'Still Source',
    idt: 'acescg',
  };
  const gradeNode: DctlNode = {
    id: 'grade',
    type: 'dctl',
    label: primera.label,
    dctlId: primera.id,
    source: primera.source,
    workingSpace: 'acescct',
    bypass: false,
    params: { ...primera.defaultParamsAcescct },
  };
  const outputNode: DisplayTransformNode = {
    id: 'output',
    type: 'display_transform',
    drtKind: 'dctl',
    label: OPENDRT_PRESET.label,
    dctlId: OPENDRT_PRESET.id,
    source: OPENDRT_PRESET.source,
    bypass: false,
    params: { ...OPENDRT_PRESET.defaultParams },
    trcMode: 'colorsync_srgb',
  };

  return {
    version: 1,
    workingSpace: 'acescg',
    nodes: [sourceNode, gradeNode, outputNode],
    edges: [
      { id: 'e-source-grade', source: 'source', target: 'grade' },
      { id: 'e-grade-output', source: 'grade', target: 'output' },
    ],
  };
}

export const useGradingStore = create<GradingStoreState>((set) => ({
  graph: createInitialGraph(),
  selectedNodeId: 'grade',
  dctlSchemas: {},
  diagnosticsByNode: {},
  imageMeta: null,
  gpuStatus: 'initializing',
  gpuError: null,
  supportsFloat32Filterable: false,
  viewport: {
    zoom: 1,
    panX: 0,
    panY: 0,
    splitEnabled: false,
    splitPosition: 0.5,
    dither: true,
  },
  scopeMode: 'parade',
  scopeGain: 1.0,
  pixelProbe: null,
  renderStats: {
    lastDispatchedPasses: 0,
    lastFrameMs: 0,
    poolAllocated: 0,
    poolRecycled: 0,
    canvasColorSpace: 'srgb',
    exportProfile: 'srgb',
  },
  renderRevision: 0,

  setSelectedNodeId: (id) => set({ selectedNodeId: id }),

  setSourceIdt: (idt) =>
    set((s) => ({
      graph: {
        ...s.graph,
        nodes: s.graph.nodes.map((n) =>
          n.type === 'source' ? { ...n, idt } : n,
        ),
      },
      renderRevision: s.renderRevision + 1,
    })),

  setWorkingSpace: (workingSpace) =>
    set((s) => {
      const logSpace: WorkingSpaceId =
        workingSpace === 'acescg' ? 'acescct' : 'dwg_intermediate';
      const tfIdx = getPrimeraTfIndex(logSpace);
      return {
        graph: {
          ...s.graph,
          workingSpace,
          nodes: s.graph.nodes.map((n) => {
            if (n.type !== 'dctl') return n;
            const nextParams = { ...n.params };
            if ('p_tf' in nextParams || n.dctlId === 'primera' || n.dctlId === 'primera_split') {
              nextParams['p_tf'] = tfIdx;
            }
            return { ...n, workingSpace: logSpace, params: nextParams };
          }),
        },
        renderRevision: s.renderRevision + 1,
      };
    }),

  setNodeParam: (nodeId, paramName, value) =>
    set((s) => ({
      graph: {
        ...s.graph,
        nodes: s.graph.nodes.map((n) =>
          n.id === nodeId && (n.type === 'dctl' || n.type === 'display_transform')
            ? { ...n, params: { ...n.params, [paramName]: value } }
            : n,
        ),
      },
      renderRevision: s.renderRevision + 1,
    })),

  setNodeParamsBatch: (nodeId, params) =>
    set((s) => ({
      graph: {
        ...s.graph,
        nodes: s.graph.nodes.map((n) =>
          n.id === nodeId && (n.type === 'dctl' || n.type === 'display_transform')
            ? { ...n, params: { ...n.params, ...params } }
            : n,
        ),
      },
      renderRevision: s.renderRevision + 1,
    })),

  resetNodeParams: (nodeId) =>
    set((s) => {
      const schema = s.dctlSchemas[nodeId];
      const defaults: Record<string, number> = {};
      if (schema) {
        for (const p of schema.params) {
          defaults[p.name] = p.default;
        }
      }
      const node = s.graph.nodes.find((n) => n.id === nodeId);
      if (node?.type === 'display_transform' && node.dctlId === 'opendrt') {
        Object.assign(defaults, OPENDRT_PRESET.defaultParams);
      } else if (node?.type === 'dctl') {
        const preset = PRIMERA_PRESETS.find((p) => p.id === node.dctlId);
        if (preset) {
          const overrides =
            s.graph.workingSpace === 'acescg'
              ? preset.defaultParamsAcescct
              : preset.defaultParamsDi;
          Object.assign(defaults, overrides);
        }
      }
      return {
        graph: {
          ...s.graph,
          nodes: s.graph.nodes.map((n) =>
            n.id === nodeId && (n.type === 'dctl' || n.type === 'display_transform')
              ? { ...n, params: defaults }
              : n,
          ),
        },
        renderRevision: s.renderRevision + 1,
      };
    }),

  toggleNodeBypass: (nodeId) =>
    set((s) => ({
      graph: {
        ...s.graph,
        nodes: s.graph.nodes.map((n) =>
          n.id === nodeId && (n.type === 'dctl' || n.type === 'display_transform')
            ? { ...n, bypass: !n.bypass }
            : n,
        ),
      },
      renderRevision: s.renderRevision + 1,
    })),

  setDisplayTrcMode: (trcMode) =>
    set((s) => ({
      graph: {
        ...s.graph,
        nodes: s.graph.nodes.map((n) =>
          n.type === 'display_transform' ? { ...n, trcMode } : n,
        ),
      },
      renderRevision: s.renderRevision + 1,
    })),

  selectPrimeraPreset: (presetId) =>
    set((s) => {
      const preset = PRIMERA_PRESETS.find((p) => p.id === presetId);
      if (!preset) return s;
      const logSpace: WorkingSpaceId =
        s.graph.workingSpace === 'acescg' ? 'acescct' : 'dwg_intermediate';
      const presetParams =
        s.graph.workingSpace === 'acescg'
          ? { ...preset.defaultParamsAcescct }
          : { ...preset.defaultParamsDi };
      return {
        selectedNodeId: 'grade',
        graph: {
          ...s.graph,
          nodes: s.graph.nodes.map((n) =>
            n.id === 'grade' && n.type === 'dctl'
              ? {
                  ...n,
                  label: preset.label,
                  dctlId: preset.id,
                  source: preset.source,
                  workingSpace: logSpace,
                  bypass: false,
                  params: presetParams,
                }
              : n,
          ),
        },
        renderRevision: s.renderRevision + 1,
      };
    }),

  loadCustomDctl: (name, source) =>
    set((s) => {
      const logSpace: WorkingSpaceId =
        s.graph.workingSpace === 'acescg' ? 'acescct' : 'dwg_intermediate';
      return {
        selectedNodeId: 'grade',
        graph: {
          ...s.graph,
          nodes: s.graph.nodes.map((n) =>
            n.id === 'grade' && n.type === 'dctl'
              ? {
                  ...n,
                  label: name.replace(/\.dctl$/i, ''),
                  dctlId: `custom:${name}`,
                  source,
                  workingSpace: logSpace,
                  bypass: false,
                  params: {},
                }
              : n,
          ),
        },
        renderRevision: s.renderRevision + 1,
      };
    }),

  setViewport: (partial) =>
    set((s) => ({
      viewport: { ...s.viewport, ...partial },
      renderRevision: s.renderRevision + 1,
    })),

  resetViewport: () =>
    set((s) => ({
      viewport: { ...s.viewport, zoom: 1, panX: 0, panY: 0 },
      renderRevision: s.renderRevision + 1,
    })),

  setScopeMode: (scopeMode) =>
    set((s) => ({ scopeMode, renderRevision: s.renderRevision + 1 })),

  setScopeGain: (scopeGain) =>
    set((s) => ({ scopeGain, renderRevision: s.renderRevision + 1 })),

  setPixelProbe: (pixelProbe) => set({ pixelProbe }),

  _setGpuStatus: (gpuStatus, gpuError = null, supportsFloat32Filterable) =>
    set((s) => ({
      gpuStatus,
      gpuError,
      supportsFloat32Filterable:
        supportsFloat32Filterable ?? s.supportsFloat32Filterable,
    })),

  _setImageMeta: (imageMeta) => set({ imageMeta }),

  _setNodeSchema: (nodeId, schema) =>
    set((s) => ({
      dctlSchemas: { ...s.dctlSchemas, [nodeId]: schema },
    })),

  _setDiagnostics: (diagnosticsByNode) => set({ diagnosticsByNode }),

  _setRenderStats: (renderStats) => set({ renderStats }),
}));
