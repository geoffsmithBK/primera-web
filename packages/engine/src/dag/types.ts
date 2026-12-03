import type { DisplayTrcMode, IdtId, WorkingSpaceId } from '@primera/color';

export interface SourceNode {
  id: string;
  type: 'source';
  label: string;
  idt: IdtId;
}

export interface DctlNode {
  id: string;
  type: 'dctl';
  label: string;
  dctlId: string;
  source: string;
  /** Expected scene-referred working space at this node boundary (e.g. 'acescct') */
  workingSpace: WorkingSpaceId;
  bypass: boolean;
  params: Record<string, number>;
}

export type LutInterpolationMode = 'tetrahedral' | 'trilinear';

export interface Lut3dNode {
  id: string;
  type: 'lut3d';
  label: string;
  /** Preset ID or custom identifier (e.g. 'none', 'kodak_2383', 'custom:ShowLUT.cube') */
  lutId: string;
  /** Raw `.cube` LUT file text; null = pass-through */
  cubeText: string | null;
  /** Original filename for display */
  fileName: string | null;
  /** Expected scene-referred working space for LUT framing (e.g. 'acescct' or 'dwg_intermediate') */
  workingSpace: WorkingSpaceId;
  /** Blend factor 0..1 (1 = full LUT) */
  intensity: number;
  /** Tetrahedral (Resolve-grade default) vs Trilinear */
  interpolation: LutInterpolationMode;
  bypass: boolean;
}

/**
 * Pluggable Picture Formation / Display Transform stage.
 * - `drtKind: 'dctl'` runs compiled DCTL DRTs (OpenDRT.dctl default, 2499_DRT, etc.)
 * - `drtKind: 'builtin'` reserves a first-class slot for native WGSL DRTs (e.g. canonical ACES 2.0 CAM DRT in Phase 2)
 */
export interface DisplayTransformNode {
  id: string;
  type: 'display_transform';
  drtKind: 'dctl' | 'builtin';
  label: string;
  dctlId: string;
  source: string;
  bypass: boolean;
  params: Record<string, number>;
  trcMode: DisplayTrcMode;
}

export type GraphNode = SourceNode | DctlNode | Lut3dNode | DisplayTransformNode;

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
}

export interface GraphDocument {
  version: 1;
  /** Primary linear scene-referred timeline working space */
  workingSpace: 'acescg' | 'dwg_linear';
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/**
 * Deterministic topological ordering of a DAG document (Kahn's algorithm).
 */
export function topologicalSortGraph(doc: GraphDocument): GraphNode[] {
  const nodeMap = new Map<string, GraphNode>();
  const inDegree = new Map<string, number>();
  const outgoing = new Map<string, string[]>();

  for (const n of doc.nodes) {
    nodeMap.set(n.id, n);
    inDegree.set(n.id, 0);
    outgoing.set(n.id, []);
  }

  for (const e of doc.edges) {
    if (!nodeMap.has(e.source) || !nodeMap.has(e.target)) continue;
    outgoing.get(e.source)!.push(e.target);
    inDegree.set(e.target, (inDegree.get(e.target) ?? 0) + 1);
  }

  const queue: string[] = [];
  for (const n of doc.nodes) {
    if ((inDegree.get(n.id) ?? 0) === 0) {
      queue.push(n.id);
    }
  }

  const ordered: GraphNode[] = [];
  while (queue.length > 0) {
    const id = queue.shift()!;
    ordered.push(nodeMap.get(id)!);
    for (const next of outgoing.get(id) ?? []) {
      const deg = (inDegree.get(next) ?? 1) - 1;
      inDegree.set(next, deg);
      if (deg === 0) {
        queue.push(next);
      }
    }
  }

  if (ordered.length !== doc.nodes.length) {
    throw new Error('Cycle detected in grading node graph');
  }
  return ordered;
}
