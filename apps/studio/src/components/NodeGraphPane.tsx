import {
  Background,
  Handle,
  Position,
  ReactFlow,
  useReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { useEffect, useMemo, useRef } from 'react';
import { useGradingStore } from '../store/gradingStore.ts';

function AutoFitOnResize({ containerRef }: { containerRef: React.RefObject<HTMLDivElement | null> }) {
  const { fitView } = useReactFlow();
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      fitView({ padding: 0.28, duration: 0 });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [containerRef, fitView]);
  return null;
}

interface FlowNodeData extends Record<string, unknown> {
  indexLabel: string;
  title: string;
  badge: string;
  bypassed: boolean;
  selected: boolean;
  hasError: boolean;
  kind: 'source' | 'dctl' | 'lut3d' | 'display_transform';
}

function GradingFlowNode({ data }: NodeProps<Node<FlowNodeData>>) {
  return (
    <div
      className={[
        'rf-grade-node',
        `rf-kind-${data.kind}`,
        data.selected ? 'is-selected' : '',
        data.bypassed ? 'is-bypassed' : '',
        data.hasError ? 'is-error' : '',
      ].join(' ')}
    >
      {data.kind !== 'source' && (
        <Handle type="target" position={Position.Left} className="rf-handle" />
      )}
      <div className="rf-node-top">
        <span className="rf-node-idx">{data.indexLabel}</span>
        <span className="rf-node-badge">{data.badge}</span>
      </div>
      <div className="rf-node-title">{data.title}</div>
      {data.bypassed && <div className="rf-bypass-tag">BYPASSED</div>}
      {data.kind !== 'display_transform' && (
        <Handle type="source" position={Position.Right} className="rf-handle" />
      )}
    </div>
  );
}

const NODE_TYPES = { gradingNode: GradingFlowNode };

export function NodeGraphPane() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const graph = useGradingStore((s) => s.graph);
  const selectedNodeId = useGradingStore((s) => s.selectedNodeId);
  const diagnosticsByNode = useGradingStore((s) => s.diagnosticsByNode);
  const lutMetaByNode = useGradingStore((s) => s.lutMetaByNode);
  const setSelectedNodeId = useGradingStore((s) => s.setSelectedNodeId);
  const toggleNodeBypass = useGradingStore((s) => s.toggleNodeBypass);

  const flowNodes = useMemo<Node<FlowNodeData>[]>(() => {
    return graph.nodes.map((n, idx) => {
      let badge = '';
      if (n.type === 'source') {
        badge = `${n.idt} → ${graph.workingSpace === 'acescg' ? 'ACEScg' : 'DWG'}`;
      } else if (n.type === 'dctl') {
        badge = n.workingSpace === 'acescct' ? 'ACEScct' : 'DI Log';
      } else if (n.type === 'lut3d') {
        const meta = lutMetaByNode[n.id];
        if (!n.cubeText) {
          badge = 'Pass-Through';
        } else if (meta) {
          badge = `${meta.kind === '3d' ? `${meta.size}³` : `${meta.size} 1D`} · ${Math.round(n.intensity * 100)}%`;
        } else {
          badge = '3D LUT';
        }
      } else {
        badge = 'DRT · Picture Form';
      }

      const errs = diagnosticsByNode[n.id]?.some((d) => d.severity === 'error') ?? false;

      return {
        id: n.id,
        type: 'gradingNode',
        position: { x: 20 + idx * 198, y: 42 },
        data: {
          indexLabel: `0${idx + 1}`,
          title: n.label,
          badge,
          bypassed: n.type !== 'source' ? n.bypass : false,
          selected: selectedNodeId === n.id,
          hasError: errs,
          kind: n.type,
        },
        draggable: false,
      };
    });
  }, [graph, selectedNodeId, diagnosticsByNode, lutMetaByNode]);

  const flowEdges = useMemo<Edge[]>(() => {
    return graph.edges.map((e) => ({
      id: e.id,
      source: e.source,
      target: e.target,
      animated: false,
      style: { stroke: '#6d7585', strokeWidth: 2 },
    }));
  }, [graph.edges]);

  return (
    <div className="node-graph-pane">
      <div className="dock-header">
        <span className="dock-title">NODE GRAPH · rgba32float DAG</span>
        <span className="dock-hint">
          Click node to inspect · Double-click to bypass
        </span>
      </div>
      <div ref={containerRef} className="node-graph-canvas">
        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          nodeTypes={NODE_TYPES}
          fitView
          fitViewOptions={{ padding: 0.28 }}
          panOnDrag={false}
          zoomOnScroll={false}
          zoomOnPinch={false}
          zoomOnDoubleClick={false}
          proOptions={{ hideAttribution: true }}
          onNodeClick={(_ev, node) => setSelectedNodeId(node.id)}
          onNodeDoubleClick={(_ev, node) => {
            if (node.id !== 'source') toggleNodeBypass(node.id);
          }}
        >
          <AutoFitOnResize containerRef={containerRef} />
          <Background color="#232730" gap={18} size={1} />
        </ReactFlow>
      </div>
    </div>
  );
}
