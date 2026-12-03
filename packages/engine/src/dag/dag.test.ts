import { describe, expect, it } from 'vitest';
import { Rgba32FloatTexturePool } from '../gpu/texturePool.ts';
import { DEFAULT_CIE_GAMUTS, encodeCieGamutMask } from '../scopes/gpuScopes.ts';
import { topologicalSortGraph, type GraphDocument } from './types.ts';

describe('@primera/engine DAG & Texture Pool', () => {
  it('topologically sorts Source -> DCTL -> DisplayTransform deterministically', () => {
    const doc: GraphDocument = {
      version: 1,
      workingSpace: 'acescg',
      nodes: [
        {
          id: 'out',
          type: 'display_transform',
          drtKind: 'dctl',
          label: 'OpenDRT',
          dctlId: 'opendrt',
          source: '',
          bypass: false,
          params: {},
          trcMode: 'colorsync_srgb',
        },
        {
          id: 'grade',
          type: 'dctl',
          label: 'Primera',
          dctlId: 'primera',
          source: '',
          workingSpace: 'acescct',
          bypass: false,
          params: {},
        },
        {
          id: 'src',
          type: 'source',
          label: 'Still Source',
          idt: 'srgb_texture',
        },
      ],
      edges: [
        { id: 'e1', source: 'src', target: 'grade' },
        { id: 'e2', source: 'grade', target: 'out' },
      ],
    };

    const ordered = topologicalSortGraph(doc);
    expect(ordered.map((n) => n.id)).toEqual(['src', 'grade', 'out']);
  });

  it('rejects cyclic DAGs', () => {
    const doc: GraphDocument = {
      version: 1,
      workingSpace: 'acescg',
      nodes: [
        { id: 'a', type: 'source', label: 'A', idt: 'srgb_texture' },
        { id: 'b', type: 'source', label: 'B', idt: 'srgb_texture' },
      ],
      edges: [
        { id: 'e1', source: 'a', target: 'b' },
        { id: 'e2', source: 'b', target: 'a' },
      ],
    };
    expect(() => topologicalSortGraph(doc)).toThrow(/Cycle/);
  });

  it('recycles reference-counted textures immediately and destroys pruned dimensions', () => {
    let destroyedCount = 0;
    const mockFactory = () => ({
      texture: {
        destroy: () => {
          destroyedCount++;
        },
      } as unknown as GPUTexture,
      view: {} as unknown as GPUTextureView,
    });

    const pool = new Rgba32FloatTexturePool(
      {} as GPUDevice,
      mockFactory,
    );

    const t1 = pool.acquire(3840, 2160, 0x10);
    pool.retain(t1);
    pool.release(t1);
    expect(pool.getStats()).toEqual({
      totalAllocated: 1,
      liveCheckedOut: 1,
      availableInPool: 0,
      recycleHits: 0,
    });

    pool.release(t1);
    expect(pool.getStats().availableInPool).toBe(1);

    // Acquiring the same size+usage recycles t1 without new GPU allocation
    const t2 = pool.acquire(3840, 2160, 0x10);
    expect(t2.id).toBe(t1.id);
    expect(pool.getStats().totalAllocated).toBe(1);
    expect(pool.getStats().recycleHits).toBe(1);

    pool.release(t2);
    pool.pruneOtherDimensions(1920, 1080);
    expect(destroyedCount).toBe(1);
    expect(pool.getStats().availableInPool).toBe(0);
  });

  it('encodes CIE 1931 gamut overlay bitmask for all 6 working/delivery spaces', () => {
    expect(encodeCieGamutMask(DEFAULT_CIE_GAMUTS)).toBe(0b010111); // rec709 + p3 + rec2020 + ap1
    expect(
      encodeCieGamutMask({
        rec709: true,
        p3: true,
        rec2020: true,
        dwg: true,
        ap1: true,
        ap0: true,
      }),
    ).toBe(0b111111);
    expect(
      encodeCieGamutMask({
        rec709: false,
        p3: false,
        rec2020: false,
        dwg: false,
        ap1: false,
        ap0: false,
      }),
    ).toBe(0);
  });
});
