import { describe, expect, it } from 'vitest';
import {
  encodeCubeLut,
  evaluateCubeLutCpu,
  generateIdentityLatticeRgba,
  packCubeLutVec4,
  parseCubeLut,
} from './cube.ts';

describe('@primera/engine .cube LUT parser, writer & tetrahedral evaluator', () => {
  it('round-trips a 3D .cube LUT with identity lattice ordering (R fastest, G middle, B slowest)', () => {
    const size = 5;
    const lattice = generateIdentityLatticeRgba(size);
    expect(lattice.width).toBe(25);
    expect(lattice.height).toBe(5);

    const text = encodeCubeLut({
      title: 'Identity 5x5x5',
      size,
      data: lattice.data,
    });

    const parsed = parseCubeLut(text);
    expect(parsed.title).toBe('Identity 5x5x5');
    expect(parsed.kind).toBe('3d');
    expect(parsed.size).toBe(5);
    expect(parsed.domainMin).toEqual([0, 0, 0]);
    expect(parsed.domainMax).toEqual([1, 1, 1]);
    expect(parsed.data.length).toBe(5 * 5 * 5 * 3);

    // Every sample across all 6 tetrahedra of an identity LUT must return the exact input
    const samples: Array<[number, number, number]> = [
      [0.85, 0.52, 0.14], // fx >= fy >= fz
      [0.85, 0.14, 0.52], // fx >= fz > fy
      [0.52, 0.14, 0.85], // fz > fx >= fy
      [0.52, 0.85, 0.14], // fy > fx >= fz
      [0.14, 0.85, 0.52], // fy >= fz > fx
      [0.14, 0.52, 0.85], // fz > fy > fx
      [0.37, 0.37, 0.37], // exact neutral diagonal
      [0.0, 0.0, 0.0],
      [1.0, 1.0, 1.0],
    ];
    for (const s of samples) {
      const tet = evaluateCubeLutCpu(parsed, s, 'tetrahedral');
      const tri = evaluateCubeLutCpu(parsed, s, 'trilinear');
      for (let c = 0; c < 3; c++) {
        expect(tet[c]).toBeCloseTo(s[c]!, 5);
        expect(tri[c]).toBeCloseTo(s[c]!, 5);
      }
    }
  });

  it('preserves strict neutral diagonal under tetrahedral interpolation on asymmetric 2x2x2 cube', () => {
    // Only corner (1,0,0) has a strong red twist; neutral (0,0,0) and (1,1,1) are pure grey.
    // Tetrahedral interpolation along the neutral diagonal (t, t, t) MUST stay pure neutral [t, t, t],
    // whereas trilinear blends in the twisted (1,0,0) corner!
    const cube = `
      # Asymmetric cube test
      TITLE "Neutral Diagonal Test"
      LUT_3D_SIZE 2
      0.0 0.0 0.0
      1.0 0.4 0.0
      0.0 1.0 0.0
      1.0 1.0 0.0
      0.0 0.0 1.0
      1.0 0.0 1.0
      0.0 1.0 1.0
      1.0 1.0 1.0
    `;
    const parsed = parseCubeLut(cube);
    const midTet = evaluateCubeLutCpu(parsed, [0.5, 0.5, 0.5], 'tetrahedral');
    const midTri = evaluateCubeLutCpu(parsed, [0.5, 0.5, 0.5], 'trilinear');

    expect(midTet[0]).toBeCloseTo(0.5, 6);
    expect(midTet[1]).toBeCloseTo(0.5, 6);
    expect(midTet[2]).toBeCloseTo(0.5, 6);
    // Trilinear bleeds +0.05 into green from the (1,0,0) corner (0.4 / 8)
    expect(midTri[1]).toBeCloseTo(0.55, 5);
  });

  it('parses Resolve LUT_3D_INPUT_RANGE, DOMAIN_MIN/MAX, inline comments, and 1D LUTs', () => {
    const lut1d = parseCubeLut(`
      # Resolve 1D shaper test
      TITLE "Gamma 2.0 1D"
      LUT_1D_INPUT_RANGE -0.1 1.1
      LUT_1D_SIZE 3
      0.0 0.0 0.0 # black
      0.25 0.25 0.25
      1.0 1.0 1.0
    `);
    expect(lut1d.kind).toBe('1d');
    expect(lut1d.size).toBe(3);
    expect(lut1d.domainMin).toEqual([-0.1, -0.1, -0.1]);
    expect(lut1d.domainMax).toEqual([1.1, 1.1, 1.1]);
    // Midpoint of [-0.1, 1.1] is 0.5 -> maps to index 1 -> 0.25
    const out = evaluateCubeLutCpu(lut1d, [0.5, 0.5, 0.5]);
    expect(out[0]).toBeCloseTo(0.25, 6);

    const packed = packCubeLutVec4(lut1d);
    expect(packed.length).toBe(3 * 4);
    expect(packed[4]).toBeCloseTo(0.25, 6);
    expect(packed[7]).toBe(1.0);
  });

  it('rejects malformed .cube files with descriptive errors', () => {
    expect(() => parseCubeLut('TITLE "Missing size"\n0 0 0\n')).toThrow(/Missing LUT_3D_SIZE/);
    expect(() => parseCubeLut('LUT_3D_SIZE 2\n0 0 0\n1 1 1\n')).toThrow(/Expected 8 RGB entries/);
    expect(() =>
      parseCubeLut('LUT_3D_SIZE 2\nDOMAIN_MIN 1 1 1\nDOMAIN_MAX 0 0 0\n' + '0 0 0\n'.repeat(8)),
    ).toThrow(/DOMAIN_MAX/);
  });
});
