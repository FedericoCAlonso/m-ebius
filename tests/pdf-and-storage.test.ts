import { PDFDocument } from 'pdf-lib';
import { describe, expect, it } from 'vitest';
import type { CameraProfile } from '../src/core/types.ts';
import { DICT_4X4_50_BITS, getAruco6x6BlackGrid } from '../src/pdf/arucoBits.ts';
import {
  generateCharucoCalibrationPdf,
  generateReferenceSheetPdf,
  MM_TO_PT,
} from '../src/pdf/generator.ts';
import { parseCameraProfileJson, serializeCameraProfile } from '../src/storage/db.ts';

describe('Vector PDF generator (ChArUco & ArUco reference sheets)', () => {
  it('has unique valid 6x6 ArUco bit grids with solid black 1-bit border for IDs 0..17', () => {
    const seen = new Set<string>();
    for (let id = 0; id < DICT_4X4_50_BITS.length; id++) {
      const grid = getAruco6x6BlackGrid(id);
      expect(grid).toHaveLength(6);
      for (let r = 0; r < 6; r++) {
        expect(grid[r]).toHaveLength(6);
        for (let c = 0; c < 6; c++) {
          if (r === 0 || r === 5 || c === 0 || c === 5) {
            expect(grid[r]![c]).toBe(true);
          }
        }
      }
      const key = grid.map((row) => row.map((v) => (v ? '0' : '1')).join('')).join('/');
      expect(seen.has(key)).toBe(false);
      seen.add(key);
    }
  });

  it('generates exact A4 and A3 ChArUco calibration PDFs in real millimeters', async () => {
    const a4Bytes = await generateCharucoCalibrationPdf('A4');
    const a4Doc = await PDFDocument.load(a4Bytes);
    const a4Size = a4Doc.getPage(0).getSize();
    expect(a4Size.width).toBeCloseTo(210 * MM_TO_PT, 2);
    expect(a4Size.height).toBeCloseTo(297 * MM_TO_PT, 2);

    const a3Bytes = await generateCharucoCalibrationPdf('A3');
    const a3Doc = await PDFDocument.load(a3Bytes);
    const a3Size = a3Doc.getPage(0).getSize();
    expect(a3Size.width).toBeCloseTo(297 * MM_TO_PT, 2);
    expect(a3Size.height).toBeCloseTo(420 * MM_TO_PT, 2);
  });

  it('generates exact A5, A4, and A3 ArUco reference sheet PDFs', async () => {
    const expected: Record<'A5' | 'A4' | 'A3', [number, number]> = {
      A5: [148, 210],
      A4: [210, 297],
      A3: [297, 420],
    };

    for (const [name, [wMm, hMm]] of Object.entries(expected) as [
      'A5' | 'A4' | 'A3',
      [number, number],
    ][]) {
      const bytes = await generateReferenceSheetPdf(name);
      const doc = await PDFDocument.load(bytes);
      const size = doc.getPage(0).getSize();
      expect(size.width).toBeCloseTo(wMm * MM_TO_PT, 2);
      expect(size.height).toBeCloseTo(hMm * MM_TO_PT, 2);
    }
  });
});

describe('CameraProfile JSON serialization & validation', () => {
  it('roundtrips a valid CameraProfile and rejects malformed inputs', () => {
    const profile: CameraProfile = {
      id: 'cam_test_1',
      name: 'Pixel 8 — 0.5x',
      width: 4000,
      height: 3000,
      intrinsics: { fx: 1820.5, fy: 1821.2, cx: 2004.1, cy: 1496.8 },
      distortion: { k1: -0.25, k2: 0.08, p1: 0.001, p2: -0.001, k3: -0.01 },
      reprojectionErrorPx: 0.42,
      calibrationImagesCount: 15,
      createdAt: '2026-12-11T12:00:00.000Z',
    };

    const json = serializeCameraProfile(profile);
    const parsed = parseCameraProfileJson(json);
    expect(parsed).toEqual(profile);

    expect(() => parseCameraProfileJson('{}')).toThrow();
    expect(() =>
      parseCameraProfileJson(JSON.stringify({ name: 'bad', width: 100, height: 100, intrinsics: { fx: 'NaN' }, distortion: {} })),
    ).toThrow();
  });
});
