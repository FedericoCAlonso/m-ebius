import { describe, expect, it } from 'vitest';
import { projectPoint } from '../src/core/camera/model.ts';
import {
  cross3,
  dot3,
  mat3Mul,
  mat3MulVec,
  normalize3,
  scale3,
  vec3,
} from '../src/core/geometry/linalg.ts';
import { measureDistanceOnPlane, plane2DTo3D } from '../src/core/geometry/plane.ts';
import { rodrigues } from '../src/core/geometry/pose.ts';
import { solvePlane } from '../src/core/geometry/solver.ts';
import { getMarkerCornersMm, SHEET_TEMPLATES } from '../src/core/geometry/templates.ts';
import type {
  ArucoMarkerDetection,
  ArucoSheetTemplate,
  CameraModel,
  DetectedSheet,
  Plane3D,
  Point2D,
} from '../src/core/types.ts';

function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng: () => number, sigma: number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sigma;
}

function noisyPx(pt: Point2D, rng: () => number, sigmaPx: number): Point2D {
  return { x: pt.x + gauss(rng, sigmaPx), y: pt.y + gauss(rng, sigmaPx) };
}

function percentile(values: number[], p: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx]!;
}

const ULTRAWIDE: CameraModel = {
  width: 4000,
  height: 3000,
  intrinsics: { fx: 1820, fy: 1822, cx: 2010, cy: 1490 },
  distortion: { k1: -0.26, k2: 0.085, p1: 0.0012, p2: -0.0009, k3: -0.012 },
};

function makeWall(yawDeg: number, pitchDeg: number, originZ: number): Plane3D {
  const R = mat3Mul(
    rodrigues(vec3(0, (yawDeg * Math.PI) / 180, 0)),
    rodrigues(vec3((pitchDeg * Math.PI) / 180, 0, 0)),
  );
  const uAxis = normalize3(mat3MulVec(R, vec3(1, 0, 0)));
  const vAxis = normalize3(mat3MulVec(R, vec3(0, 1, 0)));
  const origin = vec3(-1800, -1350, originZ);
  let normal = normalize3(cross3(uAxis, vAxis));
  let distance = dot3(normal, origin);
  if (distance < 0) {
    normal = scale3(normal, -1);
    distance = -distance;
  }
  return { normal, distance, origin, uAxis, vAxis };
}

function synthSheet(
  plane: Plane3D,
  tpl: ArucoSheetTemplate,
  ox: number,
  oy: number,
  rng: () => number,
  sigmaPx: number,
): DetectedSheet {
  const detections: ArucoMarkerDetection[] = tpl.markers.map((m) => {
    const cs = getMarkerCornersMm(m.centerMm, m.markerSizeMm).map((c) => {
      const p3 = plane2DTo3D(plane, { x: ox + c.x, y: oy + c.y });
      return noisyPx(projectPoint(ULTRAWIDE, p3)!, rng, sigmaPx);
    });
    return { id: m.id, corners: [cs[0]!, cs[1]!, cs[2]!, cs[3]!] };
  });
  return { template: tpl, detections };
}

describe('Monte Carlo accuracy benchmark (30 trials, 4m wall, ultrawide 0.5x)', () => {
  it('quantifies median and P95 error improvement: single ArUco vs 2 sheets vs ArUco + 2 laser vs known rectangle', () => {
    const wall = makeWall(16, 6, 2600);
    const a4 = SHEET_TEMPLATES[1]!;
    const a5 = SHEET_TEMPLATES[0]!;
    const rng = createRng(1337);

    // Target segment to measure on the far side of the wall (~1421 mm diagonal)
    const p1True = projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 2300, y: 700 }))!;
    const p2True = projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 3400, y: 1600 }))!;
    const trueLen = Math.hypot(3400 - 2300, 1600 - 700);

    const laserW1True = projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 200, y: 2400 }))!;
    const laserW2True = projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 3800, y: 2400 }))!;
    const laserH1True = projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 3600, y: 200 }))!;
    const laserH2True = projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 3600, y: 2600 }))!;

    const rectCornersTrue = [
      projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 200, y: 200 }))!,
      projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 3800, y: 200 }))!,
      projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 3800, y: 2600 }))!,
      projectPoint(ULTRAWIDE, plane2DTo3D(wall, { x: 200, y: 2600 }))!,
    ] as const;

    const errAruco1: number[] = [];
    const errAruco2: number[] = [];
    const errArucoLaser: number[] = [];
    const errRect: number[] = [];

    const TRIALS = 30;
    for (let t = 0; t < TRIALS; t++) {
      const s1 = synthSheet(wall, a4, 300, 900, rng, 0.35);
      const s2 = synthSheet(wall, a5, 2900, 950, rng, 0.35);

      // 1. Single A4 ArUco sheet only
      const sol1 = solvePlane(ULTRAWIDE, { type: 'aruco_sheets', sheets: [s1] });
      errAruco1.push(
        Math.abs(measureDistanceOnPlane(ULTRAWIDE, sol1.plane, p1True, p2True)!.distMm - trueLen),
      );

      // 2. Two coplanar ArUco sheets grouped
      const sol2 = solvePlane(ULTRAWIDE, { type: 'aruco_sheets', sheets: [s1, s2] });
      errAruco2.push(
        Math.abs(measureDistanceOnPlane(ULTRAWIDE, sol2.plane, p1True, p2True)!.distMm - trueLen),
      );

      // 3. Single A4 ArUco + 2 laser measurements (±0.5 px click + ±1.0 mm laser noise)
      const solLaser = solvePlane(
        ULTRAWIDE,
        { type: 'aruco_sheets', sheets: [s1] },
        {
          distances: [
            {
              p1Px: noisyPx(laserW1True, rng, 0.5),
              p2Px: noisyPx(laserW2True, rng, 0.5),
              lengthMm: 3600 + gauss(rng, 1.0),
              sigmaMm: 1.5,
            },
            {
              p1Px: noisyPx(laserH1True, rng, 0.5),
              p2Px: noisyPx(laserH2True, rng, 0.5),
              lengthMm: 2400 + gauss(rng, 1.0),
              sigmaMm: 1.5,
            },
          ],
        },
      );
      errArucoLaser.push(
        Math.abs(
          measureDistanceOnPlane(ULTRAWIDE, solLaser.plane, p1True, p2True)!.distMm - trueLen,
        ),
      );

      // 4. Known wall rectangle 3600x2400 mm (NO ArUco, ±0.5 px corner clicks)
      const noisyRect = rectCornersTrue.map((c) => noisyPx(c, rng, 0.5)) as [
        Point2D,
        Point2D,
        Point2D,
        Point2D,
      ];
      const solRect = solvePlane(ULTRAWIDE, {
        type: 'known_rectangle',
        cornersPx: noisyRect,
        widthMm: 3600,
        heightMm: 2400,
      });
      errRect.push(
        Math.abs(measureDistanceOnPlane(ULTRAWIDE, solRect.plane, p1True, p2True)!.distMm - trueLen),
      );
    }

    const med1 = percentile(errAruco1, 50);
    const p95_1 = percentile(errAruco1, 95);
    const med2 = percentile(errAruco2, 50);
    const p95_2 = percentile(errAruco2, 95);
    const medL = percentile(errArucoLaser, 50);
    const p95_L = percentile(errArucoLaser, 95);
    const medR = percentile(errRect, 50);
    const p95_R = percentile(errRect, 95);

    console.log(
      [
        `\n[Benchmark 4m wall, ultrawide 0.5x, 30 trials]`,
        `  1× A4 ArUco solo:        mediana = ${med1.toFixed(1)} mm | P95 = ${p95_1.toFixed(1)} mm`,
        `  2× ArUco agrupados:      mediana = ${med2.toFixed(1)} mm | P95 = ${p95_2.toFixed(1)} mm`,
        `  1× A4 ArUco + 2 láser:   mediana = ${medL.toFixed(1)} mm | P95 = ${p95_L.toFixed(1)} mm`,
        `  Rectángulo W×H (0 ArUco): mediana = ${medR.toFixed(1)} mm | P95 = ${p95_R.toFixed(1)} mm`,
      ].join('\n'),
    );

    expect(med2).toBeLessThan(med1);
    expect(medL).toBeLessThan(med1);
    expect(medL).toBeLessThan(4.0);
    expect(p95_L).toBeLessThan(9.0);
    expect(medR).toBeLessThan(2.5);
    expect(p95_R).toBeLessThan(6.0);
  });
});
