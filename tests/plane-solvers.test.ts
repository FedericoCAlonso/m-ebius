import { describe, expect, it } from 'vitest';
import { projectPoint } from '../src/core/camera/model.ts';
import {
  add3,
  cross3,
  dist3,
  dot3,
  mat3Mul,
  mat3MulVec,
  normalize3,
  scale3,
  vec3,
} from '../src/core/geometry/linalg.ts';
import {
  intersectTwoPlanes,
  measureDistanceBetweenPlanes,
  measureDistanceOnPlane,
  plane2DTo3D,
} from '../src/core/geometry/plane.ts';
import { rodrigues } from '../src/core/geometry/pose.ts';
import { solvePlane } from '../src/core/geometry/solver.ts';
import {
  CHARUCO_SHEET_TEMPLATES,
  getMarkerCornersMm,
  groupMarkersByMode,
  groupMarkersIntoSheets,
  orderRectangleCornersCW,
  SHEET_TEMPLATES,
} from '../src/core/geometry/templates.ts';
import type {
  ArucoMarkerDetection,
  ArucoSheetTemplate,
  CameraModel,
  DetectedSheet,
  Plane3D,
  Point2D,
  Vec3,
} from '../src/core/types.ts';

// Deterministic PRNG (Mulberry32) so accuracy tests are 100% reproducible
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng: () => number, sigma: number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sigma;
}

function addPixelNoise(pt: Point2D, rng: () => number, sigmaPx: number): Point2D {
  return {
    x: pt.x + gaussianNoise(rng, sigmaPx),
    y: pt.y + gaussianNoise(rng, sigmaPx),
  };
}

const MAIN_CAMERA_1X: CameraModel = {
  width: 4000,
  height: 3000,
  intrinsics: { fx: 3050, fy: 3052, cx: 2005, cy: 1495 },
  distortion: { k1: -0.09, k2: 0.04, p1: 0.0005, p2: -0.0004, k3: 0 },
};

const ULTRAWIDE_05X: CameraModel = {
  width: 4000,
  height: 3000,
  intrinsics: { fx: 1820, fy: 1822, cx: 2010, cy: 1490 },
  distortion: { k1: -0.26, k2: 0.085, p1: 0.0012, p2: -0.0009, k3: -0.012 },
};

function makeSyntheticPlane(
  yawDeg: number,
  pitchDeg: number,
  rollDeg: number,
  origin: Vec3,
): Plane3D {
  const Ry = rodrigues(vec3(0, (yawDeg * Math.PI) / 180, 0));
  const Rx = rodrigues(vec3((pitchDeg * Math.PI) / 180, 0, 0));
  const Rz = rodrigues(vec3(0, 0, (rollDeg * Math.PI) / 180));
  const R = mat3Mul(mat3Mul(Ry, Rx), Rz);

  const uAxis = normalize3(mat3MulVec(R, vec3(1, 0, 0)));
  const vAxis = normalize3(mat3MulVec(R, vec3(0, 1, 0)));
  let normal = normalize3(cross3(uAxis, vAxis));
  let distance = dot3(normal, origin);
  if (distance < 0) {
    normal = scale3(normal, -1);
    distance = -distance;
  }
  return { normal, distance, origin, uAxis, vAxis };
}

function projectSheetOnPlane(
  camera: CameraModel,
  plane: Plane3D,
  template: ArucoSheetTemplate,
  offsetXMm: number,
  offsetYMm: number,
  rotDeg: number,
  rng?: () => number,
  sigmaPx = 0,
): DetectedSheet {
  const rad = (rotDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);

  const detections: ArucoMarkerDetection[] = template.markers.map((spec) => {
    const cornersMm = getMarkerCornersMm(spec.centerMm, spec.markerSizeMm);
    const projCorners = cornersMm.map((cm) => {
      const lx = offsetXMm + c * cm.x - s * cm.y;
      const ly = offsetYMm + s * cm.x + c * cm.y;
      const p3 = plane2DTo3D(plane, { x: lx, y: ly });
      const px = projectPoint(camera, p3);
      if (!px) throw new Error('Synthetic corner projected behind camera');
      return rng && sigmaPx > 0 ? addPixelNoise(px, rng, sigmaPx) : px;
    });
    return {
      id: spec.id,
      corners: [projCorners[0]!, projCorners[1]!, projCorners[2]!, projCorners[3]!],
    };
  });

  return { template, detections };
}

describe('Scenario 1: Electrical panel (known rectangle W×H, NO ArUco)', () => {
  it('measures internal panel components with < 0.001 mm exact error and < 1.5 mm under ±0.5 px noise', () => {
    // 800 x 1000 mm electrical panel viewed at 1.4 m with 14 deg yaw & -7 deg pitch
    const truePlane = makeSyntheticPlane(14, -7, 2, vec3(-400, -500, 1400));
    const W = 800;
    const H = 1000;

    const corners3D = [
      plane2DTo3D(truePlane, { x: 0, y: 0 }),
      plane2DTo3D(truePlane, { x: W, y: 0 }),
      plane2DTo3D(truePlane, { x: W, y: H }),
      plane2DTo3D(truePlane, { x: 0, y: H }),
    ];
    const exactCornersPx = corners3D.map((p) => projectPoint(MAIN_CAMERA_1X, p)!) as [
      Point2D,
      Point2D,
      Point2D,
      Point2D,
    ];

    // Exact (noiseless) test
    const exactSol = solvePlane(MAIN_CAMERA_1X, {
      type: 'known_rectangle',
      cornersPx: exactCornersPx,
      widthMm: W,
      heightMm: H,
    });
    expect(exactSol.diagnostics.reprojRmsePx!).toBeLessThan(1e-6);

    // Measure DIN rail (620 mm) and breaker bank (215 mm)
    const pA = projectPoint(MAIN_CAMERA_1X, plane2DTo3D(truePlane, { x: 90, y: 240 }))!;
    const pB = projectPoint(MAIN_CAMERA_1X, plane2DTo3D(truePlane, { x: 710, y: 240 }))!;
    const exactMeas = measureDistanceOnPlane(MAIN_CAMERA_1X, exactSol.plane, pA, pB)!;
    expect(Math.abs(exactMeas.distMm - 620)).toBeLessThan(1e-3);

    // Realistic ±0.5 px click noise on rectangle corners
    const rng = createRng(42);
    const noisyCornersPx = exactCornersPx.map((p) => addPixelNoise(p, rng, 0.5)) as [
      Point2D,
      Point2D,
      Point2D,
      Point2D,
    ];
    const noisySol = solvePlane(MAIN_CAMERA_1X, {
      type: 'known_rectangle',
      cornersPx: noisyCornersPx,
      widthMm: W,
      heightMm: H,
    });
    const noisyMeas = measureDistanceOnPlane(MAIN_CAMERA_1X, noisySol.plane, pA, pB)!;
    expect(Math.abs(noisyMeas.distMm - 620)).toBeLessThan(1.5);
    expect(noisySol.diagnostics.confidence).toBe('high');
  });
});

describe('Scenario 2: 4m wall with ultrawide 0.5x — ArUco A4 reinforced with 2 laser measurements', () => {
  it('drastically reduces extrapolation error across a 4m wall when reinforced with 2 laser measurements', () => {
    // 4000 x 2700 mm wall viewed from 2.6 m at oblique angle (18 deg yaw, 7 deg pitch)
    const trueWall = makeSyntheticPlane(18, 7, 1, vec3(-1800, -1350, 2600));
    const a4Template = SHEET_TEMPLATES.find((t) => t.name === 'A4')!;

    // Place a single A4 sheet near the left side of the wall and add realistic ±0.35 px corner noise
    const rng = createRng(2026);
    const noisySheet = projectSheetOnPlane(
      ULTRAWIDE_05X,
      trueWall,
      a4Template,
      300,
      900,
      3,
      rng,
      0.35,
    );

    // Far-away detail on the right side of the wall (e.g. window / switch box 2.5m away from sheet)
    const detailP1 = projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x: 2400, y: 800 }))!;
    const detailP2 = projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x: 3500, y: 1700 }))!;
    const trueDetailMm = Math.hypot(3500 - 2400, 1700 - 800); // ~1421.27 mm

    // 1. Solve using ONLY the single A4 ArUco sheet
    const arucoOnly = solvePlane(ULTRAWIDE_05X, {
      type: 'aruco_sheets',
      sheets: [noisySheet],
    });
    const errArucoOnly = Math.abs(
      measureDistanceOnPlane(ULTRAWIDE_05X, arucoOnly.plane, detailP1, detailP2)!.distMm -
        trueDetailMm,
    );

    // 2. Now reinforce with 2 laser measurements (full wall width 3600 mm & height 2400 mm)
    const laserW1 = addPixelNoise(
      projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x: 200, y: 2400 }))!,
      rng,
      0.5,
    );
    const laserW2 = addPixelNoise(
      projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x: 3800, y: 2400 }))!,
      rng,
      0.5,
    );
    const laserH1 = addPixelNoise(
      projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x: 3600, y: 200 }))!,
      rng,
      0.5,
    );
    const laserH2 = addPixelNoise(
      projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x: 3600, y: 2600 }))!,
      rng,
      0.5,
    );

    const reinforced = solvePlane(
      ULTRAWIDE_05X,
      { type: 'aruco_sheets', sheets: [noisySheet] },
      {
        distances: [
          { label: 'Ancho pared', p1Px: laserW1, p2Px: laserW2, lengthMm: 3600, sigmaMm: 1.5 },
          { label: 'Alto pared', p1Px: laserH1, p2Px: laserH2, lengthMm: 2400, sigmaMm: 1.5 },
        ],
      },
    );

    const errReinforced = Math.abs(
      measureDistanceOnPlane(ULTRAWIDE_05X, reinforced.plane, detailP1, detailP2)!.distMm -
        trueDetailMm,
    );

    // Laser reinforcement should dramatically beat single-sheet extrapolation and achieve < 6 mm error
    expect(errReinforced).toBeLessThan(6.0);
    expect(errReinforced).toBeLessThan(errArucoOnly);
    expect(reinforced.diagnostics.maxLaserErrorMm!).toBeLessThan(3.0);
  });
});

describe('Scenario 3: Grouping 2 coplanar ArUco sheets on the same wall (no laser needed)', () => {
  it('improves accuracy dramatically by jointly optimizing 32 corners across 2 sheets', () => {
    const trueWall = makeSyntheticPlane(-15, 6, 0, vec3(-1600, -1000, 2700));
    const a4Template = SHEET_TEMPLATES.find((t) => t.name === 'A4')!;
    const a5Template = SHEET_TEMPLATES.find((t) => t.name === 'A5')!;

    const rng = createRng(777);
    const sheetLeft = projectSheetOnPlane(ULTRAWIDE_05X, trueWall, a4Template, 250, 750, 0, rng, 0.35);
    const sheetRight = projectSheetOnPlane(ULTRAWIDE_05X, trueWall, a5Template, 2750, 850, 5, rng, 0.35);

    const p1 = projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x: 500, y: 300 }))!;
    const p2 = projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x: 2900, y: 1600 }))!;
    const trueDist = Math.hypot(2900 - 500, 1600 - 300); // ~2729.47 mm

    const singleSol = solvePlane(ULTRAWIDE_05X, {
      type: 'aruco_sheets',
      sheets: [sheetLeft],
    });
    const errSingle = Math.abs(
      measureDistanceOnPlane(ULTRAWIDE_05X, singleSol.plane, p1, p2)!.distMm - trueDist,
    );

    const groupedSol = solvePlane(ULTRAWIDE_05X, {
      type: 'aruco_sheets',
      sheets: [sheetLeft, sheetRight],
    });
    const errGrouped = Math.abs(
      measureDistanceOnPlane(ULTRAWIDE_05X, groupedSol.plane, p1, p2)!.distMm - trueDist,
    );

    // Grouping 2 spaced sheets across the wall achieves tight accuracy over 2.7 m span
    expect(errGrouped).toBeLessThan(8.0);
    expect(errGrouped).toBeLessThan(errSingle);
  });
});

describe('Scenario 4: Vanishing lines (2H + 2V) + 1 laser measurement (NO ArUco)', () => {
  it('recovers oblique wall and frontal wall (vanishing point at infinity) cleanly', () => {
    for (const angles of [
      { yaw: 20, pitch: 8 },
      { yaw: 0, pitch: 0 }, // Pure frontal case that exploded in v1!
    ]) {
      const trueWall = makeSyntheticPlane(angles.yaw, angles.pitch, 0, vec3(-1500, -1000, 2500));

      const proj = (x: number, y: number): Point2D =>
        projectPoint(ULTRAWIDE_05X, plane2DTo3D(trueWall, { x, y }))!;

      const sol = solvePlane(ULTRAWIDE_05X, {
        type: 'vanishing_lines',
        parallelLinesU: [
          [proj(100, 200), proj(2800, 200)],
          [proj(100, 2100), proj(2800, 2100)],
        ],
        parallelLinesV: [
          [proj(300, 100), proj(300, 2200)],
          [proj(2500, 100), proj(2500, 2200)],
        ],
        referenceDistance: {
          label: 'Ancho ventana',
          p1Px: proj(800, 1000),
          p2Px: proj(2000, 1000),
          lengthMm: 1200,
        },
      });

      const testMeas = measureDistanceOnPlane(
        ULTRAWIDE_05X,
        sol.plane,
        proj(400, 500),
        proj(2400, 1800),
      )!;
      const expected = Math.hypot(2000, 1300);
      expect(Math.abs(testMeas.distMm - expected)).toBeLessThan(1e-2);
    }
  });
});

describe('Scenario 5: Multi-plane room (floor + elevated level + perpendicular wall + 3D measurements)', () => {
  it('derives exact parallel levels (+850 mm) and perpendicular wall from baseboard with 0 extra markers', () => {
    // Camera 1500 mm above floor, pitched down 30 deg looking at floor + back wall
    // Build floor plane in camera coords: normal points downward into floor (dot(n, P) > 0)
    // Camera +Y is down, +Z is forward. Tilted down by 30 deg:
    // Floor normal in world is (0, 1, 0) [down]. Rotated into camera tilted down 30 deg:
    const tiltRad = (30 * Math.PI) / 180;
    const floorNormal = normalize3(vec3(0, Math.cos(tiltRad), Math.sin(tiltRad)));
    const cameraHeightMm = 1500;
    const floorOrigin = add3(
      scale3(floorNormal, cameraHeightMm),
      scale3(vec3(0, -Math.sin(tiltRad), Math.cos(tiltRad)), 2500),
    );
    const floorU = vec3(1, 0, 0);
    const floorV = normalize3(cross3(floorNormal, floorU));
    const trueFloor: Plane3D = {
      normal: floorNormal,
      distance: cameraHeightMm,
      origin: floorOrigin,
      uAxis: floorU,
      vAxis: floorV,
    };

    // 1. Derive an elevated parallel level (e.g. countertop at +850 mm above floor)
    const elevatedSol = solvePlane(ULTRAWIDE_05X, {
      type: 'derived_parallel',
      parentPlane: trueFloor,
      offsetMm: 850,
    });
    expect(elevatedSol.plane.distance).toBeCloseTo(cameraHeightMm - 850, 6);

    // Measure a 1000 mm object sitting on the elevated countertop
    const counterP1_3D = add3(plane2DTo3D(trueFloor, { x: -500, y: 0 }), scale3(floorNormal, -850));
    const counterP2_3D = add3(plane2DTo3D(trueFloor, { x: 500, y: 0 }), scale3(floorNormal, -850));
    const counterP1_Px = projectPoint(ULTRAWIDE_05X, counterP1_3D)!;
    const counterP2_Px = projectPoint(ULTRAWIDE_05X, counterP2_3D)!;
    const counterMeas = measureDistanceOnPlane(
      ULTRAWIDE_05X,
      elevatedSol.plane,
      counterP1_Px,
      counterP2_Px,
    )!;
    expect(Math.abs(counterMeas.distMm - 1000)).toBeLessThan(1e-3);

    // 2. Derive a perpendicular back wall from 2 points on the baseboard (y_floor = 1200 mm)
    const base1_3D = plane2DTo3D(trueFloor, { x: -1000, y: 1200 });
    const base2_3D = plane2DTo3D(trueFloor, { x: 1000, y: 1200 });
    const wallSol = solvePlane(ULTRAWIDE_05X, {
      type: 'derived_perpendicular',
      parentPlane: trueFloor,
      edgePoint1Px: projectPoint(ULTRAWIDE_05X, base1_3D)!,
      edgePoint2Px: projectPoint(ULTRAWIDE_05X, base2_3D)!,
    });

    // Check orthogonality between floor and wall
    expect(Math.abs(dot3(wallSol.plane.normal, trueFloor.normal))).toBeLessThan(1e-9);

    // Measure a 1800 mm vertical height on the derived wall without ANY ArUco on the wall
    const wallTop_3D = add3(base1_3D, scale3(floorNormal, -1800));
    const wallHeightMeas = measureDistanceOnPlane(
      ULTRAWIDE_05X,
      wallSol.plane,
      projectPoint(ULTRAWIDE_05X, base1_3D)!,
      projectPoint(ULTRAWIDE_05X, wallTop_3D)!,
    )!;
    expect(Math.abs(wallHeightMeas.distMm - 1800)).toBeLessThan(1e-3);

    // 3. Measure 3D distance directly between a point on the floor and a point on the wall
    const floorPt_3D = plane2DTo3D(trueFloor, { x: 0, y: 0 });
    const crossMeas = measureDistanceBetweenPlanes(
      ULTRAWIDE_05X,
      trueFloor,
      projectPoint(ULTRAWIDE_05X, floorPt_3D)!,
      wallSol.plane,
      projectPoint(ULTRAWIDE_05X, wallTop_3D)!,
    )!;
    expect(Math.abs(crossMeas.distMm - dist3(floorPt_3D, wallTop_3D))).toBeLessThan(1e-3);

    // 4. Plane-plane intersection recovers the baseboard line accurately
    const edgeLine = intersectTwoPlanes(trueFloor, wallSol.plane)!;
    expect(edgeLine).not.toBeNull();
    // Both baseboard points must lie on both planes and align with edgeLine.direction
    const distFromLine = Math.abs(
      dot3(
        cross3(
          { x: base1_3D.x - edgeLine.point.x, y: base1_3D.y - edgeLine.point.y, z: base1_3D.z - edgeLine.point.z },
          edgeLine.direction,
        ),
        cross3(
          { x: base1_3D.x - edgeLine.point.x, y: base1_3D.y - edgeLine.point.y, z: base1_3D.z - edgeLine.point.z },
          edgeLine.direction,
        ),
      ),
    );
    expect(distFromLine).toBeLessThan(1e-6);
  });
});

describe('Scenario 6: ArUco templates safety margins & sheet grouping', () => {
  it('ensures every printed marker stays strictly inside safe printer margins (>= 14 mm from edge)', () => {
    for (const tpl of SHEET_TEMPLATES) {
      for (const m of tpl.markers) {
        const corners = getMarkerCornersMm(m.centerMm, m.markerSizeMm);
        for (const c of corners) {
          expect(c.x).toBeGreaterThanOrEqual(14);
          expect(c.y).toBeGreaterThanOrEqual(14);
          expect(tpl.pageWidthMm - c.x).toBeGreaterThanOrEqual(14);
          expect(tpl.pageHeightMm - c.y).toBeGreaterThanOrEqual(14);
        }
      }
    }
  });

  it('groups detections from 2 different sheets cleanly', () => {
    const wall = makeSyntheticPlane(5, 0, 0, vec3(-1000, -500, 2200));
    const sA4 = projectSheetOnPlane(ULTRAWIDE_05X, wall, SHEET_TEMPLATES[1]!, 100, 200, 0);
    const sA5 = projectSheetOnPlane(ULTRAWIDE_05X, wall, SHEET_TEMPLATES[0]!, 1400, 300, 0);
    const allMarkers = [...sA4.detections, ...sA5.detections];
    const grouped = groupMarkersIntoSheets(allMarkers);
    expect(grouped).toHaveLength(2);
    expect(grouped.map((g) => g.template.name).sort()).toEqual(['A4', 'A5']);
  });

  it('auto-detects ChArUco A4 board (IDs 0..16) as a single 68-corner plane instead of 3 mismatched sheets', () => {
    const wall = makeSyntheticPlane(15, -8, 2, vec3(-120, -150, 900));
    const charucoSheet = projectSheetOnPlane(
      MAIN_CAMERA_1X,
      wall,
      CHARUCO_SHEET_TEMPLATES.A4,
      0,
      0,
      0,
    );
    const grouped = groupMarkersByMode(charucoSheet.detections, 'auto');
    expect(grouped).toHaveLength(1);
    expect(grouped[0]!.template.name).toBe('ChArUco A4');
    expect(grouped[0]!.detections).toHaveLength(17);

    const sol = solvePlane(MAIN_CAMERA_1X, { type: 'aruco_sheets', sheets: grouped });
    expect(sol.diagnostics.reprojRmsePx!).toBeLessThan(1e-5);
    const p1 = projectPoint(MAIN_CAMERA_1X, plane2DTo3D(wall, { x: 0, y: 0 }))!;
    const p2 = projectPoint(MAIN_CAMERA_1X, plane2DTo3D(wall, { x: 300, y: 400 }))!;
    const meas = measureDistanceOnPlane(MAIN_CAMERA_1X, sol.plane, p1, p2)!;
    expect(Math.abs(meas.distMm - 500)).toBeLessThan(1e-2);
  });

  it('orders rectangle corners clicked in Z-order into clockwise [TL, TR, BR, BL]', () => {
    const zOrder = [
      { x: 100, y: 100 }, // TL
      { x: 500, y: 110 }, // TR
      { x: 90, y: 600 },  // BL (clicked 3rd!)
      { x: 510, y: 590 }, // BR (clicked 4th!)
    ] as const;
    const ordered = orderRectangleCornersCW(zOrder);
    expect(ordered[0]).toEqual({ x: 100, y: 100 }); // TL
    expect(ordered[1]).toEqual({ x: 500, y: 110 }); // TR
    expect(ordered[2]).toEqual({ x: 510, y: 590 }); // BR
    expect(ordered[3]).toEqual({ x: 90, y: 600 });  // BL
  });
});
