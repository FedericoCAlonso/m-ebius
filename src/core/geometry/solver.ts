import type {
  CameraModel,
  DistanceConstraint,
  LaserResidual,
  Plane3D,
  PlaneAnchor,
  PlaneConstraints,
  PlaneDiagnostics,
  PlaneSolution,
  Point2D,
  Vec3,
} from '../types.ts';
import {
  add3,
  dot3,
  jacobiEigenSymmetric,
  mat3Col,
  mat3MulVec,
  normalize3,
  scale3,
  sub3,
  vec3,
} from './linalg.ts';
import {
  optimizePlaneLM,
  projectTargetPoseToPlane,
  type DirectionPrior,
  type RigidPlanarTarget,
} from './optimizer.ts';
import {
  buildPlane3D,
  computeViewingAngleDeg,
  deriveParallelPlane,
  derivePerpendicularPlane,
  estimateMmPerPx,
  measureDistanceOnPlane,
} from './plane.ts';
import { poseToPlane3D, solvePlanarPose } from './pose.ts';
import { extractSheetCorrespondences } from './templates.ts';
import { parallelLinesToDirection3D, solvePlaneFromVanishingLines } from './vanishing.ts';

/**
 * Unified 3D Plane Solver for Möbius v2.
 *
 * Accepts any PlaneAnchor (known rectangle, 1..N ArUco sheets, vanishing lines + laser,
 * derived parallel level, or derived perpendicular wall) plus optional reinforcement
 * constraints (real laser distances, orthogonality to reference planes).
 *
 * Returns the solved Plane3D together with rich quality diagnostics.
 */
export function solvePlane(
  camera: CameraModel,
  anchor: PlaneAnchor,
  constraints: PlaneConstraints = {},
): PlaneSolution {
  const extraDistances = constraints.distances ?? [];
  const orthogonalTo = constraints.orthogonalTo ?? [];

  let initialPlane: Plane3D;
  const targets: RigidPlanarTarget[] = [];
  const allDistances: DistanceConstraint[] = [...extraDistances];
  const directionPriors: DirectionPrior[] = [];
  let initialReprojRmsePx: number | null = null;

  switch (anchor.type) {
    case 'known_rectangle': {
      const { cornersPx, widthMm, heightMm } = anchor;
      if (widthMm <= 0 || heightMm <= 0) {
        throw new Error('Las dimensiones del rectángulo deben ser positivas.');
      }
      const objectPointsMm: Point2D[] = [
        { x: 0, y: 0 },
        { x: widthMm, y: 0 },
        { x: widthMm, y: heightMm },
        { x: 0, y: heightMm },
      ];
      const pose = solvePlanarPose(camera, objectPointsMm, cornersPx);
      initialPlane = poseToPlane3D(pose);
      initialReprojRmsePx = pose.reprojRmsePx;

      targets.push({
        objectPointsMm,
        imagePointsPx: cornersPx,
        initialPose2D: { tx: 0, ty: 0, angleRad: 0 },
        sigmaPx: 1.0,
      });
      break;
    }

    case 'aruco_sheets': {
      if (anchor.sheets.length === 0) {
        throw new Error('Se necesita al menos una hoja ArUco detectada.');
      }
      const sheetSolves = anchor.sheets.map((sheet) => {
        const corr = extractSheetCorrespondences(sheet);
        if (corr.objectPointsMm.length < 4) {
          throw new Error(`Hoja ${sheet.template.name} tiene menos de 4 esquinas detectadas.`);
        }
        const pose = solvePlanarPose(camera, corr.objectPointsMm, corr.imagePointsPx);
        return { corr, pose };
      });

      if (sheetSolves.length === 1) {
        const s0 = sheetSolves[0]!;
        initialPlane = poseToPlane3D(s0.pose);
        initialReprojRmsePx = s0.pose.reprojRmsePx;
        targets.push({
          objectPointsMm: s0.corr.objectPointsMm,
          imagePointsPx: s0.corr.imagePointsPx,
          initialPose2D: { tx: 0, ty: 0, angleRad: 0 },
          sigmaPx: 0.5,
        });
      } else {
        // Fit a single common 3D plane across ALL 3D corners of all coplanar sheets via PCA!
        // With 2+ sheets spaced across a wall, this already leverages the long baseline.
        const allPts3D: Vec3[] = [];
        for (const s of sheetSolves) {
          for (const pt of s.corr.objectPointsMm) {
            const p3 = add3(mat3MulVec(s.pose.R, vec3(pt.x, pt.y, 0)), s.pose.t);
            allPts3D.push(p3);
          }
        }
        const pcaPlane = fitPlanePCA(allPts3D);
        // Align uAxis with the first sheet's X axis for intuitive grid orientation
        const firstU = mat3Col(sheetSolves[0]!.pose.R, 0);
        initialPlane = buildPlane3D(
          pcaPlane.normal,
          pcaPlane.distance,
          sheetSolves[0]!.pose.t,
          firstU,
        );

        for (const s of sheetSolves) {
          const initPose2D = projectTargetPoseToPlane(
            initialPlane,
            s.pose.t,
            mat3Col(s.pose.R, 0),
          );
          targets.push({
            objectPointsMm: s.corr.objectPointsMm,
            imagePointsPx: s.corr.imagePointsPx,
            initialPose2D: initPose2D,
            sigmaPx: 0.5,
          });
        }
      }
      break;
    }

    case 'vanishing_lines': {
      initialPlane = solvePlaneFromVanishingLines(
        camera,
        anchor.parallelLinesU,
        anchor.parallelLinesV,
        anchor.referenceDistance,
      );
      allDistances.unshift(anchor.referenceDistance);
      const dU = parallelLinesToDirection3D(
        camera,
        anchor.parallelLinesU[0],
        anchor.parallelLinesU[1],
      );
      const dV = parallelLinesToDirection3D(
        camera,
        anchor.parallelLinesV[0],
        anchor.parallelLinesV[1],
      );
      directionPriors.push(
        { direction: dU, sigmaRad: (0.5 * Math.PI) / 180 },
        { direction: dV, sigmaRad: (0.5 * Math.PI) / 180 },
      );
      break;
    }

    case 'derived_parallel': {
      initialPlane = deriveParallelPlane(anchor.parentPlane, anchor.offsetMm);
      break;
    }

    case 'derived_perpendicular': {
      initialPlane = derivePerpendicularPlane(
        camera,
        anchor.parentPlane,
        anchor.edgePoint1Px,
        anchor.edgePoint2Px,
      );
      // If user adds laser distances on a derived perpendicular wall, keep orthogonality to parent
      if (allDistances.length > 0) {
        const hasParentOrtho = orthogonalTo.some(
          (o) => o.referencePlane === anchor.parentPlane,
        );
        if (!hasParentOrtho) {
          directionPriors.push({
            direction: anchor.parentPlane.normal,
            sigmaRad: (0.1 * Math.PI) / 180,
          });
        }
      }
      break;
    }
  }

  // Decide whether joint LM refinement is needed:
  // - multiple coplanar sheets (M >= 2)
  // - any extra laser distances or orthogonality constraints
  const needsOptimization =
    targets.length >= 2 ||
    extraDistances.length > 0 ||
    orthogonalTo.length > 0 ||
    (anchor.type === 'vanishing_lines' && allDistances.length >= 2);

  let finalPlane = initialPlane;
  let reprojRmsePx = initialReprojRmsePx;
  let iterations = 0;

  if (needsOptimization) {
    const opt = optimizePlaneLM({
      camera,
      initialPlane,
      targets,
      distances: allDistances,
      orthogonalTo,
      directionPriors,
    });
    finalPlane = opt.plane;
    reprojRmsePx = opt.reprojRmsePx;
    iterations = opt.iterations;
  }

  const diagnostics = computeDiagnostics(camera, finalPlane, reprojRmsePx, allDistances);

  return {
    plane: finalPlane,
    diagnostics,
    iterations,
  };
}

/**
 * Fits a 3D plane to a point cloud via covariance PCA (smallest eigenvector = normal).
 */
function fitPlanePCA(points: readonly Vec3[]): { normal: Vec3; distance: number } {
  const n = points.length;
  let mx = 0;
  let my = 0;
  let mz = 0;
  for (const p of points) {
    mx += p.x;
    my += p.y;
    mz += p.z;
  }
  mx /= n;
  my /= n;
  mz /= n;

  let cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
  for (const p of points) {
    const dx = p.x - mx;
    const dy = p.y - my;
    const dz = p.z - mz;
    cxx += dx * dx;
    cxy += dx * dy;
    cxz += dx * dz;
    cyy += dy * dy;
    cyz += dy * dz;
    czz += dz * dz;
  }

  const cov = new Float64Array([
    cxx, cxy, cxz,
    cxy, cyy, cyz,
    cxz, cyz, czz,
  ]);
  const { eigenvectors } = jacobiEigenSymmetric(cov, 3);

  // Smallest eigenvalue is at column 2
  let normal = normalize3(
    vec3(eigenvectors[2]!, eigenvectors[5]!, eigenvectors[8]!),
  );
  let distance = dot3(normal, vec3(mx, my, mz));
  if (distance < 0) {
    normal = scale3(normal, -1);
    distance = -distance;
  }
  return { normal, distance };
}

function computeDiagnostics(
  camera: CameraModel,
  plane: Plane3D,
  reprojRmsePx: number | null,
  distances: readonly DistanceConstraint[],
): PlaneDiagnostics {
  const warnings: string[] = [];
  const laserResiduals: LaserResidual[] = [];
  let maxLaserErrorMm: number | null = null;

  for (const dc of distances) {
    const m = measureDistanceOnPlane(camera, plane, dc.p1Px, dc.p2Px);
    if (!m) {
      warnings.push(`La medida de control "${dc.label ?? dc.id ?? 'láser'}" no intersecta el plano.`);
      continue;
    }
    const errorMm = m.distMm - dc.lengthMm;
    laserResiduals.push({
      id: dc.id,
      label: dc.label,
      expectedMm: dc.lengthMm,
      computedMm: m.distMm,
      errorMm,
    });
    const absErr = Math.abs(errorMm);
    if (maxLaserErrorMm === null || absErr > maxLaserErrorMm) {
      maxLaserErrorMm = absErr;
    }
  }

  const viewingAngleDeg = computeViewingAngleDeg(plane);
  const mmPerPx = estimateMmPerPx(camera, plane);

  if (viewingAngleDeg > 65) {
    warnings.push(
      `Ángulo de vista muy rasante (${viewingAngleDeg.toFixed(1)}°). La precisión disminuye rápido en perspectiva extrema.`,
    );
  } else if (viewingAngleDeg > 50) {
    warnings.push(
      `Ángulo de vista oblicuo (${viewingAngleDeg.toFixed(1)}°). Considerá reforzar con medidas láser.`,
    );
  }

  if (reprojRmsePx !== null && reprojRmsePx > 2.5) {
    warnings.push(
      `Error de reproyección alto (${reprojRmsePx.toFixed(2)} px). Revisá el perfil de cámara o si el plano es realmente plano.`,
    );
  }

  if (maxLaserErrorMm !== null && maxLaserErrorMm > 10) {
    warnings.push(
      `Discrepancia alta con medida láser (${maxLaserErrorMm.toFixed(1)} mm). Verificá que los puntos estén sobre el mismo plano y la medida sea correcta.`,
    );
  }

  let confidence: 'high' | 'medium' | 'low' = 'high';
  if (
    viewingAngleDeg > 65 ||
    (reprojRmsePx !== null && reprojRmsePx > 3.0) ||
    (maxLaserErrorMm !== null && maxLaserErrorMm > 12)
  ) {
    confidence = 'low';
  } else if (
    viewingAngleDeg > 45 ||
    (reprojRmsePx !== null && reprojRmsePx > 1.2) ||
    (maxLaserErrorMm !== null && maxLaserErrorMm > 4)
  ) {
    confidence = 'medium';
  }

  return {
    reprojRmsePx,
    laserResiduals,
    maxLaserErrorMm,
    viewingAngleDeg,
    mmPerPx,
    confidence,
    warnings,
  };
}

/**
 * Helper: computes the 3D distance from camera optical center to the centroid of a sheet/plane.
 */
export function distanceFromCameraToPoint(p: Vec3): number {
  return Math.hypot(p.x, p.y, p.z);
}

/**
 * Helper: projects an arbitrary 3D point orthogonally onto a Plane3D.
 */
export function projectPointOntoPlane(plane: Plane3D, p: Vec3): Vec3 {
  const err = dot3(plane.normal, p) - plane.distance;
  return sub3(p, scale3(plane.normal, err));
}
