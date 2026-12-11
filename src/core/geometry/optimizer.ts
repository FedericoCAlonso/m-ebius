import { pixelToNormalizedRay } from '../camera/model.ts';
import type {
  CameraModel,
  DistanceConstraint,
  OrthogonalityConstraint,
  Plane3D,
  Point2D,
  Vec3,
} from '../types.ts';
import {
  add3,
  cross3,
  dist3,
  dot3,
  mat3MulVec,
  norm3,
  normalize3,
  scale3,
  solveLinearSystem,
  sub3,
} from './linalg.ts';
import { intersectRayWithPlane, point3DToPlane2D } from './plane.ts';
import { rodrigues } from './pose.ts';

export interface RigidPlanarTarget {
  /** Local 2D coordinates (mm) of the rigid pattern (e.g. 16 ArUco corners or 4 rectangle corners). */
  readonly objectPointsMm: readonly Point2D[];
  /** Corresponding observed (distorted) image pixels. */
  readonly imagePointsPx: readonly Point2D[];
  /** Initial 2D pose of this target inside the initial plane frame. */
  readonly initialPose2D: TargetPose2D;
  /** Assumed pixel measurement std-dev (default 0.5 px for subpix ArUco, 1.0 px for manual clicks). */
  readonly sigmaPx?: number;
}

export interface TargetPose2D {
  readonly tx: number;
  readonly ty: number;
  readonly angleRad: number;
}

export interface DirectionPrior {
  /** 3D direction expected to lie IN the plane (dot(n, dir) = 0). */
  readonly direction: Vec3;
  readonly sigmaRad?: number;
}

export interface PlaneOptimizationInput {
  readonly camera: CameraModel;
  readonly initialPlane: Plane3D;
  readonly targets?: readonly RigidPlanarTarget[];
  readonly distances?: readonly DistanceConstraint[];
  readonly orthogonalTo?: readonly OrthogonalityConstraint[];
  readonly directionPriors?: readonly DirectionPrior[];
  readonly maxIterations?: number;
}

export interface PlaneOptimizationResult {
  readonly plane: Plane3D;
  readonly targetPoses: readonly TargetPose2D[];
  readonly reprojRmsePx: number | null;
  readonly iterations: number;
}

interface PreparedTarget {
  readonly objectPointsMm: readonly Point2D[];
  readonly normRays: readonly Point2D[];
  readonly invSigmaPx: number;
}

interface PreparedDistance {
  readonly ray1: Vec3;
  readonly ray2: Vec3;
  readonly lengthMm: number;
  readonly invSigmaMm: number;
}

interface PreparedOrtho {
  readonly refNormal: Vec3;
  readonly invSigma: number;
}

/**
 * Perturbs a Plane3D by tangent normal offsets (du, dv) and distance offset dd.
 * Preserves exact unit normal, right-handed orthonormality, and smooth frame transport.
 */
function perturbPlane(base: Plane3D, du: number, dv: number, dd: number): Plane3D | null {
  const newDist = base.distance + dd;
  if (newDist <= 1e-3) return null;

  const rawN = add3(base.normal, add3(scale3(base.uAxis, du), scale3(base.vAxis, dv)));
  const nNew = normalize3(rawN);

  // Minimal rotation aligning base.normal -> nNew
  const rotAxis = cross3(base.normal, nNew);
  const sinA = norm3(rotAxis);
  let uNew = base.uAxis;
  let vNew = base.vAxis;
  if (sinA > 1e-12) {
    const cosA = Math.min(1, Math.max(-1, dot3(base.normal, nNew)));
    const angle = Math.atan2(sinA, cosA);
    const R = rodrigues(scale3(rotAxis, angle / sinA));
    uNew = normalize3(mat3MulVec(R, base.uAxis));
    vNew = normalize3(cross3(nNew, uNew));
  }

  // Project base.origin onto the perturbed plane
  const err = dot3(nNew, base.origin) - newDist;
  const originNew = sub3(base.origin, scale3(nNew, err));

  return {
    normal: nNew,
    distance: newDist,
    origin: originNew,
    uAxis: uNew,
    vAxis: vNew,
  };
}

/**
 * Computes initial 2D pose (tx, ty, angleRad) of a target given its initial 3D origin and uAxis
 * projected into `plane`.
 */
export function projectTargetPoseToPlane(
  plane: Plane3D,
  targetOrigin3D: Vec3,
  targetUAxis3D: Vec3,
): TargetPose2D {
  const pos2D = point3DToPlane2D(plane, targetOrigin3D);
  const cu = dot3(targetUAxis3D, plane.uAxis);
  const cv = dot3(targetUAxis3D, plane.vAxis);
  const angleRad = Math.atan2(cv, cu);
  return { tx: pos2D.x, ty: pos2D.y, angleRad };
}

/**
 * Joint Levenberg-Marquardt optimizer for a 3D plane (3 DoF) + M rigid coplanar targets (3M DoF).
 *
 * Simultaneously minimizes weighted residuals from:
 * - Reprojection error of all target corners (e.g. 16 corners per ArUco sheet or 4 rectangle corners)
 * - Known real-world distances (e.g. laser measurements on the plane)
 * - Orthogonality constraints against reference planes
 * - Optional vanishing-line direction priors
 */
export function optimizePlaneLM(input: PlaneOptimizationInput): PlaneOptimizationResult {
  const { camera, initialPlane } = input;
  const fx = camera.intrinsics.fx;
  const fy = camera.intrinsics.fy;
  const maxIterations = input.maxIterations ?? 40;

  const rawTargets = input.targets ?? [];
  const rawDistances = input.distances ?? [];
  const rawOrthos = input.orthogonalTo ?? [];
  const rawDirs = input.directionPriors ?? [];

  const targets: PreparedTarget[] = rawTargets.map((t) => ({
    objectPointsMm: t.objectPointsMm,
    normRays: t.imagePointsPx.map((px) => {
      const r = pixelToNormalizedRay(camera, px);
      return { x: r.x, y: r.y };
    }),
    invSigmaPx: 1 / (t.sigmaPx ?? 0.5),
  }));

  const distances: PreparedDistance[] = rawDistances.map((d) => ({
    ray1: pixelToNormalizedRay(camera, d.p1Px),
    ray2: pixelToNormalizedRay(camera, d.p2Px),
    lengthMm: d.lengthMm,
    invSigmaMm: 1 / (d.sigmaMm ?? 1.5),
  }));

  const orthos: PreparedOrtho[] = rawOrthos.map((o) => {
    const sigmaRad = ((o.sigmaDeg ?? 0.3) * Math.PI) / 180;
    return {
      refNormal: o.referencePlane.normal,
      invSigma: 1 / Math.sin(sigmaRad),
    };
  });

  const dirPriors: PreparedOrtho[] = rawDirs.map((dp) => ({
    refNormal: normalize3(dp.direction),
    invSigma: 1 / (dp.sigmaRad ?? ((0.5 * Math.PI) / 180)),
  }));

  const M = targets.length;
  const numParams = 3 + 3 * M;

  let totalTargetPts = 0;
  for (const t of targets) totalTargetPts += t.objectPointsMm.length;
  const numResiduals = totalTargetPts * 2 + distances.length + orthos.length + dirPriors.length;

  // Nothing to optimize if underconstrained or no extra constraints
  if (numResiduals < numParams) {
    const reproj = computeTargetRmsePx(camera, initialPlane, targets, rawTargets.map((t) => t.initialPose2D));
    return {
      plane: initialPlane,
      targetPoses: rawTargets.map((t) => t.initialPose2D),
      reprojRmsePx: reproj,
      iterations: 0,
    };
  }

  let currentPlane = initialPlane;
  let currentPoses: TargetPose2D[] = rawTargets.map((t) => ({ ...t.initialPose2D }));

  const evalResiduals = (
    basePlane: Plane3D,
    basePoses: readonly TargetPose2D[],
    delta: Float64Array,
  ): Float64Array | null => {
    const plane = perturbPlane(basePlane, delta[0]!, delta[1]!, delta[2]!);
    if (!plane) return null;

    const r = new Float64Array(numResiduals);
    let idx = 0;

    // 1. Target reprojection residuals
    for (let k = 0; k < M; k++) {
      const target = targets[k]!;
      const pose = basePoses[k]!;
      const tx = pose.tx + delta[3 + 3 * k]!;
      const ty = pose.ty + delta[3 + 3 * k + 1]!;
      const ang = pose.angleRad + delta[3 + 3 * k + 2]!;
      const c = Math.cos(ang);
      const s = Math.sin(ang);

      for (let i = 0; i < target.objectPointsMm.length; i++) {
        const pt = target.objectPointsMm[i]!;
        const obs = target.normRays[i]!;
        const uLocal = tx + c * pt.x - s * pt.y;
        const vLocal = ty + s * pt.x + c * pt.y;

        const px = plane.origin.x + uLocal * plane.uAxis.x + vLocal * plane.vAxis.x;
        const py = plane.origin.y + uLocal * plane.uAxis.y + vLocal * plane.vAxis.y;
        const pz = plane.origin.z + uLocal * plane.uAxis.z + vLocal * plane.vAxis.z;
        if (pz <= 1e-3) return null;

        r[idx++] = fx * (px / pz - obs.x) * target.invSigmaPx;
        r[idx++] = fy * (py / pz - obs.y) * target.invSigmaPx;
      }
    }

    // 2. Laser / real distance residuals
    for (let j = 0; j < distances.length; j++) {
      const dc = distances[j]!;
      const p1 = intersectRayWithPlane(dc.ray1, plane);
      const p2 = intersectRayWithPlane(dc.ray2, plane);
      if (!p1 || !p2) return null;
      r[idx++] = (dist3(p1, p2) - dc.lengthMm) * dc.invSigmaMm;
    }

    // 3. Orthogonality residuals
    for (let m = 0; m < orthos.length; m++) {
      const oc = orthos[m]!;
      r[idx++] = dot3(plane.normal, oc.refNormal) * oc.invSigma;
    }

    // 4. Direction priors
    for (let m = 0; m < dirPriors.length; m++) {
      const dp = dirPriors[m]!;
      r[idx++] = dot3(plane.normal, dp.refNormal) * dp.invSigma;
    }

    return r;
  };

  const sumSquares = (r: Float64Array): number => {
    let s = 0;
    for (let i = 0; i < r.length; i++) s += r[i]! * r[i]!;
    return s;
  };

  const zero = new Float64Array(numParams);
  let rCurr = evalResiduals(currentPlane, currentPoses, zero);
  if (!rCurr) {
    return {
      plane: currentPlane,
      targetPoses: currentPoses,
      reprojRmsePx: null,
      iterations: 0,
    };
  }
  let costCurr = sumSquares(rCurr);
  let lambda = 1e-3;
  let iterationsDone = 0;

  // Finite-difference step sizes matched to parameter units
  const eps = new Float64Array(numParams);
  eps[0] = 1e-6; // du (rad)
  eps[1] = 1e-6; // dv (rad)
  eps[2] = 1e-3; // dd (mm)
  for (let k = 0; k < M; k++) {
    eps[3 + 3 * k] = 1e-3;     // tx (mm)
    eps[3 + 3 * k + 1] = 1e-3; // ty (mm)
    eps[3 + 3 * k + 2] = 1e-6; // angle (rad)
  }

  const J = new Float64Array(numResiduals * numParams);
  const JtJ = new Float64Array(numParams * numParams);
  const negJtr = new Float64Array(numParams);
  const stepProbe = new Float64Array(numParams);

  for (let iter = 0; iter < maxIterations; iter++) {
    iterationsDone = iter + 1;

    // Central finite-difference Jacobian
    let jacobianValid = true;
    for (let col = 0; col < numParams; col++) {
      const h = eps[col]!;
      stepProbe.fill(0);
      stepProbe[col] = h;
      const rPlus = evalResiduals(currentPlane, currentPoses, stepProbe);
      stepProbe[col] = -h;
      const rMinus = evalResiduals(currentPlane, currentPoses, stepProbe);
      if (!rPlus || !rMinus) {
        jacobianValid = false;
        break;
      }
      const inv2h = 1 / (2 * h);
      for (let row = 0; row < numResiduals; row++) {
        J[row * numParams + col] = (rPlus[row]! - rMinus[row]!) * inv2h;
      }
    }
    if (!jacobianValid) break;

    JtJ.fill(0);
    negJtr.fill(0);

    for (let row = 0; row < numResiduals; row++) {
      const rVal = rCurr[row]!;
      const rowOff = row * numParams;
      for (let a = 0; a < numParams; a++) {
        const ja = J[rowOff + a]!;
        negJtr[a] = negJtr[a]! - ja * rVal;
        for (let b = a; b < numParams; b++) {
          JtJ[a * numParams + b] = JtJ[a * numParams + b]! + ja * J[rowOff + b]!;
        }
      }
    }
    for (let a = 0; a < numParams; a++) {
      for (let b = 0; b < a; b++) {
        JtJ[a * numParams + b] = JtJ[b * numParams + a]!;
      }
    }

    let accepted = false;
    for (let attempt = 0; attempt < 10; attempt++) {
      const A = new Float64Array(JtJ);
      for (let a = 0; a < numParams; a++) {
        const diag = A[a * numParams + a]!;
        A[a * numParams + a] = diag + lambda * (diag > 1e-8 ? diag : 1);
      }

      const delta = solveLinearSystem(A, negJtr, numParams);
      if (!delta) {
        lambda *= 10;
        continue;
      }

      const rNext = evalResiduals(currentPlane, currentPoses, delta);
      if (rNext) {
        const costNext = sumSquares(rNext);
        if (costNext < costCurr) {
          const relImp = (costCurr - costNext) / (costCurr + 1e-12);
          const nextPlane = perturbPlane(currentPlane, delta[0]!, delta[1]!, delta[2]!);
          if (nextPlane) {
            currentPlane = nextPlane;
            currentPoses = currentPoses.map((pose, k) => ({
              tx: pose.tx + delta[3 + 3 * k]!,
              ty: pose.ty + delta[3 + 3 * k + 1]!,
              angleRad: pose.angleRad + delta[3 + 3 * k + 2]!,
            }));
            rCurr = rNext;
            costCurr = costNext;
            lambda = Math.max(lambda * 0.3, 1e-9);
            accepted = true;
            if (relImp < 1e-10) {
              const reproj = computeTargetRmsePx(camera, currentPlane, targets, currentPoses);
              return {
                plane: currentPlane,
                targetPoses: currentPoses,
                reprojRmsePx: reproj,
                iterations: iterationsDone,
              };
            }
            break;
          }
        }
      }
      lambda = Math.min(lambda * 5, 1e10);
    }

    if (!accepted) break;
  }

  const reproj = computeTargetRmsePx(camera, currentPlane, targets, currentPoses);
  return {
    plane: currentPlane,
    targetPoses: currentPoses,
    reprojRmsePx: reproj,
    iterations: iterationsDone,
  };
}

function computeTargetRmsePx(
  camera: CameraModel,
  plane: Plane3D,
  targets: readonly PreparedTarget[],
  poses: readonly TargetPose2D[],
): number | null {
  let count = 0;
  let sumSq = 0;
  const fx = camera.intrinsics.fx;
  const fy = camera.intrinsics.fy;

  for (let k = 0; k < targets.length; k++) {
    const t = targets[k]!;
    const p = poses[k]!;
    const c = Math.cos(p.angleRad);
    const s = Math.sin(p.angleRad);

    for (let i = 0; i < t.objectPointsMm.length; i++) {
      const pt = t.objectPointsMm[i]!;
      const obs = t.normRays[i]!;
      const uLocal = p.tx + c * pt.x - s * pt.y;
      const vLocal = p.ty + s * pt.x + c * pt.y;

      const px = plane.origin.x + uLocal * plane.uAxis.x + vLocal * plane.vAxis.x;
      const py = plane.origin.y + uLocal * plane.uAxis.y + vLocal * plane.vAxis.y;
      const pz = plane.origin.z + uLocal * plane.uAxis.z + vLocal * plane.vAxis.z;
      if (pz <= 1e-3) return null;

      const ex = fx * (px / pz - obs.x);
      const ey = fy * (py / pz - obs.y);
      sumSq += ex * ex + ey * ey;
      count++;
    }
  }

  return count > 0 ? Math.sqrt(sumSq / count) : null;
}
