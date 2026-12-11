import { pixelToNormalizedRay } from '../camera/model.ts';
import type { CameraModel, Mat3, Plane3D, Point2D, Vec3 } from '../types.ts';
import {
  add3,
  computeHomographyDLT,
  cross3,
  dot3,
  mat3Col,
  mat3FromCols,
  mat3Mul,
  mat3MulVec,
  norm3,
  normalize3,
  projectToSO3,
  scale3,
  solveLinearSystem,
  vec3,
} from './linalg.ts';

export interface PlanarPose {
  /** Rotation matrix mapping plane-local (X, Y, 0) to camera frame. Columns are [uAxis, vAxis, n]. */
  readonly R: Mat3;
  /** Translation vector (position of plane local origin (0,0) in camera coordinates, mm). */
  readonly t: Vec3;
  /** Reprojection RMSE in undistorted pixels. */
  readonly reprojRmsePx: number;
}

/**
 * Estimates the 3D pose (R, t) of a planar target from N >= 4 correspondences
 * between known 2D coordinates on the plane (mm) and observed distorted image pixels.
 *
 * Pipeline:
 * 1. Undistort observed pixels to normalized camera rays.
 * 2. Compute normalized DLT homography H: (X_mm, Y_mm) -> (x_n, y_n).
 * 3. Decompose H into [r1, r2, r3] ∈ SO(3) + t (ensuring t.z > 0).
 * 4. Refine via 6-DoF Levenberg-Marquardt minimizing reprojection error in undistorted pixels.
 * 5. Also test the plane-reflection ambiguity candidate (IPPE-like) and return the global minimum.
 */
export function solvePlanarPose(
  camera: CameraModel,
  objectPointsMm: readonly Point2D[],
  imagePointsPx: readonly Point2D[],
): PlanarPose {
  const n = objectPointsMm.length;
  if (n < 4 || imagePointsPx.length !== n) {
    throw new Error(`solvePlanarPose requires >= 4 correspondences (got ${n}).`);
  }

  const normRays = imagePointsPx.map((px) => pixelToNormalizedRay(camera, px));
  const normPts2D = normRays.map((r) => ({ x: r.x, y: r.y }));

  const H = computeHomographyDLT(objectPointsMm, normPts2D);

  // Decompose H = s * [r1 | r2 | t]
  const h1 = mat3Col(H, 0);
  const h2 = mat3Col(H, 1);
  const h3 = mat3Col(H, 2);

  const n1 = norm3(h1);
  const n2 = norm3(h2);
  if (n1 < 1e-12 || n2 < 1e-12) {
    throw new Error('Degenerate homography during planar pose estimation.');
  }

  let scale = 1 / Math.sqrt(n1 * n2);
  if (h3.z * scale < 0) {
    scale = -scale;
  }

  const r1Raw = scale3(h1, scale);
  const r2Raw = scale3(h2, scale);
  const r3Raw = cross3(r1Raw, r2Raw);
  const R0 = projectToSO3(mat3FromCols(r1Raw, r2Raw, r3Raw));
  const t0 = scale3(h3, scale);

  const sol1 = refinePoseLM(camera, objectPointsMm, normPts2D, R0, t0);

  // Check reflected-normal ambiguity candidate (Schweighofer-Pinz / IPPE second branch):
  // Reflect the plane normal across the viewing ray to the target centroid.
  let cx = 0;
  let cy = 0;
  for (const p of objectPointsMm) {
    cx += p.x;
    cy += p.y;
  }
  cx /= n;
  cy /= n;
  const centroidCam = add3(
    mat3MulVec(sol1.R, vec3(cx, cy, 0)),
    sol1.t,
  );
  const viewDir = normalize3(centroidCam);
  // Reflection across viewDir: R_ref = (2 * v v^T - I) * R
  const reflectVec = (w: Vec3): Vec3 => {
    const dv = 2 * dot3(w, viewDir);
    return vec3(dv * viewDir.x - w.x, dv * viewDir.y - w.y, dv * viewDir.z - w.z);
  };
  const c0Ref = reflectVec(mat3Col(sol1.R, 0));
  const c1Ref = reflectVec(mat3Col(sol1.R, 1));
  // Ensure proper right-handed rotation by keeping normal = c0Ref × c1Ref
  const Ralt = projectToSO3(mat3FromCols(scale3(c0Ref, -1), scale3(c1Ref, -1), cross3(c0Ref, c1Ref)));
  // Place centroid at same 3D position for initial guess
  const rotCentroid = mat3MulVec(Ralt, vec3(cx, cy, 0));
  const tAlt = vec3(
    centroidCam.x - rotCentroid.x,
    centroidCam.y - rotCentroid.y,
    centroidCam.z - rotCentroid.z,
  );

  let best = sol1;
  if (tAlt.z > 1e-3) {
    const sol2 = refinePoseLM(camera, objectPointsMm, normPts2D, Ralt, tAlt);
    if (sol2.reprojRmsePx < sol1.reprojRmsePx - 1e-6) {
      best = sol2;
    }
  }

  return best;
}

/**
 * Converts a PlanarPose (R, t) into our canonical Plane3D representation.
 */
export function poseToPlane3D(pose: PlanarPose): Plane3D {
  const uAxis = normalize3(mat3Col(pose.R, 0));
  const vAxis = normalize3(mat3Col(pose.R, 1));
  let normal = normalize3(mat3Col(pose.R, 2));
  let distance = dot3(normal, pose.t);

  if (distance < 0) {
    normal = scale3(normal, -1);
    distance = -distance;
  }

  return {
    normal,
    distance,
    origin: pose.t,
    uAxis,
    vAxis,
  };
}

/**
 * Rodrigues rotation matrix from small/arbitrary rotation vector w = (wx, wy, wz).
 */
export function rodrigues(w: Vec3): Mat3 {
  const theta = norm3(w);
  if (theta < 1e-12) {
    return [
      1, -w.z, w.y,
      w.z, 1, -w.x,
      -w.y, w.x, 1,
    ];
  }
  const kx = w.x / theta;
  const ky = w.y / theta;
  const kz = w.z / theta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const omc = 1 - c;

  return [
    c + kx * kx * omc,      kx * ky * omc - kz * s, kx * kz * omc + ky * s,
    ky * kx * omc + kz * s, c + ky * ky * omc,      ky * kz * omc - kx * s,
    kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc,
  ];
}

/**
 * 6-DoF Levenberg-Marquardt refinement of planar pose (R, t) minimizing
 * reprojection error in undistorted pixels:
 *   r_x = fx * (Xc / Zc - x_obs)
 *   r_y = fy * (Yc / Zc - y_obs)
 */
function refinePoseLM(
  camera: CameraModel,
  objectPointsMm: readonly Point2D[],
  normPtsObs: readonly Point2D[],
  Rinit: Mat3,
  tinit: Vec3,
  maxIterations = 30,
): PlanarPose {
  const n = objectPointsMm.length;
  const fx = camera.intrinsics.fx;
  const fy = camera.intrinsics.fy;

  let R = Rinit;
  let t = tinit;
  let lambda = 1e-3;

  const evalCostAndRmse = (Rm: Mat3, tv: Vec3): { cost: number; rmse: number; valid: boolean } => {
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      const p = objectPointsMm[i]!;
      const obs = normPtsObs[i]!;
      const xc = Rm[0] * p.x + Rm[1] * p.y + tv.x;
      const yc = Rm[3] * p.x + Rm[4] * p.y + tv.y;
      const zc = Rm[6] * p.x + Rm[7] * p.y + tv.z;
      if (zc <= 1e-3) return { cost: Infinity, rmse: Infinity, valid: false };
      const ex = fx * (xc / zc - obs.x);
      const ey = fy * (yc / zc - obs.y);
      sumSq += ex * ex + ey * ey;
    }
    return { cost: sumSq, rmse: Math.sqrt(sumSq / n), valid: true };
  };

  let current = evalCostAndRmse(R, t);

  for (let iter = 0; iter < maxIterations; iter++) {
    // Build normal equations J^T J (6x6) and -J^T r (6)
    const JtJ = new Float64Array(36);
    const negJtr = new Float64Array(6);

    for (let i = 0; i < n; i++) {
      const p = objectPointsMm[i]!;
      const obs = normPtsObs[i]!;
      // Point in camera frame: P = R * [px, py, 0]^T + t
      const rx = R[0] * p.x + R[1] * p.y;
      const ry = R[3] * p.x + R[4] * p.y;
      const rz = R[6] * p.x + R[7] * p.y;

      const xc = rx + t.x;
      const yc = ry + t.y;
      const zc = rz + t.z;
      const invZ = 1 / zc;
      const invZ2 = invZ * invZ;

      const ex = fx * (xc * invZ - obs.x);
      const ey = fy * (yc * invZ - obs.y);

      // Left-perturbation: R_new = exp([w]x) * R, so dP/dw = -[P_rot]x
      // P_rot = (rx, ry, rz)
      // d(xc, yc, zc)/dw = [ 0,   rz, -ry;
      //                     -rz,  0,   rx;
      //                      ry, -rx,  0 ]
      // d(xc, yc, zc)/dt = I_3
      const dux_dx = fx * invZ;
      const dux_dz = -fx * xc * invZ2;
      const duy_dy = fy * invZ;
      const duy_dz = -fy * yc * invZ2;

      const jx0 = dux_dz * ry;
      const jx1 = dux_dx * rz - dux_dz * rx;
      const jx2 = -dux_dx * ry;
      const jx3 = dux_dx;
      const jx4 = 0;
      const jx5 = dux_dz;

      const jy0 = -duy_dy * rz + duy_dz * ry;
      const jy1 = -duy_dz * rx;
      const jy2 = duy_dy * rx;
      const jy3 = 0;
      const jy4 = duy_dy;
      const jy5 = duy_dz;

      const jx = [jx0, jx1, jx2, jx3, jx4, jx5];
      const jy = [jy0, jy1, jy2, jy3, jy4, jy5];

      for (let a = 0; a < 6; a++) {
        negJtr[a] = negJtr[a]! - (jx[a]! * ex + jy[a]! * ey);
        for (let b = a; b < 6; b++) {
          JtJ[a * 6 + b] = JtJ[a * 6 + b]! + jx[a]! * jx[b]! + jy[a]! * jy[b]!;
        }
      }
    }

    for (let a = 0; a < 6; a++) {
      for (let b = 0; b < a; b++) {
        JtJ[a * 6 + b] = JtJ[b * 6 + a]!;
      }
    }

    let accepted = false;
    for (let attempt = 0; attempt < 8; attempt++) {
      const A = new Float64Array(JtJ);
      for (let a = 0; a < 6; a++) {
        const diag = A[a * 6 + a]!;
        A[a * 6 + a] = diag + lambda * (diag > 1e-8 ? diag : 1);
      }

      const delta = solveLinearSystem(A, negJtr, 6);
      if (!delta) {
        lambda *= 10;
        continue;
      }

      const dR = rodrigues(vec3(delta[0]!, delta[1]!, delta[2]!));
      const Rnext = projectToSO3(mat3Mul(dR, R));
      const tnext = vec3(t.x + delta[3]!, t.y + delta[4]!, t.z + delta[5]!);

      const next = evalCostAndRmse(Rnext, tnext);
      if (next.valid && next.cost < current.cost) {
        const relImprovement = (current.cost - next.cost) / (current.cost + 1e-12);
        R = Rnext;
        t = tnext;
        current = next;
        lambda = Math.max(lambda * 0.3, 1e-9);
        accepted = true;
        if (relImprovement < 1e-11 && current.rmse < 1e-9) {
          return { R, t, reprojRmsePx: current.rmse };
        }
        break;
      } else {
        lambda = Math.min(lambda * 5, 1e9);
      }
    }

    if (!accepted) break;
  }

  return { R, t, reprojRmsePx: current.rmse };
}
