import { pixelToNormalizedRay } from '../camera/model.ts';
import type { CameraModel, DistanceConstraint, Plane3D, Point2D, Vec3 } from '../types.ts';
import { cross3, dist3, dot3, norm3, normalize3, scale3 } from './linalg.ts';
import { buildPlane3D } from './plane.ts';

/**
 * Computes the 3D direction vector (unit length in camera coordinates) corresponding to
 * two segments observed in image pixels that are parallel in 3D space.
 *
 * Works cleanly even when the lines are parallel in the image (frontal view, vanishing point at infinity)
 * because homogeneous cross-product in normalized rays directly gives the 3D direction without dividing by w!
 */
export function parallelLinesToDirection3D(
  camera: CameraModel,
  seg1: readonly [Point2D, Point2D],
  seg2: readonly [Point2D, Point2D],
): Vec3 {
  const r1a = pixelToNormalizedRay(camera, seg1[0]);
  const r1b = pixelToNormalizedRay(camera, seg1[1]);
  const r2a = pixelToNormalizedRay(camera, seg2[0]);
  const r2b = pixelToNormalizedRay(camera, seg2[1]);

  // Interpretation plane normals (lines in normalized camera plane)
  const l1 = cross3(r1a, r1b);
  const l2 = cross3(r2a, r2b);
  if (norm3(l1) < 1e-10 || norm3(l2) < 1e-10) {
    throw new Error('Los puntos de una recta paralela son demasiado cercanos.');
  }

  // Intersection of the two interpretation planes = 3D direction of the parallel lines!
  const dir = cross3(l1, l2);
  if (norm3(dir) < 1e-10) {
    throw new Error('Las dos rectas son colineales y no definen un punto de fuga.');
  }

  return normalize3(dir);
}

/**
 * Solves a 3D plane without any ArUco markers using:
 * - Two segments parallel along direction U (e.g. horizontal edges on a wall)
 * - Two segments parallel along direction V (e.g. vertical edges on the same wall)
 * - One known real-world distance (e.g. laser measurement) lying on that plane.
 */
export function solvePlaneFromVanishingLines(
  camera: CameraModel,
  parallelLinesU: readonly [readonly [Point2D, Point2D], readonly [Point2D, Point2D]],
  parallelLinesV: readonly [readonly [Point2D, Point2D], readonly [Point2D, Point2D]],
  referenceDistance: DistanceConstraint,
): Plane3D {
  const dU = parallelLinesToDirection3D(camera, parallelLinesU[0], parallelLinesU[1]);
  const dV = parallelLinesToDirection3D(camera, parallelLinesV[0], parallelLinesV[1]);

  const rawN = cross3(dU, dV);
  if (norm3(rawN) < 1e-4) {
    throw new Error('Las direcciones U y V son casi paralelas y no definen un plano.');
  }

  let normal = normalize3(rawN);

  const ray1 = pixelToNormalizedRay(camera, referenceDistance.p1Px);
  const ray2 = pixelToNormalizedRay(camera, referenceDistance.p2Px);

  // Orient normal so the reference points lie in front of the camera (dot(normal, ray) > 0)
  const midRay = { x: (ray1.x + ray2.x) / 2, y: (ray1.y + ray2.y) / 2, z: 1 };
  if (dot3(normal, midRay) < 0) {
    normal = scale3(normal, -1);
  }

  const denom1 = dot3(normal, ray1);
  const denom2 = dot3(normal, ray2);
  if (denom1 <= 1e-6 || denom2 <= 1e-6) {
    throw new Error('Los puntos de la medida de referencia quedan detrás o en el horizonte del plano.');
  }

  // Points on unit-distance plane (d = 1)
  const q1 = scale3(ray1, 1 / denom1);
  const q2 = scale3(ray2, 1 / denom2);
  const unitDist = dist3(q1, q2);
  if (unitDist < 1e-9) {
    throw new Error('Los dos puntos de la medida de referencia coinciden.');
  }

  const distance = referenceDistance.lengthMm / unitDist;
  const p1_3D = scale3(q1, distance);

  return buildPlane3D(normal, distance, p1_3D, dU);
}
