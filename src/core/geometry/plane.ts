import { pixelToNormalizedRay, projectPoint } from '../camera/model.ts';
import type { CameraModel, Plane3D, Point2D, Vec3 } from '../types.ts';
import {
  add3,
  cross3,
  dist3,
  dot3,
  norm3,
  normalize3,
  scale3,
  sub3,
  vec3,
} from './linalg.ts';

/**
 * Ensures canonical plane orientation (distance > 0, unit normal, right-handed orthonormal frame).
 */
export function buildPlane3D(
  rawNormal: Vec3,
  rawDistance: number,
  preferredOrigin?: Vec3,
  preferredU?: Vec3,
): Plane3D {
  let n = normalize3(rawNormal);
  let d = rawDistance;
  if (d < 0) {
    n = scale3(n, -1);
    d = -d;
  }
  if (d < 1e-6) {
    throw new Error('Plane passes through the camera optical center (distance ~ 0).');
  }

  // Project preferredOrigin onto the plane if provided, else use closest point d * n
  let origin: Vec3;
  if (preferredOrigin) {
    const signedErr = dot3(n, preferredOrigin) - d;
    origin = sub3(preferredOrigin, scale3(n, signedErr));
  } else {
    origin = scale3(n, d);
  }

  // Build orthonormal uAxis perpendicular to n
  let uCandidate: Vec3;
  if (preferredU) {
    const proj = sub3(preferredU, scale3(n, dot3(preferredU, n)));
    uCandidate = norm3(proj) > 1e-9 ? proj : fallbackPerpendicular(n);
  } else {
    uCandidate = fallbackPerpendicular(n);
  }
  const uAxis = normalize3(uCandidate);
  // vAxis = cross(n, uAxis) or cross(uAxis, n); choose so image-down roughly matches +v for frontal planes
  const vAxis = normalize3(cross3(n, uAxis));

  return { normal: n, distance: d, origin, uAxis, vAxis };
}

function fallbackPerpendicular(n: Vec3): Vec3 {
  // Prefer camera +X projected onto the plane
  const xProj = sub3(vec3(1, 0, 0), scale3(n, n.x));
  if (norm3(xProj) > 0.2) return xProj;
  return sub3(vec3(0, 1, 0), scale3(n, n.y));
}

/**
 * Intersects a ray starting at the camera origin (0,0,0) with direction `ray`
 * against `plane` (dot(normal, P) = distance).
 * Returns null if the ray is parallel to the plane or intersects behind the camera.
 */
export function intersectRayWithPlane(ray: Vec3, plane: Plane3D): Vec3 | null {
  const denom = dot3(plane.normal, ray);
  if (Math.abs(denom) < 1e-9) return null;
  const t = plane.distance / denom;
  if (t <= 1e-6) return null;
  return scale3(ray, t);
}

/**
 * Unprojects an observed image pixel onto a 3D plane (returns camera-frame 3D coordinates in mm).
 */
export function pixelToPlane3D(
  camera: CameraModel,
  plane: Plane3D,
  pixel: Point2D,
): Vec3 | null {
  const ray = pixelToNormalizedRay(camera, pixel);
  return intersectRayWithPlane(ray, plane);
}

/**
 * Unprojects an observed image pixel onto the local 2D coordinate system (X_mm, Y_mm) of `plane`.
 */
export function pixelToPlane2D(
  camera: CameraModel,
  plane: Plane3D,
  pixel: Point2D,
): Point2D | null {
  const p3 = pixelToPlane3D(camera, plane, pixel);
  if (!p3) return null;
  return point3DToPlane2D(plane, p3);
}

/**
 * Converts a 3D point lying on `plane` to local 2D coordinates (mm).
 */
export function point3DToPlane2D(plane: Plane3D, p3: Vec3): Point2D {
  const rel = sub3(p3, plane.origin);
  return {
    x: dot3(rel, plane.uAxis),
    y: dot3(rel, plane.vAxis),
  };
}

/**
 * Converts local 2D coordinates (mm) on `plane` to 3D camera coordinates (mm).
 */
export function plane2DTo3D(plane: Plane3D, pt2d: Point2D): Vec3 {
  return add3(
    plane.origin,
    add3(scale3(plane.uAxis, pt2d.x), scale3(plane.vAxis, pt2d.y)),
  );
}

/**
 * Projects a local 2D coordinate (mm) on `plane` back into distorted image pixels.
 */
export function plane2DToPixel(
  camera: CameraModel,
  plane: Plane3D,
  pt2d: Point2D,
): Point2D | null {
  return projectPoint(camera, plane2DTo3D(plane, pt2d));
}

/**
 * Measures the Euclidean distance in millimeters between two pixels lying on `plane`.
 */
export function measureDistanceOnPlane(
  camera: CameraModel,
  plane: Plane3D,
  p1Px: Point2D,
  p2Px: Point2D,
): { distMm: number; p1_3D: Vec3; p2_3D: Vec3 } | null {
  const p1_3D = pixelToPlane3D(camera, plane, p1Px);
  const p2_3D = pixelToPlane3D(camera, plane, p2Px);
  if (!p1_3D || !p2_3D) return null;
  return { distMm: dist3(p1_3D, p2_3D), p1_3D, p2_3D };
}

/**
 * Measures the 3D Euclidean distance in millimeters between two pixels lying on
 * (potentially different) 3D planes in the same scene.
 */
export function measureDistanceBetweenPlanes(
  camera: CameraModel,
  plane1: Plane3D,
  p1Px: Point2D,
  plane2: Plane3D,
  p2Px: Point2D,
): { distMm: number; p1_3D: Vec3; p2_3D: Vec3 } | null {
  const p1_3D = pixelToPlane3D(camera, plane1, p1Px);
  const p2_3D = pixelToPlane3D(camera, plane2, p2Px);
  if (!p1_3D || !p2_3D) return null;
  return { distMm: dist3(p1_3D, p2_3D), p1_3D, p2_3D };
}

/**
 * Computes the 3D line of intersection between two non-parallel planes.
 * Returns null if the planes are parallel (angle < ~0.5 deg).
 */
export function intersectTwoPlanes(
  a: Plane3D,
  b: Plane3D,
): { point: Vec3; direction: Vec3 } | null {
  const dirRaw = cross3(a.normal, b.normal);
  const dirNorm = norm3(dirRaw);
  if (dirNorm < 1e-2) return null;

  const direction = scale3(dirRaw, 1 / dirNorm);
  // Point on intersection line closest to the camera origin:
  // P0 = ((d1 - d2*(n1·n2)) * n1 + (d2 - d1*(n1·n2)) * n2) / (1 - (n1·n2)^2)
  const n12 = dot3(a.normal, b.normal);
  const denom = 1 - n12 * n12;
  const c1 = (a.distance - b.distance * n12) / denom;
  const c2 = (b.distance - a.distance * n12) / denom;
  const point = add3(scale3(a.normal, c1), scale3(b.normal, c2));

  return { point, direction };
}

/**
 * Creates a parallel plane offset by `offsetMm` along the outward normal (-parent.normal,
 * i.e. toward the camera: positive offset raises a floor toward the camera / moves a wall closer).
 */
export function deriveParallelPlane(parent: Plane3D, offsetMm: number): Plane3D {
  const newDistance = parent.distance - offsetMm;
  if (newDistance <= 1e-3) {
    throw new Error(
      `El desplazamiento (${offsetMm} mm) coloca el plano detrás o sobre la cámara (distancia padre: ${parent.distance.toFixed(1)} mm).`,
    );
  }
  const newOrigin = sub3(parent.origin, scale3(parent.normal, offsetMm));
  return {
    normal: parent.normal,
    distance: newDistance,
    origin: newOrigin,
    uAxis: parent.uAxis,
    vAxis: parent.vAxis,
  };
}

/**
 * Creates a plane perpendicular to `parent` passing through the 3D edge defined by
 * two image pixels lying on `parent` (e.g. two points on a wall's baseboard on the floor).
 */
export function derivePerpendicularPlane(
  camera: CameraModel,
  parent: Plane3D,
  edgePoint1Px: Point2D,
  edgePoint2Px: Point2D,
): Plane3D {
  const p1 = pixelToPlane3D(camera, parent, edgePoint1Px);
  const p2 = pixelToPlane3D(camera, parent, edgePoint2Px);
  if (!p1 || !p2) {
    throw new Error('Los puntos de arista no intersectan el plano padre frente a la cámara.');
  }

  const edgeVec = sub3(p2, p1);
  if (norm3(edgeVec) < 1e-3) {
    throw new Error('Los dos puntos de arista coinciden.');
  }
  const uAxis = normalize3(edgeVec);
  let normal = normalize3(cross3(uAxis, parent.normal));
  let distance = dot3(normal, p1);
  if (distance < 0) {
    normal = scale3(normal, -1);
    distance = -distance;
  }
  if (distance < 1e-3) {
    throw new Error('El plano perpendicular pasa por el centro óptico de la cámara (visto de canto).');
  }

  // vAxis points "up" from parent plane (-parent.normal)
  const vAxis = scale3(parent.normal, -1);
  return {
    normal,
    distance,
    origin: p1,
    uAxis,
    vAxis,
  };
}

/**
 * Computes the viewing angle (degrees) between the camera optical axis (+Z) and the plane normal.
 * 0 deg = perfectly frontal, 90 deg = edge-on.
 */
export function computeViewingAngleDeg(plane: Plane3D): number {
  const cosAngle = Math.min(1, Math.max(-1, Math.abs(plane.normal.z)));
  return (Math.acos(cosAngle) * 180) / Math.PI;
}

/**
 * Estimates local mm/px resolution at the plane's origin.
 */
export function estimateMmPerPx(camera: CameraModel, plane: Plane3D): number {
  const f = (camera.intrinsics.fx + camera.intrinsics.fy) / 2;
  return plane.origin.z / f;
}
