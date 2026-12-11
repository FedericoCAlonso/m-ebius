import type {
  CameraAdaptationResult,
  CameraModel,
  CameraProfile,
  DistortionCoeffs,
  Point2D,
  Vec3,
} from '../types.ts';

export const ZERO_DISTORTION: DistortionCoeffs = {
  k1: 0,
  k2: 0,
  p1: 0,
  p2: 0,
  k3: 0,
};

/**
 * Applies OpenCV Brown-Conrady distortion to normalized camera coordinates (x, y) = (X/Z, Y/Z).
 */
export function distortNormalized(dist: DistortionCoeffs, x: number, y: number): Point2D {
  const { k1, k2, p1, p2, k3 } = dist;
  const r2 = x * x + y * y;
  const r4 = r2 * r2;
  const r6 = r4 * r2;
  const radial = 1 + k1 * r2 + k2 * r4 + k3 * r6;

  const xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
  const yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
  return { x: xd, y: yd };
}

/**
 * Inverts Brown-Conrady distortion from distorted normalized coordinates (xd, yd)
 * to undistorted normalized coordinates (x, y) using exact Newton-Raphson.
 */
export function undistortNormalized(
  dist: DistortionCoeffs,
  xd: number,
  yd: number,
  maxIterations = 15,
): Point2D {
  const { k1, k2, p1, p2, k3 } = dist;
  if (k1 === 0 && k2 === 0 && p1 === 0 && p2 === 0 && k3 === 0) {
    return { x: xd, y: yd };
  }

  let x = xd;
  let y = yd;

  for (let i = 0; i < maxIterations; i++) {
    const r2 = x * x + y * y;
    const r4 = r2 * r2;
    const r6 = r4 * r2;

    const cr = 1 + k1 * r2 + k2 * r4 + k3 * r6;
    const dcrDr2 = k1 + 2 * k2 * r2 + 3 * k3 * r4;

    const fx = x * cr + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) - xd;
    const fy = y * cr + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y - yd;

    if (fx * fx + fy * fy < 1e-24) break;

    const j00 = cr + 2 * x * x * dcrDr2 + 2 * p1 * y + 6 * p2 * x;
    const j01 = 2 * x * y * dcrDr2 + 2 * p1 * x + 2 * p2 * y;
    const j10 = j01;
    const j11 = cr + 2 * y * y * dcrDr2 + 6 * p1 * y + 2 * p2 * x;

    const det = j00 * j11 - j01 * j10;
    if (Math.abs(det) < 1e-12) break;

    const dx = (j11 * fx - j01 * fy) / det;
    const dy = (-j10 * fx + j00 * fy) / det;

    x -= dx;
    y -= dy;

    if (dx * dx + dy * dy < 1e-24) break;
  }

  return { x, y };
}

/**
 * Projects a 3D point in camera coordinates (mm) to image pixel coordinates (with distortion).
 * Returns null if the point is behind the camera or far outside the valid distortion FOV cone
 * (preventing high-order radial polynomials from folding distant points back onto the image).
 */
export function projectPoint(camera: CameraModel, p: Vec3): Point2D | null {
  if (p.z <= 1e-6) return null;
  const xn = p.x / p.z;
  const yn = p.y / p.z;

  // Guard against polynomial radial distortion folding outside the camera FOV cone.
  // Allow a generous 1.4x margin beyond the ideal sensor edge so slightly out-of-frame
  // lines still clip smoothly at canvas edges without blowing up.
  const maxXn = ((camera.width / 2) / camera.intrinsics.fx) * 1.45 + 0.15;
  const maxYn = ((camera.height / 2) / camera.intrinsics.fy) * 1.45 + 0.15;
  if (Math.abs(xn) > maxXn || Math.abs(yn) > maxYn) {
    return null;
  }

  const r2 = xn * xn + yn * yn;
  const { k1, k2, k3 } = camera.distortion;
  const radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
  // Also reject non-monotonic / inverted radial distortion regions
  if (radial <= 0.25 || radial > 4.0) {
    return null;
  }

  const d = distortNormalized(camera.distortion, xn, yn);
  return {
    x: camera.intrinsics.fx * d.x + camera.intrinsics.cx,
    y: camera.intrinsics.fy * d.y + camera.intrinsics.cy,
  };
}

/**
 * Projects a 3D point in camera coordinates to UNDISTORTED ideal pixel coordinates (pinhole).
 */
export function projectPointIdeal(camera: CameraModel, p: Vec3): Point2D | null {
  if (p.z <= 1e-6) return null;
  return {
    x: camera.intrinsics.fx * (p.x / p.z) + camera.intrinsics.cx,
    y: camera.intrinsics.fy * (p.y / p.z) + camera.intrinsics.cy,
  };
}

/**
 * Converts an observed (distorted) pixel coordinate to an undistorted normalized ray (x, y, 1).
 */
export function pixelToNormalizedRay(camera: CameraModel, pixel: Point2D): Vec3 {
  const xd = (pixel.x - camera.intrinsics.cx) / camera.intrinsics.fx;
  const yd = (pixel.y - camera.intrinsics.cy) / camera.intrinsics.fy;
  const u = undistortNormalized(camera.distortion, xd, yd);
  return { x: u.x, y: u.y, z: 1 };
}

/**
 * Converts an observed (distorted) pixel to its undistorted ideal pixel coordinate.
 */
export function undistortPixel(camera: CameraModel, pixel: Point2D): Point2D {
  const ray = pixelToNormalizedRay(camera, pixel);
  return {
    x: camera.intrinsics.fx * ray.x + camera.intrinsics.cx,
    y: camera.intrinsics.fy * ray.y + camera.intrinsics.cy,
  };
}

/**
 * Adapts a stored CameraProfile calibrated at (W0, H0) to an image of dimensions (imgW, imgH).
 * Automatically handles:
 * - 90-degree orientation change (landscape <-> portrait)
 * - uniform resolution scaling (e.g. downsampled photo)
 * Warns explicitly if the aspect ratio differs (e.g. digital zoom / crop).
 */
export function adaptCameraToImage(
  profile: CameraModel | CameraProfile,
  imgW: number,
  imgH: number,
): CameraAdaptationResult {
  const w0 = profile.width;
  const h0 = profile.height;
  const { fx, fy, cx, cy } = profile.intrinsics;

  const arProfile = w0 / h0;
  const arImg = imgW / imgH;
  const arProfileRot = h0 / w0;

  const diffNormal = Math.abs(arImg - arProfile) / arProfile;
  const diffRot = Math.abs(arImg - arProfileRot) / arProfileRot;

  const rotated = diffRot < diffNormal && Math.abs(w0 - h0) > 1;

  const refW = rotated ? h0 : w0;
  const refH = rotated ? w0 : h0;
  const baseFx = rotated ? fy : fx;
  const baseFy = rotated ? fx : fy;
  // Principal point under 90° rotation stays near center; transpose (cx, cy) symmetrically
  const baseCx = rotated ? cy : cx;
  const baseCy = rotated ? cx : cy;

  const scaleX = imgW / refW;
  const scaleY = imgH / refH;
  const arDiff = Math.abs(scaleX - scaleY) / Math.max(scaleX, scaleY);

  let aspectRatioWarning: string | null = null;
  if (arDiff > 0.02) {
    aspectRatioWarning =
      `La relación de aspecto de la foto (${imgW}×${imgH}) difiere un ${(arDiff * 100).toFixed(1)}% ` +
      `del perfil calibrado (${w0}×${h0}). Verificá que no se haya usado zoom digital ni recorte.`;
  }

  // Scale using geometric mean when slightly mismatched; exact when aspect ratios match
  const scaleFactor = Math.sqrt(scaleX * scaleY);
  const adapted: CameraModel = {
    width: imgW,
    height: imgH,
    intrinsics: {
      fx: baseFx * scaleX,
      fy: baseFy * scaleY,
      cx: baseCx * scaleX,
      cy: baseCy * scaleY,
    },
    distortion: { ...profile.distortion },
  };

  return {
    camera: adapted,
    rotated,
    scaleFactor,
    aspectRatioWarning,
  };
}
