import { describe, expect, it } from 'vitest';
import {
  adaptCameraToImage,
  pixelToNormalizedRay,
  projectPoint,
  undistortPixel,
} from '../src/core/camera/model.ts';
import type { CameraModel } from '../src/core/types.ts';
import { withMats } from '../src/vision/mats.ts';

const ULTRAWIDE_CAMERA: CameraModel = {
  width: 4000,
  height: 3000,
  intrinsics: {
    fx: 1850,
    fy: 1852,
    cx: 2012,
    cy: 1485,
  },
  distortion: {
    k1: -0.28,
    k2: 0.095,
    p1: 0.0018,
    p2: -0.0012,
    k3: -0.015,
  },
};

describe('Camera model (Brown-Conrady & profile adaptation)', () => {
  it('inverts strong ultrawide radial + tangential distortion to sub-nanopixel accuracy', () => {
    const testPoints3D = [
      { x: 0, y: 0, z: 2000 },
      { x: 900, y: -600, z: 2000 },
      { x: -1200, y: 800, z: 1800 },
      { x: 1400, y: 950, z: 2200 },
      { x: -1350, y: -900, z: 2100 },
    ];

    for (const p3 of testPoints3D) {
      const px = projectPoint(ULTRAWIDE_CAMERA, p3);
      expect(px).not.toBeNull();
      const ray = pixelToNormalizedRay(ULTRAWIDE_CAMERA, px!);
      expect(ray.x).toBeCloseTo(p3.x / p3.z, 9);
      expect(ray.y).toBeCloseTo(p3.y / p3.z, 9);
      expect(ray.z).toBe(1);

      const ideal = undistortPixel(ULTRAWIDE_CAMERA, px!);
      const expectedIdealX = ULTRAWIDE_CAMERA.intrinsics.fx * (p3.x / p3.z) + ULTRAWIDE_CAMERA.intrinsics.cx;
      const expectedIdealY = ULTRAWIDE_CAMERA.intrinsics.fy * (p3.y / p3.z) + ULTRAWIDE_CAMERA.intrinsics.cy;
      expect(Math.hypot(ideal.x - expectedIdealX, ideal.y - expectedIdealY)).toBeLessThan(1e-7);
    }
  });

  it('adapts intrinsics for 90-degree portrait rotation and uniform scaling without warning', () => {
    // Portrait half-resolution (1500x2000 vs 4000x3000)
    const res = adaptCameraToImage(ULTRAWIDE_CAMERA, 1500, 2000);
    expect(res.rotated).toBe(true);
    expect(res.aspectRatioWarning).toBeNull();
    expect(res.scaleFactor).toBeCloseTo(0.5, 6);
    expect(res.camera.intrinsics.fx).toBeCloseTo(ULTRAWIDE_CAMERA.intrinsics.fy * 0.5, 6);
    expect(res.camera.intrinsics.fy).toBeCloseTo(ULTRAWIDE_CAMERA.intrinsics.fx * 0.5, 6);
    expect(res.camera.intrinsics.cx).toBeCloseTo(ULTRAWIDE_CAMERA.intrinsics.cy * 0.5, 6);
    expect(res.camera.intrinsics.cy).toBeCloseTo(ULTRAWIDE_CAMERA.intrinsics.cx * 0.5, 6);
  });

  it('warns when photo aspect ratio differs from calibrated profile (crop / digital zoom)', () => {
    const res = adaptCameraToImage(ULTRAWIDE_CAMERA, 3840, 2160); // 16:9 vs 4:3
    expect(res.rotated).toBe(false);
    expect(res.aspectRatioWarning).not.toBeNull();
  });

  it('returns null instead of folding distant out-of-FOV points back onto the image under strong radial distortion', () => {
    const camOverfit: CameraModel = {
      width: 4000,
      height: 3000,
      intrinsics: { fx: 2823, fy: 2819, cx: 2000, cy: 1500 },
      distortion: { k1: 0.02, k2: 0.29, p1: 0, p2: 0, k3: -0.5 },
    };
    // Extreme off-axis point near horizon (xn = 4, yn = 2) that would fold back without FOV guard
    expect(projectPoint(camOverfit, { x: 4000, y: 2000, z: 1000 })).toBeNull();
    expect(projectPoint(camOverfit, { x: 2000, y: 1500, z: 500 })).toBeNull();
    // Valid in-frame point still projects cleanly
    const inFrame = projectPoint(camOverfit, { x: 200, y: -150, z: 1500 });
    expect(inFrame).not.toBeNull();
    expect(inFrame!.x).toBeGreaterThan(0);
    expect(inFrame!.x).toBeLessThan(4000);
  });

  it('MatScope frees all tracked objects in LIFO order even on exceptions', () => {
    const freed: string[] = [];
    expect(() =>
      withMats((scope) => {
        scope.track({ delete: () => freed.push('A') });
        scope.track({ delete: () => freed.push('B') });
        throw new Error('boom');
      }),
    ).toThrow('boom');
    expect(freed).toEqual(['B', 'A']);
  });
});
