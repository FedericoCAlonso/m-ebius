export interface Point2D {
  readonly x: number;
  readonly y: number;
}

export interface Vec3 {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

/** 3x3 matrix in row-major order (length 9). */
export type Mat3 = readonly [
  number, number, number,
  number, number, number,
  number, number, number,
];

export interface CameraIntrinsics {
  readonly fx: number;
  readonly fy: number;
  readonly cx: number;
  readonly cy: number;
}

/** OpenCV Brown-Conrady distortion model: (k1, k2, p1, p2, k3). */
export interface DistortionCoeffs {
  readonly k1: number;
  readonly k2: number;
  readonly p1: number;
  readonly p2: number;
  readonly k3: number;
}

export interface CameraModel {
  readonly width: number;
  readonly height: number;
  readonly intrinsics: CameraIntrinsics;
  readonly distortion: DistortionCoeffs;
}

export interface CameraProfile extends CameraModel {
  readonly id: string;
  readonly name: string;
  readonly reprojectionErrorPx: number;
  readonly calibrationImagesCount: number;
  readonly createdAt: string;
}

export interface CameraAdaptationResult {
  readonly camera: CameraModel;
  readonly rotated: boolean;
  readonly scaleFactor: number;
  readonly aspectRatioWarning: string | null;
}

/**
 * 3D Plane in camera coordinates (millimeters).
 * Points P on the plane satisfy: dot(normal, P) = distance.
 * Convention:
 * - normal is unit length (||normal|| === 1)
 * - distance > 0 (normal points away from camera, i.e., into the scene along +Z
 *   so dot(normal, P) = distance > 0 for visible points in front of the camera).
 * - (origin, uAxis, vAxis) is a right-handed orthonormal frame on the plane:
 *   P(x_mm, y_mm) = origin + x_mm * uAxis + y_mm * vAxis.
 */
export interface Plane3D {
  readonly normal: Vec3;
  readonly distance: number;
  readonly origin: Vec3;
  readonly uAxis: Vec3;
  readonly vAxis: Vec3;
}

export interface ArucoMarkerDetection {
  readonly id: number;
  /** 4 corners in OpenCV clockwise order: [TL, TR, BR, BL]. */
  readonly corners: readonly [Point2D, Point2D, Point2D, Point2D];
}

export interface SheetMarkerSpec {
  readonly id: number;
  /** Center position of the marker on the sheet in mm. */
  readonly centerMm: Point2D;
  /** Physical side length of the square marker in mm. */
  readonly markerSizeMm: number;
}

export interface ArucoSheetTemplate {
  readonly name: string;
  readonly pageWidthMm: number;
  readonly pageHeightMm: number;
  readonly markers: readonly SheetMarkerSpec[];
}

export interface DetectedSheet {
  readonly template: ArucoSheetTemplate;
  /** Matched detections in the same order as template.markers (subset >= 1 allowed, 4 ideal). */
  readonly detections: readonly ArucoMarkerDetection[];
}

export type PlaneAnchor =
  | {
      readonly type: 'known_rectangle';
      /** 4 corners in image pixels: [TL, TR, BR, BL] corresponding to (0,0), (W,0), (W,H), (0,H). */
      readonly cornersPx: readonly [Point2D, Point2D, Point2D, Point2D];
      readonly widthMm: number;
      readonly heightMm: number;
    }
  | {
      readonly type: 'aruco_sheets';
      /** One or more coplanar ArUco sheets observed in the same plane. */
      readonly sheets: readonly DetectedSheet[];
    }
  | {
      readonly type: 'vanishing_lines';
      /** Two segments in image pixels that are parallel in 3D along axis U (e.g. horizontal). */
      readonly parallelLinesU: readonly [
        readonly [Point2D, Point2D],
        readonly [Point2D, Point2D],
      ];
      /** Two segments in image pixels that are parallel in 3D along axis V (e.g. vertical). */
      readonly parallelLinesV: readonly [
        readonly [Point2D, Point2D],
        readonly [Point2D, Point2D],
      ];
      /** At least one real distance (e.g. laser measurement) to lock plane depth. */
      readonly referenceDistance: DistanceConstraint;
    }
  | {
      readonly type: 'derived_parallel';
      readonly parentPlane: Plane3D;
      /**
       * Signed offset in mm along the parent plane's outward normal (-parentPlane.normal,
       * i.e. toward the camera / "up" from a floor viewed from above).
       * Positive offset moves the plane closer to the camera (e.g., elevated floor/countertop).
       */
      readonly offsetMm: number;
    }
  | {
      readonly type: 'derived_perpendicular';
      readonly parentPlane: Plane3D;
      /** Two points in image pixels lying on the intersection line (e.g., floor-wall baseboard). */
      readonly edgePoint1Px: Point2D;
      readonly edgePoint2Px: Point2D;
    };

export interface DistanceConstraint {
  readonly id?: string;
  readonly label?: string;
  readonly p1Px: Point2D;
  readonly p2Px: Point2D;
  readonly lengthMm: number;
  /** Standard deviation / expected tolerance in mm (default 1.5 mm for laser). */
  readonly sigmaMm?: number;
}

export interface OrthogonalityConstraint {
  readonly referencePlane: Plane3D;
  /** Angular tolerance in degrees (default 0.3 deg). */
  readonly sigmaDeg?: number;
}

export interface PlaneConstraints {
  readonly distances?: readonly DistanceConstraint[];
  readonly orthogonalTo?: readonly OrthogonalityConstraint[];
}

export interface LaserResidual {
  readonly id?: string;
  readonly label?: string;
  readonly expectedMm: number;
  readonly computedMm: number;
  readonly errorMm: number;
}

export interface PlaneDiagnostics {
  /** Reprojection RMSE in undistorted pixels (if anchor has point correspondences). */
  readonly reprojRmsePx: number | null;
  /** Residuals against each laser/known distance constraint. */
  readonly laserResiduals: readonly LaserResidual[];
  /** Maximum absolute error across laser constraints (mm). */
  readonly maxLaserErrorMm: number | null;
  /** Angle between camera optical axis (+Z) and plane normal in degrees (0 = perfectly frontal). */
  readonly viewingAngleDeg: number;
  /** Approximate mm per pixel at the plane origin. */
  readonly mmPerPx: number;
  /** Overall confidence grade for UI traffic light. */
  readonly confidence: 'high' | 'medium' | 'low';
  readonly warnings: readonly string[];
}

export interface PlaneSolution {
  readonly plane: Plane3D;
  readonly diagnostics: PlaneDiagnostics;
  readonly iterations: number;
}
