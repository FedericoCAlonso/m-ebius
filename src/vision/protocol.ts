import type { ArucoMarkerDetection, CameraModel } from '../core/types.ts';

export interface CharucoBoardConfig {
  readonly squaresX: number;
  readonly squaresY: number;
  readonly squareLengthMm: number;
  readonly markerLengthMm: number;
}

export interface CharucoCornerDetection {
  readonly id: number;
  readonly x: number;
  readonly y: number;
}

export interface CalibrationViewInput {
  readonly corners: readonly CharucoCornerDetection[];
}

export type VisionRequest =
  | { readonly id: number; readonly type: 'init'; readonly opencvUrl: string }
  | {
      readonly id: number;
      readonly type: 'detectAruco';
      readonly rgbaBuffer: ArrayBuffer;
      readonly width: number;
      readonly height: number;
      readonly dictId?: number;
    }
  | {
      readonly id: number;
      readonly type: 'detectCharuco';
      readonly rgbaBuffer: ArrayBuffer;
      readonly width: number;
      readonly height: number;
      readonly board: CharucoBoardConfig;
    }
  | {
      readonly id: number;
      readonly type: 'calibrateCamera';
      readonly views: readonly CalibrationViewInput[];
      readonly width: number;
      readonly height: number;
      readonly board: CharucoBoardConfig;
    }
  | {
      readonly id: number;
      readonly type: 'undistortImage';
      readonly rgbaBuffer: ArrayBuffer;
      readonly width: number;
      readonly height: number;
      readonly camera: CameraModel;
    };

export type VisionResponse =
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'init';
      readonly version: string;
      readonly hasSubpix: boolean;
      readonly hasCharucoCalibration: boolean;
    }
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'detectAruco';
      readonly markers: readonly ArucoMarkerDetection[];
    }
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'detectCharuco';
      readonly corners: readonly CharucoCornerDetection[];
      readonly markerCount: number;
    }
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'calibrateCamera';
      readonly camera: CameraModel;
      readonly reprojectionErrorPx: number;
      readonly perViewErrorsPx: readonly number[];
    }
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'undistortImage';
      readonly rgbaBuffer: ArrayBuffer;
      readonly width: number;
      readonly height: number;
    }
  | {
      readonly id: number;
      readonly ok: false;
      readonly error: string;
    };
