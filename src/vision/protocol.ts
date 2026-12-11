import type { ArucoMarkerDetection } from '../core/types.ts';

export type VisionRequest =
  | { readonly id: number; readonly type: 'init'; readonly opencvUrl: string }
  | {
      readonly id: number;
      readonly type: 'detectAruco';
      readonly rgbaBuffer: ArrayBuffer;
      readonly width: number;
      readonly height: number;
      readonly dictId?: number;
    };

export type VisionResponse =
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'init';
      readonly version: string;
      readonly hasSubpix: boolean;
    }
  | {
      readonly id: number;
      readonly ok: true;
      readonly type: 'detectAruco';
      readonly markers: readonly ArucoMarkerDetection[];
    }
  | {
      readonly id: number;
      readonly ok: false;
      readonly error: string;
    };
