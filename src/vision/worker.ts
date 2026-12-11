/// <reference lib="webworker" />

import type { ArucoMarkerDetection } from '../core/types.ts';
import { type Deletable, withMats } from './mats.ts';
import type { VisionRequest, VisionResponse } from './protocol.ts';

interface CvMat extends Deletable {
  readonly rows: number;
  readonly cols: number;
  readonly data32S: Int32Array;
  readonly data32F: Float32Array;
  readonly data64F: Float64Array;
}

interface CvMatVector extends Deletable {
  size(): number;
  get(index: number): CvMat;
}

interface CvDetectorParameters extends Deletable {
  minMarkerPerimeterRate: number;
  maxMarkerPerimeterRate: number;
  adaptiveThreshWinSizeMin: number;
  adaptiveThreshWinSizeMax: number;
  adaptiveThreshWinSizeStep: number;
  polygonalApproxAccuracyRate: number;
  cornerRefinementMethod: number;
  cornerRefinementWinSize: number;
  cornerRefinementMaxIterations: number;
  cornerRefinementMinAccuracy: number;
}

interface CvArucoDetector extends Deletable {
  detectMarkers(image: CvMat, corners: CvMatVector, ids: CvMat, rejected?: CvMatVector): void;
}

interface OpenCVRuntime {
  readonly CV_8UC4: number;
  readonly COLOR_RGBA2GRAY: number;
  readonly DICT_4X4_50?: number;
  readonly CORNER_REFINE_SUBPIX?: number;
  getBuildInformation(): string;
  matFromArray(rows: number, cols: number, type: number, data: Uint8ClampedArray): CvMat;
  Mat: new () => CvMat;
  MatVector: new () => CvMatVector;
  cvtColor(src: CvMat, dst: CvMat, code: number): void;
  getPredefinedDictionary(dictId: number): Deletable;
  aruco_DetectorParameters: new () => CvDetectorParameters;
  aruco_RefineParameters: new (minRepDistance: number, errorCorrectionRate: number, checkAllOrders: boolean) => Deletable;
  aruco_ArucoDetector: new (dict: Deletable, params: CvDetectorParameters, refine: Deletable) => CvArucoDetector;
}

let cvInstance: OpenCVRuntime | null = null;

async function loadOpenCV(opencvUrl: string): Promise<OpenCVRuntime> {
  if (cvInstance) return cvInstance;

  const response = await fetch(opencvUrl);
  if (!response.ok) {
    throw new Error(`No se pudo descargar OpenCV desde ${opencvUrl} (HTTP ${response.status}).`);
  }
  const sourceCode = await response.text();

  const runtime = await new Promise<OpenCVRuntime>((resolve, reject) => {
    const scopeSelf = self as unknown as {
      Module?: Record<string, unknown>;
      cv?: OpenCVRuntime | Promise<OpenCVRuntime>;
    };

    scopeSelf.Module = {
      onRuntimeInitialized() {
        const mod = scopeSelf.cv;
        if (mod && !(mod instanceof Promise)) {
          resolve(mod);
        }
      },
      onAbort(what: unknown) {
        reject(new Error(`OpenCV WASM abortó: ${String(what)}`));
      },
    };

    try {
      // Execute UMD OpenCV bundle inside worker global scope
      const runner = new Function(sourceCode);
      runner();
    } catch (err) {
      reject(err instanceof Error ? err : new Error(String(err)));
      return;
    }

    // Newer builds export cv as a Promise
    const maybeCv = scopeSelf.cv;
    if (maybeCv instanceof Promise) {
      maybeCv.then(resolve, reject);
    } else if (maybeCv && typeof maybeCv.getBuildInformation === 'function') {
      resolve(maybeCv);
    }
  });

  cvInstance = runtime;
  return runtime;
}

function detectArucoMarkers(
  cv: OpenCVRuntime,
  rgbaBuffer: ArrayBuffer,
  width: number,
  height: number,
  dictId?: number,
): ArucoMarkerDetection[] {
  return withMats((scope) => {
    const rgba = scope.track(
      cv.matFromArray(height, width, cv.CV_8UC4, new Uint8ClampedArray(rgbaBuffer)),
    );
    const gray = scope.track(new cv.Mat());
    const corners = scope.track(new cv.MatVector());
    const ids = scope.track(new cv.Mat());

    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);

    const resolvedDict = dictId ?? cv.DICT_4X4_50 ?? 0;
    const dict = scope.track(cv.getPredefinedDictionary(resolvedDict));
    const params = scope.track(new cv.aruco_DetectorParameters());

    params.minMarkerPerimeterRate = 0.008;
    params.maxMarkerPerimeterRate = 4.0;
    params.adaptiveThreshWinSizeMin = 3;
    params.adaptiveThreshWinSizeMax = 23;
    params.adaptiveThreshWinSizeStep = 10;
    params.polygonalApproxAccuracyRate = 0.03;

    // Critical precision fix from v1: enable sub-pixel corner refinement!
    const subpixCode = cv.CORNER_REFINE_SUBPIX ?? 1;
    params.cornerRefinementMethod = subpixCode;
    params.cornerRefinementWinSize = 5;
    params.cornerRefinementMaxIterations = 30;
    params.cornerRefinementMinAccuracy = 0.01;

    const refineParams = scope.track(new cv.aruco_RefineParameters(10, 3, true));
    const detector = scope.track(new cv.aruco_ArucoDetector(dict, params, refineParams));

    try {
      detector.detectMarkers(gray, corners, ids);
    } catch {
      const rejected = scope.track(new cv.MatVector());
      detector.detectMarkers(gray, corners, ids, rejected);
    }

    const markers: ArucoMarkerDetection[] = [];
    const numMarkers = ids.rows;

    for (let i = 0; i < numMarkers; i++) {
      const id = ids.data32S[i]!;
      // Track cornerMat so WASM memory is always freed (fixes v1 leak!)
      const cornerMat = scope.track(corners.get(i));
      const d = cornerMat.data32F;
      markers.push({
        id,
        corners: [
          { x: d[0]!, y: d[1]! }, // TL
          { x: d[2]!, y: d[3]! }, // TR
          { x: d[4]!, y: d[5]! }, // BR
          { x: d[6]!, y: d[7]! }, // BL
        ],
      });
    }

    return markers;
  });
}

self.onmessage = async (event: MessageEvent<VisionRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'init') {
      const cv = await loadOpenCV(req.opencvUrl);
      const versionLine = cv.getBuildInformation().split('\n')[0] ?? 'OpenCV.js';
      const resp: VisionResponse = {
        id: req.id,
        ok: true,
        type: 'init',
        version: versionLine.trim(),
        hasSubpix: typeof cv.CORNER_REFINE_SUBPIX === 'number',
      };
      self.postMessage(resp);
      return;
    }

    if (!cvInstance) {
      throw new Error('OpenCV no fue inicializado en el worker.');
    }

    if (req.type === 'detectAruco') {
      const markers = detectArucoMarkers(
        cvInstance,
        req.rgbaBuffer,
        req.width,
        req.height,
        req.dictId,
      );
      const resp: VisionResponse = {
        id: req.id,
        ok: true,
        type: 'detectAruco',
        markers,
      };
      self.postMessage(resp);
    }
  } catch (err) {
    const resp: VisionResponse = {
      id: req.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(resp);
  }
};
