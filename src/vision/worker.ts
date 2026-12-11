/// <reference lib="webworker" />

import type { ArucoMarkerDetection, CameraModel } from '../core/types.ts';
import { type Deletable, withMats } from './mats.ts';
import type {
  CalibrationViewInput,
  CharucoBoardConfig,
  CharucoCornerDetection,
  VisionRequest,
  VisionResponse,
} from './protocol.ts';

interface CvMat extends Deletable {
  readonly rows: number;
  readonly cols: number;
  readonly data: Uint8Array;
  readonly data32S: Int32Array;
  readonly data32F: Float32Array;
  readonly data64F: Float64Array;
}

interface CvMatVector extends Deletable {
  size(): number;
  get(index: number): CvMat;
  push_back(mat: CvMat): void;
}

interface CvDetectorParameters extends Deletable {
  minMarkerPerimeterRate: number;
  maxMarkerPerimeterRate: number;
  adaptiveThreshWinSizeMin: number;
  adaptiveThreshWinSizeMax: number;
  adaptiveThreshWinSizeStep: number;
  polygonalApproxAccuracyRate: number;
  minDistanceToBorder: number;
  cornerRefinementMethod: number;
  cornerRefinementWinSize: number;
  cornerRefinementMaxIterations: number;
  cornerRefinementMinAccuracy: number;
}

interface CvArucoDetector extends Deletable {
  detectMarkers(image: CvMat, corners: CvMatVector, ids: CvMat, rejected?: CvMatVector): void;
}

interface CvCharucoDetector extends Deletable {
  detectBoard(
    image: CvMat,
    charucoCorners: CvMat,
    charucoIds: CvMat,
    markerCorners?: CvMatVector,
    markerIds?: CvMat,
  ): void;
}

interface OpenCVRuntime {
  readonly CV_8UC4: number;
  readonly CV_32FC2: number;
  readonly CV_32FC3: number;
  readonly CV_64F: number;
  readonly COLOR_RGBA2GRAY: number;
  readonly INTER_AREA?: number;
  readonly DICT_4X4_50?: number;
  readonly CORNER_REFINE_SUBPIX?: number;
  getBuildInformation(): string;
  Size: new (width: number, height: number) => unknown;
  matFromArray(
    rows: number,
    cols: number,
    type: number,
    data: Uint8ClampedArray | Float32Array | number[],
  ): CvMat;
  Mat: new () => CvMat;
  MatVector: new () => CvMatVector;
  cvtColor(src: CvMat, dst: CvMat, code: number): void;
  resize(src: CvMat, dst: CvMat, dsize: unknown, fx: number, fy: number, interpolation: number): void;
  equalizeHist(src: CvMat, dst: CvMat): void;
  getPredefinedDictionary(dictId: number): Deletable;
  aruco_DetectorParameters: new () => CvDetectorParameters;
  aruco_CharucoParameters: new () => Deletable;
  aruco_RefineParameters: new (
    minRepDistance: number,
    errorCorrectionRate: number,
    checkAllOrders: boolean,
  ) => Deletable;
  aruco_ArucoDetector: new (
    dict: Deletable,
    params: CvDetectorParameters,
    refine: Deletable,
  ) => CvArucoDetector;
  aruco_CharucoBoard: new (
    size: unknown,
    squareLength: number,
    markerLength: number,
    dictionary: Deletable,
    ids: CvMat,
  ) => Deletable;
  aruco_CharucoDetector: new (
    board: Deletable,
    charucoParams: Deletable,
    detectorParams: CvDetectorParameters,
    refineParams: Deletable,
  ) => CvCharucoDetector;
  calibrateCameraExtended(
    objectPoints: CvMatVector,
    imagePoints: CvMatVector,
    imageSize: unknown,
    cameraMatrix: CvMat,
    distCoeffs: CvMat,
    rvecs: CvMatVector,
    tvecs: CvMatVector,
    stdDeviationsIntrinsics: CvMat,
    stdDeviationsExtrinsics: CvMat,
    perViewErrors: CvMat,
    flags?: number,
  ): number;
  undistort(
    src: CvMat,
    dst: CvMat,
    cameraMatrix: CvMat,
    distCoeffs: CvMat,
    newCameraMatrix?: CvMat,
  ): void;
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

    let settled = false;
    const finish = (mod: OpenCVRuntime) => {
      if (settled) return;
      settled = true;
      // CRITICAL: OpenCV.js Emscripten builds attach a `.then` method directly onto `cv`.
      // Resolving a native JS Promise with a thenable that resolves to itself hangs forever!
      // Strip `.then` before resolving the outer Promise.
      try {
        delete (mod as unknown as { then?: unknown }).then;
      } catch {
        // Ignore non-configurable property if any
      }
      resolve(mod);
    };

    scopeSelf.Module = {
      onRuntimeInitialized(this: OpenCVRuntime) {
        if (this && typeof this.Mat === 'function') {
          finish(this);
          return;
        }
        const mod = scopeSelf.cv;
        if (mod && typeof (mod as OpenCVRuntime).Mat === 'function') {
          finish(mod as OpenCVRuntime);
        }
      },
      onAbort(what: unknown) {
        if (!settled) {
          settled = true;
          reject(new Error(`OpenCV WASM abortó: ${String(what)}`));
        }
      },
    };

    try {
      const runner = new Function(sourceCode);
      runner.call(scopeSelf);
    } catch (err) {
      if (!settled) {
        settled = true;
        reject(err instanceof Error ? err : new Error(String(err)));
      }
      return;
    }

    const maybeCv = scopeSelf.cv;
    if (maybeCv && typeof (maybeCv as OpenCVRuntime).Mat === 'function') {
      finish(maybeCv as OpenCVRuntime);
    } else if (
      maybeCv &&
      typeof (maybeCv as unknown as { then?: unknown }).then === 'function'
    ) {
      // Fallback for MODULARIZE Promise builds where onRuntimeInitialized may not fire
      (maybeCv as Promise<OpenCVRuntime>).then(
        (resolved) => {
          if (resolved && typeof resolved.Mat === 'function') {
            finish(resolved);
          }
        },
        (e) => {
          if (!settled) {
            settled = true;
            reject(e instanceof Error ? e : new Error(String(e)));
          }
        },
      );
    }
  });

  cvInstance = runtime;
  return runtime;
}

function buildDetectorParams(cv: OpenCVRuntime, imageMaxDim: number): CvDetectorParameters {
  const params = new cv.aruco_DetectorParameters();
  params.minMarkerPerimeterRate = 0.005;
  params.maxMarkerPerimeterRate = 4.0;
  params.adaptiveThreshWinSizeMin = 5;
  // Scale max adaptive window for high-MP phone photos so large markers don't hollow out
  params.adaptiveThreshWinSizeMax = imageMaxDim > 2200 ? 53 : 33;
  params.adaptiveThreshWinSizeStep = 12;
  // 0.05 handles curved marker edges near corners of wide-angle lenses
  params.polygonalApproxAccuracyRate = 0.05;
  params.minDistanceToBorder = 1;

  // Enable sub-pixel corner refinement (critical precision improvement over v1)
  params.cornerRefinementMethod = cv.CORNER_REFINE_SUBPIX ?? 1;
  params.cornerRefinementWinSize = 5;
  params.cornerRefinementMaxIterations = 30;
  params.cornerRefinementMinAccuracy = 0.01;
  return params;
}

function runArucoOnGray(
  cv: OpenCVRuntime,
  gray: CvMat,
  dictId?: number,
): ArucoMarkerDetection[] {
  return withMats((scope) => {
    const corners = scope.track(new cv.MatVector());
    const ids = scope.track(new cv.Mat());
    const resolvedDict = dictId ?? cv.DICT_4X4_50 ?? 0;
    const dict = scope.track(cv.getPredefinedDictionary(resolvedDict));
    const params = scope.track(buildDetectorParams(cv, Math.max(gray.cols, gray.rows)));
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
      const cornerMat = scope.track(corners.get(i));
      const d = cornerMat.data32F;
      markers.push({
        id,
        corners: [
          { x: d[0]!, y: d[1]! },
          { x: d[2]!, y: d[3]! },
          { x: d[4]!, y: d[5]! },
          { x: d[6]!, y: d[7]! },
        ],
      });
    }
    return markers;
  });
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
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);

    let best = runArucoOnGray(cv, gray, dictId);

    // Multi-scale fallback for noisy/slightly blurred high-MP phone photos
    const maxDim = Math.max(width, height);
    if (best.length < 4 && maxDim > 1800) {
      const scale = 1600 / maxDim;
      const smallW = Math.round(width * scale);
      const smallH = Math.round(height * scale);
      const small = scope.track(new cv.Mat());
      cv.resize(gray, small, new cv.Size(smallW, smallH), 0, 0, cv.INTER_AREA ?? 3);

      const smallMarkers = runArucoOnGray(cv, small, dictId);
      if (smallMarkers.length > best.length) {
        const invX = width / smallW;
        const invY = height / smallH;
        best = smallMarkers.map((m) => ({
          id: m.id,
          corners: [
            { x: m.corners[0].x * invX, y: m.corners[0].y * invY },
            { x: m.corners[1].x * invX, y: m.corners[1].y * invY },
            { x: m.corners[2].x * invX, y: m.corners[2].y * invY },
            { x: m.corners[3].x * invX, y: m.corners[3].y * invY },
          ],
        }));
      }
    }

    return best;
  });
}

function runCharucoOnGray(
  cv: OpenCVRuntime,
  gray: CvMat,
  cfg: CharucoBoardConfig,
): { corners: CharucoCornerDetection[]; markerCount: number } {
  return withMats((scope) => {
    const dict = scope.track(cv.getPredefinedDictionary(cv.DICT_4X4_50 ?? 0));
    const emptyIds = scope.track(new cv.Mat());
    const board = scope.track(
      new cv.aruco_CharucoBoard(
        new cv.Size(cfg.squaresX, cfg.squaresY),
        cfg.squareLengthMm,
        cfg.markerLengthMm,
        dict,
        emptyIds,
      ),
    );
    const chParams = scope.track(new cv.aruco_CharucoParameters());
    const detParams = scope.track(buildDetectorParams(cv, Math.max(gray.cols, gray.rows)));
    const refParams = scope.track(new cv.aruco_RefineParameters(10, 3, true));
    const detector = scope.track(
      new cv.aruco_CharucoDetector(board, chParams, detParams, refParams),
    );

    const chCorners = scope.track(new cv.Mat());
    const chIds = scope.track(new cv.Mat());
    const mCorners = scope.track(new cv.MatVector());
    const mIds = scope.track(new cv.Mat());

    detector.detectBoard(gray, chCorners, chIds, mCorners, mIds);

    const corners: CharucoCornerDetection[] = [];
    const n = chIds.rows;
    for (let i = 0; i < n; i++) {
      corners.push({
        id: chIds.data32S[i]!,
        x: chCorners.data32F[2 * i]!,
        y: chCorners.data32F[2 * i + 1]!,
      });
    }

    return { corners, markerCount: mIds.rows };
  });
}

function detectCharucoBoard(
  cv: OpenCVRuntime,
  rgbaBuffer: ArrayBuffer,
  width: number,
  height: number,
  cfg: CharucoBoardConfig,
): { corners: CharucoCornerDetection[]; markerCount: number } {
  return withMats((scope) => {
    const rgba = scope.track(
      cv.matFromArray(height, width, cv.CV_8UC4, new Uint8ClampedArray(rgbaBuffer)),
    );
    const gray = scope.track(new cv.Mat());
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);

    // Pass 1: native resolution (highest sub-pixel accuracy)
    let best = runCharucoOnGray(cv, gray, cfg);

    // Pass 2: downscaled ~1600px fallback (handles phone grain, mild motion blur, huge close-up markers)
    const maxDim = Math.max(width, height);
    if (best.corners.length < 12 && maxDim > 1800) {
      const scale = 1600 / maxDim;
      const smallW = Math.round(width * scale);
      const smallH = Math.round(height * scale);
      const small = scope.track(new cv.Mat());
      cv.resize(gray, small, new cv.Size(smallW, smallH), 0, 0, cv.INTER_AREA ?? 3);

      const invX = width / smallW;
      const invY = height / smallH;

      const pass2 = runCharucoOnGray(cv, small, cfg);
      if (pass2.corners.length > best.corners.length) {
        best = {
          markerCount: pass2.markerCount,
          corners: pass2.corners.map((c) => ({
            id: c.id,
            x: c.x * invX,
            y: c.y * invY,
          })),
        };
      }

      // Pass 3: histogram-equalized fallback (handles low contrast / backlit calibration shots)
      if (best.corners.length < 8) {
        const eq = scope.track(new cv.Mat());
        cv.equalizeHist(small, eq);
        const pass3 = runCharucoOnGray(cv, eq, cfg);
        if (pass3.corners.length > best.corners.length) {
          best = {
            markerCount: pass3.markerCount,
            corners: pass3.corners.map((c) => ({
              id: c.id,
              x: c.x * invX,
              y: c.y * invY,
            })),
          };
        }
      }
    } else if (best.corners.length < 8) {
      // Histogram-equalized fallback for smaller images too
      const eq = scope.track(new cv.Mat());
      cv.equalizeHist(gray, eq);
      const passEq = runCharucoOnGray(cv, eq, cfg);
      if (passEq.corners.length > best.corners.length) {
        best = passEq;
      }
    }

    return best;
  });
}

function runCameraCalibration(
  cv: OpenCVRuntime,
  views: readonly CalibrationViewInput[],
  width: number,
  height: number,
  cfg: CharucoBoardConfig,
): { camera: CameraModel; reprojectionErrorPx: number; perViewErrorsPx: number[] } {
  const validViews = views.filter((v) => v.corners.length >= 6);
  if (validViews.length < 4) {
    throw new Error(
      `Se necesitan al menos 4 fotos válidas con >= 6 esquinas ChArUco (recibidas: ${validViews.length}). Recomendado: 12–18 fotos.`,
    );
  }

  return withMats((scope) => {
    const objVec = scope.track(new cv.MatVector());
    const imgVec = scope.track(new cv.MatVector());
    const colsInner = cfg.squaresX - 1;

    for (const view of validViews) {
      const n = view.corners.length;
      const objArr = new Float32Array(n * 3);
      const imgArr = new Float32Array(n * 2);

      for (let i = 0; i < n; i++) {
        const c = view.corners[i]!;
        const col = c.id % colsInner;
        const row = Math.floor(c.id / colsInner);
        objArr[3 * i] = col * cfg.squareLengthMm;
        objArr[3 * i + 1] = row * cfg.squareLengthMm;
        objArr[3 * i + 2] = 0;
        imgArr[2 * i] = c.x;
        imgArr[2 * i + 1] = c.y;
      }

      const objMat = scope.track(cv.matFromArray(n, 1, cv.CV_32FC3, objArr));
      const imgMat = scope.track(cv.matFromArray(n, 1, cv.CV_32FC2, imgArr));
      objVec.push_back(objMat);
      imgVec.push_back(imgMat);
    }

    const K = scope.track(new cv.Mat());
    const dist = scope.track(new cv.Mat());
    const rvecs = scope.track(new cv.MatVector());
    const tvecs = scope.track(new cv.MatVector());
    const stdInt = scope.track(new cv.Mat());
    const stdExt = scope.track(new cv.Mat());
    const perView = scope.track(new cv.Mat());

    // Exact cv::calib3d bit flags (NOTE: in OpenCV.js 4.8 embind, cv.CALIB_FIX_K3 collides with
    // cv::fisheye::CALIB_FIX_K3 = 64 instead of 0x0080 = 128, so we use the verified C++ bit values):
    //   0x0002 = CALIB_FIX_ASPECT_RATIO (square CMOS pixels: fx === fy)
    //   0x0008 = CALIB_ZERO_TANGENT_DIST (p1 = p2 = 0, prevents asymmetric corner skew)
    //   0x0080 = CALIB_FIX_K3 (k3 = 0, prevents r^6 corner blow-up / overfitting)
    const CALIB_FLAGS_STABLE = 0x0002 | 0x0008 | 0x0080;

    const rms = cv.calibrateCameraExtended(
      objVec,
      imgVec,
      new cv.Size(width, height),
      K,
      dist,
      rvecs,
      tvecs,
      stdInt,
      stdExt,
      perView,
      CALIB_FLAGS_STABLE,
    );

    const kData = K.data64F;
    const dData = dist.data64F;
    const perViewErrorsPx: number[] = [];
    for (let i = 0; i < perView.rows; i++) {
      perViewErrorsPx.push(perView.data64F[i] ?? 0);
    }

    const camera: CameraModel = {
      width,
      height,
      intrinsics: {
        fx: kData[0]!,
        fy: kData[4]!,
        cx: kData[2]!,
        cy: kData[5]!,
      },
      distortion: {
        k1: dData[0] ?? 0,
        k2: dData[1] ?? 0,
        p1: dData[2] ?? 0,
        p2: dData[3] ?? 0,
        k3: dData[4] ?? 0,
      },
    };

    return { camera, reprojectionErrorPx: rms, perViewErrorsPx };
  });
}

function undistortRgbaImage(
  cv: OpenCVRuntime,
  rgbaBuffer: ArrayBuffer,
  width: number,
  height: number,
  camera: CameraModel,
): ArrayBuffer {
  return withMats((scope) => {
    const src = scope.track(
      cv.matFromArray(height, width, cv.CV_8UC4, new Uint8ClampedArray(rgbaBuffer)),
    );
    const dst = scope.track(new cv.Mat());
    const { fx, fy, cx, cy } = camera.intrinsics;
    const { k1, k2, p1, p2, k3 } = camera.distortion;

    const K = scope.track(
      cv.matFromArray(3, 3, cv.CV_64F, [fx, 0, cx, 0, fy, cy, 0, 0, 1]),
    );
    const dist = scope.track(cv.matFromArray(1, 5, cv.CV_64F, [k1, k2, p1, p2, k3]));

    cv.undistort(src, dst, K, dist);

    // Copy result bytes out of WASM heap before MatScope frees dst
    const copy = new Uint8ClampedArray(dst.data);
    return copy.buffer;
  });
}

self.onmessage = async (event: MessageEvent<VisionRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'init') {
      const cv = await loadOpenCV(req.opencvUrl);
      const buildLine = cv.getBuildInformation().split('\n')[0]?.trim() || 'OpenCV.js 4.8+';
      const resp: VisionResponse = {
        id: req.id,
        ok: true,
        type: 'init',
        version: buildLine,
        hasSubpix: typeof cv.CORNER_REFINE_SUBPIX === 'number',
        hasCharucoCalibration:
          typeof cv.aruco_CharucoDetector === 'function' &&
          typeof cv.calibrateCameraExtended === 'function',
      };
      self.postMessage(resp);
      return;
    }

    if (!cvInstance) {
      throw new Error('OpenCV no fue inicializado en el worker.');
    }

    switch (req.type) {
      case 'detectAruco': {
        const markers = detectArucoMarkers(
          cvInstance,
          req.rgbaBuffer,
          req.width,
          req.height,
          req.dictId,
        );
        self.postMessage({ id: req.id, ok: true, type: 'detectAruco', markers } satisfies VisionResponse);
        break;
      }
      case 'detectCharuco': {
        const res = detectCharucoBoard(
          cvInstance,
          req.rgbaBuffer,
          req.width,
          req.height,
          req.board,
        );
        self.postMessage({
          id: req.id,
          ok: true,
          type: 'detectCharuco',
          corners: res.corners,
          markerCount: res.markerCount,
        } satisfies VisionResponse);
        break;
      }
      case 'calibrateCamera': {
        const res = runCameraCalibration(
          cvInstance,
          req.views,
          req.width,
          req.height,
          req.board,
        );
        self.postMessage({
          id: req.id,
          ok: true,
          type: 'calibrateCamera',
          camera: res.camera,
          reprojectionErrorPx: res.reprojectionErrorPx,
          perViewErrorsPx: res.perViewErrorsPx,
        } satisfies VisionResponse);
        break;
      }
      case 'undistortImage': {
        const outBuf = undistortRgbaImage(
          cvInstance,
          req.rgbaBuffer,
          req.width,
          req.height,
          req.camera,
        );
        const resp: VisionResponse = {
          id: req.id,
          ok: true,
          type: 'undistortImage',
          rgbaBuffer: outBuf,
          width: req.width,
          height: req.height,
        };
        self.postMessage(resp, [outBuf]);
        break;
      }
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
