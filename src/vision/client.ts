import type { ArucoMarkerDetection, CameraModel } from '../core/types.ts';
import type {
  CalibrationViewInput,
  CharucoBoardConfig,
  CharucoCornerDetection,
  VisionRequest,
  VisionResponse,
} from './protocol.ts';

interface PendingCall {
  resolve: (resp: VisionResponse) => void;
  reject: (err: Error) => void;
}

export class VisionClient {
  private readonly worker: Worker;
  private nextId = 1;
  private readonly pending = new Map<number, PendingCall>();

  constructor() {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), {
      type: 'module',
    });

    this.worker.onmessage = (ev: MessageEvent<VisionResponse>) => {
      const resp = ev.data;
      const call = this.pending.get(resp.id);
      if (!call) return;
      this.pending.delete(resp.id);
      if (!resp.ok) {
        call.reject(new Error(resp.error));
      } else {
        call.resolve(resp);
      }
    };

    this.worker.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || 'Error inesperado en OpenCV Worker.');
      for (const call of this.pending.values()) call.reject(err);
      this.pending.clear();
    };
  }

  private send(req: VisionRequest, transfer: Transferable[] = []): Promise<VisionResponse> {
    return new Promise((resolve, reject) => {
      this.pending.set(req.id, { resolve, reject });
      this.worker.postMessage(req, transfer);
    });
  }

  async init(
    opencvUrl = './opencv.js',
  ): Promise<{ version: string; hasSubpix: boolean; hasCharucoCalibration: boolean }> {
    const id = this.nextId++;
    const resp = await this.send({ id, type: 'init', opencvUrl });
    if (resp.ok && resp.type === 'init') {
      return {
        version: resp.version,
        hasSubpix: resp.hasSubpix,
        hasCharucoCalibration: resp.hasCharucoCalibration,
      };
    }
    throw new Error('Respuesta inesperada al inicializar OpenCV.');
  }

  async detectAruco(
    imageData: ImageData,
    dictId?: number,
  ): Promise<readonly ArucoMarkerDetection[]> {
    const id = this.nextId++;
    const copy = imageData.data.slice().buffer;
    const resp = await this.send(
      {
        id,
        type: 'detectAruco',
        rgbaBuffer: copy,
        width: imageData.width,
        height: imageData.height,
        dictId,
      },
      [copy],
    );
    if (resp.ok && resp.type === 'detectAruco') {
      return resp.markers;
    }
    throw new Error('Respuesta inesperada de detectAruco.');
  }

  async detectCharuco(
    imageData: ImageData,
    board: CharucoBoardConfig,
  ): Promise<{ corners: readonly CharucoCornerDetection[]; markerCount: number }> {
    const id = this.nextId++;
    const copy = imageData.data.slice().buffer;
    const resp = await this.send(
      {
        id,
        type: 'detectCharuco',
        rgbaBuffer: copy,
        width: imageData.width,
        height: imageData.height,
        board,
      },
      [copy],
    );
    if (resp.ok && resp.type === 'detectCharuco') {
      return { corners: resp.corners, markerCount: resp.markerCount };
    }
    throw new Error('Respuesta inesperada de detectCharuco.');
  }

  async calibrateCamera(
    views: readonly CalibrationViewInput[],
    width: number,
    height: number,
    board: CharucoBoardConfig,
  ): Promise<{
    camera: CameraModel;
    reprojectionErrorPx: number;
    perViewErrorsPx: readonly number[];
  }> {
    const id = this.nextId++;
    const resp = await this.send({
      id,
      type: 'calibrateCamera',
      views,
      width,
      height,
      board,
    });
    if (resp.ok && resp.type === 'calibrateCamera') {
      return {
        camera: resp.camera,
        reprojectionErrorPx: resp.reprojectionErrorPx,
        perViewErrorsPx: resp.perViewErrorsPx,
      };
    }
    throw new Error('Respuesta inesperada de calibrateCamera.');
  }

  async undistortImage(imageData: ImageData, camera: CameraModel): Promise<ImageData> {
    const id = this.nextId++;
    const copy = imageData.data.slice().buffer;
    const resp = await this.send(
      {
        id,
        type: 'undistortImage',
        rgbaBuffer: copy,
        width: imageData.width,
        height: imageData.height,
        camera,
      },
      [copy],
    );
    if (resp.ok && resp.type === 'undistortImage') {
      return new ImageData(new Uint8ClampedArray(resp.rgbaBuffer), resp.width, resp.height);
    }
    throw new Error('Respuesta inesperada de undistortImage.');
  }

  dispose(): void {
    this.worker.terminate();
    for (const call of this.pending.values()) {
      call.reject(new Error('VisionClient cerrado.'));
    }
    this.pending.clear();
  }
}
