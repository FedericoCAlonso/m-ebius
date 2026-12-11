import type { ArucoMarkerDetection } from '../core/types.ts';
import type { VisionRequest, VisionResponse } from './protocol.ts';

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

  async init(opencvUrl = './opencv.js'): Promise<{ version: string; hasSubpix: boolean }> {
    const id = this.nextId++;
    const resp = await this.send({ id, type: 'init', opencvUrl });
    if (resp.ok && resp.type === 'init') {
      return { version: resp.version, hasSubpix: resp.hasSubpix };
    }
    throw new Error('Respuesta inesperada al inicializar OpenCV.');
  }

  async detectAruco(imageData: ImageData, dictId?: number): Promise<readonly ArucoMarkerDetection[]> {
    const id = this.nextId++;
    // Clone underlying buffer before transferring so caller keeps their ImageData intact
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

  dispose(): void {
    this.worker.terminate();
    for (const call of this.pending.values()) {
      call.reject(new Error('VisionClient cerrado.'));
    }
    this.pending.clear();
  }
}
