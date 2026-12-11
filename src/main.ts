import { VisionClient } from './vision/client.ts';

async function bootstrap(): Promise<void> {
  const statusEl = document.getElementById('status');
  const vision = new VisionClient();
  try {
    const info = await vision.init('./opencv.js');
    if (statusEl) {
      statusEl.textContent = `OpenCV Worker listo (${info.version}) · Subpixel: ${info.hasSubpix ? 'sí' : 'fallback'}`;
    }
  } catch (err) {
    if (statusEl) {
      statusEl.textContent = `Error cargando OpenCV: ${err instanceof Error ? err.message : String(err)}`;
    }
  }
}

void bootstrap();
