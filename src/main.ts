import './styles.css';
import { mountCalibrationView } from './ui/calibrationView.ts';
import { mountFieldTestView } from './ui/fieldTestView.ts';
import { mountPdfView } from './ui/pdfView.ts';
import { VisionClient } from './vision/client.ts';

async function bootstrap(): Promise<void> {
  const vision = new VisionClient();

  const dot = document.getElementById('cv-dot');
  const statusEl = document.getElementById('cv-status');

  const baseUrl = new URL(import.meta.env.BASE_URL, window.location.origin);
  const opencvUrl = new URL('opencv.js', baseUrl).href;

  const visionReady = vision
    .init(opencvUrl)
    .then((info) => {
      if (dot) dot.className = 'status-dot ready';
      if (statusEl) {
        statusEl.textContent = `OpenCV listo · Subpixel ${info.hasSubpix ? 'ON' : 'OFF'} · ChArUco ${info.hasCharucoCalibration ? 'ON' : 'OFF'}`;
      }
    })
    .catch((err: unknown) => {
      if (dot) dot.className = 'status-dot error';
      if (statusEl) {
        statusEl.textContent = `Error OpenCV: ${err instanceof Error ? err.message : String(err)}`;
      }
      throw err;
    });

  const calPanel = document.getElementById('panel-calibration')!;
  const pdfPanel = document.getElementById('panel-pdfs')!;
  const fieldPanel = document.getElementById('panel-field')!;

  mountPdfView(pdfPanel);
  const fieldHandle = mountFieldTestView(fieldPanel, vision, visionReady);
  mountCalibrationView(calPanel, vision, visionReady, () => {
    void fieldHandle.refreshProfiles();
  });

  // Tab navigation
  const tabButtons = document.querySelectorAll<HTMLButtonElement>('nav.tabs button[data-tab]');
  const panels: Record<string, HTMLElement> = {
    calibration: calPanel,
    pdfs: pdfPanel,
    field: fieldPanel,
  };

  tabButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab!;
      tabButtons.forEach((b) => b.classList.toggle('active', b === btn));
      for (const [key, panel] of Object.entries(panels)) {
        panel.classList.toggle('active', key === target);
      }
    });
  });

  await visionReady.catch(() => {
    // Error already rendered in header status pill
  });
}

void bootstrap();
