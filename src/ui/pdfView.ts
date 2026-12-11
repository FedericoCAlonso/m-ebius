import { SHEET_TEMPLATES } from '../core/geometry/templates.ts';
import {
  CHARUCO_SPECS,
  generateCharucoCalibrationPdf,
  generateReferenceSheetPdf,
} from '../pdf/generator.ts';
import { downloadBytes } from './imageUtils.ts';

export function mountPdfView(container: HTMLElement): void {
  container.innerHTML = `
    <div class="card">
      <h2>1. Tablero ChArUco para Calibración de Cámara (una sola vez por lente)</h2>
      <p class="muted">
        PDF vectorial exacto en milímetros con regla de control de 100 mm.
        Imprimilo al <strong>100% (escala real, sin ajustar a página)</strong> y pegalo sobre una superficie rígida y plana.
      </p>
      <div class="grid-2" style="margin-top: 14px;">
        <div class="card" style="margin-bottom: 0; background: var(--surface-2);">
          <h3>ChArUco A4 (recomendado para empezar)</h3>
          <p class="muted">
            Grilla ${CHARUCO_SPECS.A4.squaresX}×${CHARUCO_SPECS.A4.squaresY} · celda ${CHARUCO_SPECS.A4.squareLengthMm} mm · marcador ${CHARUCO_SPECS.A4.markerLengthMm} mm (DICT_4X4_50).
          </p>
          <button class="btn btn-primary" data-pdf-charuco="A4" type="button">Descargar PDF ChArUco A4</button>
        </div>
        <div class="card" style="margin-bottom: 0; background: var(--surface-2);">
          <h3>ChArUco A3 (ideal para gran angular 0.5x)</h3>
          <p class="muted">
            Grilla ${CHARUCO_SPECS.A3.squaresX}×${CHARUCO_SPECS.A3.squaresY} · celda ${CHARUCO_SPECS.A3.squareLengthMm} mm · marcador ${CHARUCO_SPECS.A3.markerLengthMm} mm (DICT_4X4_50).
          </p>
          <button class="btn btn-primary" data-pdf-charuco="A3" type="button">Descargar PDF ChArUco A3</button>
        </div>
      </div>
      <div class="alert" style="margin-top: 14px;">
        <strong>Consejos para las 12–18 fotos de calibración:</strong>
        <ul style="margin: 6px 0 0; padding-left: 18px;" class="muted">
          <li>Usá siempre la misma lente sin zoom digital (hacé una calibración para <code>1x</code> y otra para <code>0.5x</code>).</li>
          <li>Llevá el tablero por el centro y por las <strong>4 esquinas de la foto</strong> (clave para medir bien la distorsión radial).</li>
          <li>Incliná el tablero en distintos ángulos (15°–40° en ambos ejes) y variá ligeramente la distancia.</li>
          <li>Evitá reflejos de luz sobre las casillas negras y asegurate de que el papel esté bien plano.</li>
        </ul>
      </div>
    </div>

    <div class="card">
      <h2>2. Hojas de Referencia ArUco (opcionales para relevamiento)</h2>
      <p class="muted">
        Todos los marcadores respetan márgenes seguros de impresora (≥ 14 mm del borde) e incluyen barra de verificación de 100 mm.
        En Möbius v2 usamos las <strong>16 esquinas sub-píxel</strong> de cada hoja.
      </p>
      <div class="grid-3" style="margin-top: 14px;">
        ${SHEET_TEMPLATES.map((tpl) => {
          const m0 = tpl.markers[0]!;
          const m1 = tpl.markers[1]!;
          const m2 = tpl.markers[2]!;
          const spanX = Math.abs(m1.centerMm.x - m0.centerMm.x);
          const spanY = Math.abs(m2.centerMm.y - m0.centerMm.y);
          const ids = tpl.markers.map((m) => m.id).join(', ');
          return `
            <div class="card" style="margin-bottom: 0; background: var(--surface-2);">
              <h3>Hoja ${tpl.name} (${tpl.pageWidthMm}×${tpl.pageHeightMm} mm)</h3>
              <p class="muted">
                IDs: <span class="mono">${ids}</span><br/>
                Centros: ${spanX}×${spanY} mm · Marcador: ${m0.markerSizeMm} mm
              </p>
              <button class="btn" data-pdf-sheet="${tpl.name}" type="button">Descargar PDF ${tpl.name}</button>
            </div>
          `;
        }).join('')}
      </div>
    </div>
  `;

  container.querySelectorAll<HTMLButtonElement>('[data-pdf-charuco]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const fmt = btn.dataset.pdfCharuco as 'A4' | 'A3';
      btn.disabled = true;
      try {
        const bytes = await generateCharucoCalibrationPdf(fmt);
        downloadBytes(bytes, `mobius_calibracion_charuco_${fmt}.pdf`, 'application/pdf');
      } finally {
        btn.disabled = false;
      }
    });
  });

  container.querySelectorAll<HTMLButtonElement>('[data-pdf-sheet]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const name = btn.dataset.pdfSheet as 'A5' | 'A4' | 'A3';
      btn.disabled = true;
      try {
        const bytes = await generateReferenceSheetPdf(name);
        downloadBytes(bytes, `mobius_hoja_aruco_${name}.pdf`, 'application/pdf');
      } finally {
        btn.disabled = false;
      }
    });
  });
}
