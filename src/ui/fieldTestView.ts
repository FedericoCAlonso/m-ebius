import { adaptCameraToImage } from '../core/camera/model.ts';
import {
  measureDistanceOnPlane,
  plane2DToPixel,
} from '../core/geometry/plane.ts';
import { solvePlane } from '../core/geometry/solver.ts';
import {
  groupMarkersByMode,
  orderRectangleCornersCW,
  type DetectionPatternMode,
} from '../core/geometry/templates.ts';
import type {
  CameraModel,
  CameraProfile,
  DetectedSheet,
  DistanceConstraint,
  PlaneAnchor,
  PlaneSolution,
  Point2D,
} from '../core/types.ts';
import { listCameraProfiles } from '../storage/db.ts';
import type { VisionClient } from '../vision/client.ts';
import { decodeImageFile, escapeHtml } from './imageUtils.ts';

type ClickTool = 'idle' | 'rect_corners' | 'add_laser' | 'measure';

interface FieldMeasurement {
  readonly id: number;
  readonly p1: Point2D;
  readonly p2: Point2D;
  readonly distMm: number;
}

export interface FieldTestViewHandle {
  refreshProfiles(): Promise<void>;
}

export function mountFieldTestView(
  container: HTMLElement,
  vision: VisionClient,
  visionReady: Promise<void>,
): FieldTestViewHandle {
  let profiles: CameraProfile[] = [];
  let imageCanvasSource: HTMLCanvasElement | null = null;
  let imageData: ImageData | null = null;
  let adaptedCamera: CameraModel | null = null;
  let aspectWarning: string | null = null;

  let activeAnchor: PlaneAnchor | null = null;
  let detectedSheets: DetectedSheet[] = [];
  let selectedSheetIndices = new Set<number>();
  let rectCorners: Point2D[] = [];
  let laserConstraints: DistanceConstraint[] = [];
  let pendingLaserPt: Point2D | null = null;

  let solution: PlaneSolution | null = null;
  let measurements: FieldMeasurement[] = [];
  let nextMeasId = 1;
  let pendingMeasPt: Point2D | null = null;
  let tool: ClickTool = 'idle';

  container.innerHTML = `
    <div class="field-workspace">
      <div>
        <div class="card">
          <h3>1. Perfil y Foto</h3>
          <label class="muted" style="display: block; margin-bottom: 8px;">
            Perfil de cámara:
            <select id="ft-profile" style="width: 100%; margin-top: 4px;"></select>
          </label>
          <button class="btn btn-primary" id="ft-btn-photo" type="button" style="width: 100%;">Cargar foto de prueba</button>
          <input type="file" id="ft-photo-input" accept="image/*" style="display: none;" />
          <div id="ft-cam-alert"></div>
        </div>

        <div class="card">
          <h3>2. Anclar Plano (ArUco opcional)</h3>
          <div class="row" style="margin-bottom: 10px;">
            <label class="muted">Ancho (mm)<br/><input type="number" id="ft-rect-w" value="800" min="1" /></label>
            <label class="muted">Alto (mm)<br/><input type="number" id="ft-rect-h" value="1000" min="1" /></label>
          </div>
          <label class="muted" style="display: block; margin-bottom: 8px;">
            Patrón ArUco impreso:
            <select id="ft-pattern-mode" style="width: 100%; margin-top: 4px;">
              <option value="auto">Auto (ChArUco A4 o Hojas v2)</option>
              <option value="sheets_v2">Hoja ArUco v2 (A5 / A4 / A3)</option>
              <option value="charuco_a4">Tablero ChArUco A4 (5×7, 34 mm)</option>
              <option value="charuco_a3">Tablero ChArUco A3 (5×7, 50 mm)</option>
              <option value="sheets_v1">Hoja ArUco v1 legacy (A5 110×170 / A4 170×260)</option>
            </select>
          </label>
          <div class="row" style="margin-bottom: 10px;">
            <button class="btn" id="ft-btn-rect" type="button" disabled style="flex: 1;">Rectángulo W×H (4 clics)</button>
            <button class="btn" id="ft-btn-aruco" type="button" disabled style="flex: 1;">Detectar ArUco</button>
          </div>
          <div id="ft-sheets-selector"></div>
          <hr style="border: 0; border-top: 1px solid var(--border); margin: 12px 0;" />
          <h3>3. Refuerzo con Láser (opcional)</h3>
          <div class="row">
            <input type="number" id="ft-laser-mm" value="2000" min="1" placeholder="mm reales" />
            <button class="btn btn-sm" id="ft-btn-laser" type="button" disabled>+ Marcar tramo láser</button>
          </div>
          <div id="ft-laser-list" style="margin-top: 8px;"></div>
        </div>

        <div class="card">
          <h3>4. Diagnóstico y Medición</h3>
          <div id="ft-diagnostics" class="muted">Cargá una foto y anclá un plano para empezar.</div>
          <div class="row" style="margin-top: 10px;">
            <button class="btn btn-primary" id="ft-btn-measure" type="button" disabled style="flex: 1;">Medir (2 clics)</button>
            <button class="btn btn-sm" id="ft-btn-clear-meas" type="button">Limpiar</button>
          </div>
          <div id="ft-meas-list"></div>
        </div>
      </div>

      <div class="card" style="margin-bottom: 0;">
        <div id="ft-hint" class="step-hint">Seleccioná un perfil calibrado y cargá una foto real (ej. un tablero eléctrico o una pared).</div>
        <div class="preview-box" style="min-height: 440px;">
          <canvas id="ft-canvas" style="cursor: crosshair;"></canvas>
        </div>
      </div>
    </div>
    <canvas id="ft-loupe" class="loupe-canvas" width="150" height="150"></canvas>
  `;

  const profileSelect = container.querySelector<HTMLSelectElement>('#ft-profile')!;
  const btnPhoto = container.querySelector<HTMLButtonElement>('#ft-btn-photo')!;
  const photoInput = container.querySelector<HTMLInputElement>('#ft-photo-input')!;
  const camAlertEl = container.querySelector<HTMLDivElement>('#ft-cam-alert')!;
  const rectWInput = container.querySelector<HTMLInputElement>('#ft-rect-w')!;
  const rectHInput = container.querySelector<HTMLInputElement>('#ft-rect-h')!;
  const patternModeSelect = container.querySelector<HTMLSelectElement>('#ft-pattern-mode')!;
  const sheetsSelectorEl = container.querySelector<HTMLDivElement>('#ft-sheets-selector')!;
  const btnRect = container.querySelector<HTMLButtonElement>('#ft-btn-rect')!;
  const btnAruco = container.querySelector<HTMLButtonElement>('#ft-btn-aruco')!;
  const laserMmInput = container.querySelector<HTMLInputElement>('#ft-laser-mm')!;
  const btnLaser = container.querySelector<HTMLButtonElement>('#ft-btn-laser')!;
  const laserListEl = container.querySelector<HTMLDivElement>('#ft-laser-list')!;
  const diagnosticsEl = container.querySelector<HTMLDivElement>('#ft-diagnostics')!;
  const btnMeasure = container.querySelector<HTMLButtonElement>('#ft-btn-measure')!;
  const btnClearMeas = container.querySelector<HTMLButtonElement>('#ft-btn-clear-meas')!;
  const measListEl = container.querySelector<HTMLDivElement>('#ft-meas-list')!;
  const hintEl = container.querySelector<HTMLDivElement>('#ft-hint')!;
  const canvas = container.querySelector<HTMLCanvasElement>('#ft-canvas')!;
  const loupe = container.querySelector<HTMLCanvasElement>('#ft-loupe')!;

  function setHint(text: string): void {
    hintEl.textContent = text;
  }

  function updateAdaptedCamera(): void {
    adaptedCamera = null;
    aspectWarning = null;
    camAlertEl.innerHTML = '';

    const prof = profiles.find((p) => p.id === profileSelect.value);
    if (!prof || !imageData) return;

    const adapted = adaptCameraToImage(prof, imageData.width, imageData.height);
    adaptedCamera = adapted.camera;
    aspectWarning = adapted.aspectRatioWarning;

    const infoLine = `${imageData.width}×${imageData.height} · ${adapted.rotated ? 'rotado 90° · ' : ''}escala ${(adapted.scaleFactor * 100).toFixed(0)}%`;
    if (aspectWarning) {
      camAlertEl.innerHTML = `<div class="alert warn">${escapeHtml(aspectWarning)}</div>`;
    } else {
      camAlertEl.innerHTML = `<div class="alert ok">Perfil adaptado: ${escapeHtml(infoLine)}</div>`;
    }

    if (activeAnchor) {
      recomputePlane();
    }
  }

  function recomputePlane(): void {
    if (!adaptedCamera || !activeAnchor) {
      solution = null;
      renderDiagnostics();
      redraw();
      return;
    }

    try {
      solution = solvePlane(adaptedCamera, activeAnchor, { distances: laserConstraints });
      btnLaser.disabled = false;
      btnMeasure.disabled = false;

      // Recalculate existing measurements with updated plane
      measurements = measurements.map((m) => {
        const res = measureDistanceOnPlane(adaptedCamera!, solution!.plane, m.p1, m.p2);
        return res ? { ...m, distMm: res.distMm } : m;
      });
    } catch (err) {
      solution = null;
      diagnosticsEl.innerHTML = `<div class="alert error">${escapeHtml(err instanceof Error ? err.message : String(err))}</div>`;
    }

    renderDiagnostics();
    renderLaserList();
    renderMeasurementsList();
    redraw();
  }

  function renderDiagnostics(): void {
    if (!solution) {
      diagnosticsEl.innerHTML = '<span class="muted">Sin plano resuelto todavía.</span>';
      return;
    }
    const d = solution.diagnostics;
    const badgeCls =
      d.confidence === 'high'
        ? 'badge-high'
        : d.confidence === 'medium'
          ? 'badge-medium'
          : 'badge-low';
    const label =
      d.confidence === 'high' ? 'Alta' : d.confidence === 'medium' ? 'Media' : 'Baja';

    diagnosticsEl.innerHTML = `
      <div class="row" style="margin-bottom: 6px;">
        <strong>Confianza:</strong> <span class="badge ${badgeCls}">${label}</span>
      </div>
      <div class="muted mono">
        Ángulo vista: ${d.viewingAngleDeg.toFixed(1)}°<br/>
        Resolución: ${d.mmPerPx.toFixed(2)} mm/px<br/>
        ${d.reprojRmsePx !== null ? `Reproyección: ${d.reprojRmsePx.toFixed(2)} px<br/>` : ''}
        ${d.maxLaserErrorMm !== null ? `Máx error láser: ${d.maxLaserErrorMm.toFixed(2)} mm` : ''}
      </div>
      ${d.warnings.map((w) => `<div class="alert warn">${escapeHtml(w)}</div>`).join('')}
    `;
  }

  function renderLaserList(): void {
    if (laserConstraints.length === 0) {
      laserListEl.innerHTML = '';
      return;
    }
    laserListEl.innerHTML = laserConstraints
      .map((lc, i) => {
        const res = solution?.diagnostics.laserResiduals[i];
        const errTxt = res ? ` (err ${res.errorMm >= 0 ? '+' : ''}${res.errorMm.toFixed(1)} mm)` : '';
        return `
          <div class="row" style="justify-content: space-between; font-size: 12px; padding: 4px 0;">
            <span class="mono">Láser #${i + 1}: ${lc.lengthMm} mm${errTxt}</span>
            <button class="btn btn-sm btn-danger" data-del-laser="${i}" type="button">×</button>
          </div>
        `;
      })
      .join('');

    laserListEl.querySelectorAll<HTMLButtonElement>('[data-del-laser]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.delLaser);
        laserConstraints = laserConstraints.filter((_, i) => i !== idx);
        recomputePlane();
      });
    });
  }

  function renderMeasurementsList(): void {
    if (measurements.length === 0) {
      measListEl.innerHTML = '';
      return;
    }
    measListEl.innerHTML = `
      <table class="data-table">
        <thead><tr><th>#</th><th>Distancia</th><th></th></tr></thead>
        <tbody>
          ${measurements
            .map(
              (m) => `
                <tr>
                  <td class="mono">${m.id}</td>
                  <td class="mono"><strong>${m.distMm.toFixed(1)} mm</strong> (${(m.distMm / 10).toFixed(2)} cm)</td>
                  <td><button class="btn btn-sm btn-danger" data-del-meas="${m.id}" type="button">×</button></td>
                </tr>
              `,
            )
            .join('')}
        </tbody>
      </table>
    `;

    measListEl.querySelectorAll<HTMLButtonElement>('[data-del-meas]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = Number(btn.dataset.delMeas);
        measurements = measurements.filter((m) => m.id !== id);
        renderMeasurementsList();
        redraw();
      });
    });
  }

  function redraw(): void {
    if (!imageCanvasSource) return;
    canvas.width = imageCanvasSource.width;
    canvas.height = imageCanvasSource.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(imageCanvasSource, 0, 0);

    const scaleStroke = Math.max(1, canvas.width / 1200);

    // Draw metric grid on solved plane (adaptive range around anchor, strictly clipped to canvas)
    if (solution && adaptedCamera) {
      let minX = -300, maxX = 900, minY = -300, maxY = 900, step = 100;
      if (activeAnchor?.type === 'known_rectangle') {
        const pad = Math.max(200, Math.round(Math.max(activeAnchor.widthMm, activeAnchor.heightMm) * 0.25));
        minX = -pad;
        maxX = activeAnchor.widthMm + pad;
        minY = -pad;
        maxY = activeAnchor.heightMm + pad;
        step = Math.max(50, Math.round(Math.max(activeAnchor.widthMm, activeAnchor.heightMm) / 10 / 50) * 50);
      } else if (activeAnchor?.type === 'aruco_sheets' && activeAnchor.sheets.length > 0) {
        const s0 = activeAnchor.sheets[0]!.template;
        minX = -400;
        maxX = s0.pageWidthMm + 600;
        minY = -400;
        maxY = s0.pageHeightMm + 600;
        step = 100;
      }

      const maxSegLenPx = Math.max(canvas.width, canvas.height) * 0.6;
      const inBounds = (p: Point2D): boolean =>
        p.x >= -canvas.width * 0.5 &&
        p.x <= canvas.width * 1.5 &&
        p.y >= -canvas.height * 0.5 &&
        p.y <= canvas.height * 1.5;

      ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
      ctx.lineWidth = 1.2 * scaleStroke;
      ctx.beginPath();
      for (let x = minX; x <= maxX; x += step) {
        let prev: Point2D | null = null;
        for (let y = minY; y <= maxY; y += step) {
          const p = plane2DToPixel(adaptedCamera, solution.plane, { x, y });
          const valid = p !== null && inBounds(p);
          if (valid && prev && Math.hypot(p.x - prev.x, p.y - prev.y) < maxSegLenPx) {
            ctx.moveTo(prev.x, prev.y);
            ctx.lineTo(p.x, p.y);
          }
          prev = valid ? p : null;
        }
      }
      for (let y = minY; y <= maxY; y += step) {
        let prev: Point2D | null = null;
        for (let x = minX; x <= maxX; x += step) {
          const p = plane2DToPixel(adaptedCamera, solution.plane, { x, y });
          const valid = p !== null && inBounds(p);
          if (valid && prev && Math.hypot(p.x - prev.x, p.y - prev.y) < maxSegLenPx) {
            ctx.moveTo(prev.x, prev.y);
            ctx.lineTo(p.x, p.y);
          }
          prev = valid ? p : null;
        }
      }
      ctx.stroke();

      // Local plane axes (X = red, Y = green, 100 mm) at plane origin
      const oPx = plane2DToPixel(adaptedCamera, solution.plane, { x: 0, y: 0 });
      const xPx = plane2DToPixel(adaptedCamera, solution.plane, { x: 100, y: 0 });
      const yPx = plane2DToPixel(adaptedCamera, solution.plane, { x: 0, y: 100 });
      if (oPx && xPx && inBounds(oPx) && inBounds(xPx)) {
        ctx.strokeStyle = '#f87171';
        ctx.lineWidth = 2.5 * scaleStroke;
        ctx.beginPath();
        ctx.moveTo(oPx.x, oPx.y);
        ctx.lineTo(xPx.x, xPx.y);
        ctx.stroke();
      }
      if (oPx && yPx && inBounds(oPx) && inBounds(yPx)) {
        ctx.strokeStyle = '#34d399';
        ctx.lineWidth = 2.5 * scaleStroke;
        ctx.beginPath();
        ctx.moveTo(oPx.x, oPx.y);
        ctx.lineTo(yPx.x, yPx.y);
        ctx.stroke();
      }
    }

    // Draw detected ArUco markers (selected = green, unselected = dim gray)
    detectedSheets.forEach((sheet, sIdx) => {
      const isSelected = selectedSheetIndices.has(sIdx);
      for (const m of sheet.detections) {
        ctx.strokeStyle = isSelected ? '#34d399' : 'rgba(148, 163, 184, 0.45)';
        ctx.lineWidth = (isSelected ? 2.5 : 1.5) * scaleStroke;
        ctx.beginPath();
        ctx.moveTo(m.corners[0].x, m.corners[0].y);
        for (let k = 1; k < 4; k++) ctx.lineTo(m.corners[k]!.x, m.corners[k]!.y);
        ctx.closePath();
        ctx.stroke();
      }
    });

    // Draw rectangle corners
    if (rectCorners.length > 0) {
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 2.5 * scaleStroke;
      ctx.beginPath();
      ctx.moveTo(rectCorners[0]!.x, rectCorners[0]!.y);
      for (let i = 1; i < rectCorners.length; i++) ctx.lineTo(rectCorners[i]!.x, rectCorners[i]!.y);
      if (rectCorners.length === 4) ctx.closePath();
      ctx.stroke();

      rectCorners.forEach((pt, idx) => {
        drawDot(ctx, pt, '#fbbf24', 5 * scaleStroke, `${idx + 1}`, scaleStroke);
      });
    }

    // Draw laser reinforcement segments
    laserConstraints.forEach((lc, idx) => {
      ctx.strokeStyle = '#c084fc';
      ctx.lineWidth = 3 * scaleStroke;
      ctx.beginPath();
      ctx.moveTo(lc.p1Px.x, lc.p1Px.y);
      ctx.lineTo(lc.p2Px.x, lc.p2Px.y);
      ctx.stroke();
      drawDot(ctx, lc.p1Px, '#c084fc', 5 * scaleStroke, `L${idx + 1}`, scaleStroke);
      drawDot(ctx, lc.p2Px, '#c084fc', 5 * scaleStroke, '', scaleStroke);
    });
    if (pendingLaserPt) {
      drawDot(ctx, pendingLaserPt, '#c084fc', 6 * scaleStroke, 'L?', scaleStroke);
    }

    // Draw measurements
    for (const m of measurements) {
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 3 * scaleStroke;
      ctx.beginPath();
      ctx.moveTo(m.p1.x, m.p1.y);
      ctx.lineTo(m.p2.x, m.p2.y);
      ctx.stroke();
      drawDot(ctx, m.p1, '#38bdf8', 5 * scaleStroke, '', scaleStroke);
      drawDot(ctx, m.p2, '#38bdf8', 5 * scaleStroke, '', scaleStroke);

      const mx = (m.p1.x + m.p2.x) / 2;
      const my = (m.p1.y + m.p2.y) / 2;
      const text = `${m.distMm.toFixed(1)} mm`;
      ctx.font = `700 ${16 * scaleStroke}px system-ui, sans-serif`;
      const tw = ctx.measureText(text).width;
      const pad = 6 * scaleStroke;
      ctx.fillStyle = 'rgba(11, 15, 25, 0.82)';
      ctx.fillRect(mx - tw / 2 - pad, my - 12 * scaleStroke - pad, tw + pad * 2, 22 * scaleStroke);
      ctx.fillStyle = '#e0f2fe';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, mx, my - 4 * scaleStroke);
    }
    if (pendingMeasPt) {
      drawDot(ctx, pendingMeasPt, '#f87171', 6 * scaleStroke, 'P1', scaleStroke);
    }
  }

  function drawDot(
    ctx: CanvasRenderingContext2D,
    pt: Point2D,
    color: string,
    radius: number,
    label: string,
    scaleStroke: number,
  ): void {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5 * scaleStroke;
    ctx.stroke();
    if (label) {
      ctx.font = `700 ${13 * scaleStroke}px system-ui, sans-serif`;
      ctx.fillStyle = color;
      ctx.textAlign = 'center';
      ctx.fillText(label, pt.x, pt.y - 10 * scaleStroke);
    }
  }

  function getImageCoordsFromMouse(ev: MouseEvent): Point2D | null {
    if (!imageCanvasSource) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    return {
      x: ((ev.clientX - rect.left) / rect.width) * canvas.width,
      y: ((ev.clientY - rect.top) / rect.height) * canvas.height,
    };
  }

  function updateLoupe(ev: MouseEvent): void {
    if (!imageCanvasSource || tool === 'idle') {
      loupe.style.display = 'none';
      return;
    }
    const pt = getImageCoordsFromMouse(ev);
    if (!pt) return;

    loupe.style.display = 'block';
    loupe.style.left = `${ev.clientX + 22}px`;
    loupe.style.top = `${Math.max(12, ev.clientY - 165)}px`;

    const lctx = loupe.getContext('2d');
    if (!lctx) return;
    const zoom = 5;
    const srcSize = loupe.width / zoom;
    lctx.fillStyle = '#000';
    lctx.fillRect(0, 0, loupe.width, loupe.height);
    lctx.imageSmoothingEnabled = false;
    lctx.drawImage(
      imageCanvasSource,
      pt.x - srcSize / 2,
      pt.y - srcSize / 2,
      srcSize,
      srcSize,
      0,
      0,
      loupe.width,
      loupe.height,
    );

    // 1-pixel precision crosshair
    const mid = loupe.width / 2;
    lctx.strokeStyle = 'rgba(56, 189, 248, 0.9)';
    lctx.lineWidth = 1;
    lctx.beginPath();
    lctx.moveTo(mid, 0);
    lctx.lineTo(mid, loupe.height);
    lctx.moveTo(0, mid);
    lctx.lineTo(loupe.width, mid);
    lctx.stroke();
  }

  canvas.addEventListener('mousemove', updateLoupe);
  canvas.addEventListener('mouseleave', () => {
    loupe.style.display = 'none';
  });

  canvas.addEventListener('click', (ev) => {
    const pt = getImageCoordsFromMouse(ev);
    if (!pt) return;

    if (tool === 'rect_corners') {
      rectCorners.push(pt);
      if (rectCorners.length < 4) {
        const labels = ['Sup-Izq', 'Sup-Der', 'Inf-Der', 'Inf-Izq'];
        setHint(`Esquina ${rectCorners.length}/4 marcada. Hacé clic en ${labels[rectCorners.length]}.`);
        redraw();
      } else {
        const ordered = orderRectangleCornersCW([
          rectCorners[0]!,
          rectCorners[1]!,
          rectCorners[2]!,
          rectCorners[3]!,
        ]);
        rectCorners = [...ordered];
        const wMm = Number(rectWInput.value);
        const hMm = Number(rectHInput.value);
        activeAnchor = {
          type: 'known_rectangle',
          cornersPx: ordered,
          widthMm: wMm,
          heightMm: hMm,
        };
        tool = 'measure';
        setHint('Plano anclado por rectángulo. Ahora podés medir (2 clics) o sumar medidas láser.');
        recomputePlane();
      }
      return;
    }

    if (tool === 'add_laser') {
      if (!pendingLaserPt) {
        pendingLaserPt = pt;
        setHint('Primer punto del tramo láser marcado. Marcá el segundo punto.');
        redraw();
      } else {
        const lengthMm = Number(laserMmInput.value);
        if (!Number.isFinite(lengthMm) || lengthMm <= 0) {
          setHint('Ingresá una longitud láser válida en mm.');
          pendingLaserPt = null;
          return;
        }
        laserConstraints.push({
          label: `Láser #${laserConstraints.length + 1}`,
          p1Px: pendingLaserPt,
          p2Px: pt,
          lengthMm,
          sigmaMm: 1.5,
        });
        pendingLaserPt = null;
        tool = 'measure';
        setHint('Medida láser aplicada y plano re-optimizado. Podés medir o sumar otro tramo.');
        recomputePlane();
      }
      return;
    }

    if (tool === 'measure' && solution && adaptedCamera) {
      if (!pendingMeasPt) {
        pendingMeasPt = pt;
        setHint('Punto 1 marcado. Marcá el punto 2 para obtener la distancia en mm.');
        redraw();
      } else {
        const res = measureDistanceOnPlane(adaptedCamera, solution.plane, pendingMeasPt, pt);
        if (res) {
          measurements.push({
            id: nextMeasId++,
            p1: pendingMeasPt,
            p2: pt,
            distMm: res.distMm,
          });
          renderMeasurementsList();
          setHint(`Medición #${nextMeasId - 1}: ${res.distMm.toFixed(1)} mm. Marcá otros dos puntos para seguir midiendo.`);
        } else {
          setHint('Alguno de los puntos quedó fuera del horizonte del plano.');
        }
        pendingMeasPt = null;
        redraw();
      }
    }
  });

  btnPhoto.addEventListener('click', () => photoInput.click());
  photoInput.addEventListener('change', async () => {
    const file = photoInput.files?.[0];
    photoInput.value = '';
    if (!file) return;

    const decoded = await decodeImageFile(file);
    imageData = decoded.imageData;
    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = decoded.width;
    srcCanvas.height = decoded.height;
    srcCanvas.getContext('2d')!.drawImage(decoded.bitmap, 0, 0);
    decoded.bitmap.close();
    imageCanvasSource = srcCanvas;

    activeAnchor = null;
    detectedSheets = [];
    selectedSheetIndices = new Set();
    sheetsSelectorEl.innerHTML = '';
    rectCorners = [];
    laserConstraints = [];
    pendingLaserPt = null;
    solution = null;
    measurements = [];
    pendingMeasPt = null;
    tool = 'idle';

    btnRect.disabled = false;
    btnAruco.disabled = false;
    btnLaser.disabled = true;
    btnMeasure.disabled = true;

    updateAdaptedCamera();
    renderDiagnostics();
    renderLaserList();
    renderMeasurementsList();
    redraw();
    setHint('Foto cargada. Elegí "Rectángulo W×H (4 clics)" o "Detectar ArUco".');
  });

  profileSelect.addEventListener('change', updateAdaptedCamera);

  function renderSheetsSelector(): void {
    if (detectedSheets.length === 0) {
      sheetsSelectorEl.innerHTML = '';
      return;
    }
    sheetsSelectorEl.innerHTML = `
      <div class="muted" style="font-size: 12px; margin-bottom: 6px;">
        Hojas/placas detectadas (tildá solo las que estén en el <strong>mismo plano</strong>):
      </div>
      ${detectedSheets
        .map((s, idx) => {
          const checked = selectedSheetIndices.has(idx) ? 'checked' : '';
          return `
            <label style="display: flex; align-items: center; gap: 6px; font-size: 12px; margin-bottom: 4px; cursor: pointer;">
              <input type="checkbox" data-sheet-idx="${idx}" ${checked} />
              <span><strong>${escapeHtml(s.template.name)}</strong> (${s.detections.length} marcadores · ${s.detections.length * 4} esquinas)</span>
            </label>
          `;
        })
        .join('')}
    `;
    sheetsSelectorEl.querySelectorAll<HTMLInputElement>('[data-sheet-idx]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const idx = Number(cb.dataset.sheetIdx);
        if (cb.checked) selectedSheetIndices.add(idx);
        else selectedSheetIndices.delete(idx);

        const chosen = detectedSheets.filter((_, i) => selectedSheetIndices.has(i));
        if (chosen.length === 0) {
          activeAnchor = null;
        } else {
          activeAnchor = { type: 'aruco_sheets', sheets: chosen };
        }
        recomputePlane();
      });
    });
  }

  btnRect.addEventListener('click', () => {
    if (!adaptedCamera) {
      setHint('Primero seleccioná un perfil de cámara calibrado.');
      return;
    }
    rectCorners = [];
    detectedSheets = [];
    selectedSheetIndices = new Set();
    sheetsSelectorEl.innerHTML = '';
    tool = 'rect_corners';
    setHint('Marcá las 4 esquinas del rectángulo (se ordenan automáticamente en sentido horario).');
    redraw();
  });

  btnAruco.addEventListener('click', async () => {
    if (!imageData || !adaptedCamera) {
      setHint('Primero cargá una foto y seleccioná un perfil calibrado.');
      return;
    }
    btnAruco.disabled = true;
    setHint('Detectando marcadores ArUco (sub-píxel) en Web Worker…');
    try {
      await visionReady;
      const markers = await vision.detectAruco(imageData);
      const mode = patternModeSelect.value as DetectionPatternMode;
      const sheets = groupMarkersByMode(markers, mode);
      if (sheets.length === 0) {
        const idsFound = markers.map((m) => m.id).sort((a, b) => a - b).join(', ');
        setHint(
          `Se detectaron ${markers.length} marcadores (IDs: ${idsFound || 'ninguno'}) pero no formaron un patrón "${patternModeSelect.selectedOptions[0]?.text ?? mode}". Probá cambiar "Patrón ArUco impreso".`,
        );
        return;
      }
      detectedSheets = sheets;
      // Select ONLY the first detected sheet by default so sheets on different planes (e.g. floor + wall)
      // are never blindly merged into a single plane. User can check additional coplanar sheets.
      selectedSheetIndices = new Set([0]);
      rectCorners = [];
      activeAnchor = { type: 'aruco_sheets', sheets: [sheets[0]!] };
      renderSheetsSelector();
      tool = 'measure';
      setHint(
        `${sheets.length} placa(s) detectada(s) (${sheets[0]!.template.name}: ${sheets[0]!.detections.length * 4} esquinas sub-píxel). Ya podés medir o reforzar con láser.`,
      );
      recomputePlane();
    } catch (err) {
      setHint(`Error detectando ArUco: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      btnAruco.disabled = false;
    }
  });

  btnLaser.addEventListener('click', () => {
    pendingLaserPt = null;
    tool = 'add_laser';
    setHint(`Marcá los 2 extremos del tramo medido con láser (${laserMmInput.value} mm).`);
  });

  btnMeasure.addEventListener('click', () => {
    pendingMeasPt = null;
    tool = 'measure';
    setHint('Modo medición activo: hacé clic en 2 puntos sobre el plano.');
  });

  btnClearMeas.addEventListener('click', () => {
    measurements = [];
    pendingMeasPt = null;
    renderMeasurementsList();
    redraw();
  });

  async function refreshProfiles(): Promise<void> {
    profiles = await listCameraProfiles();
    profileSelect.innerHTML = '';
    if (profiles.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'Sin perfiles — calibrá tu cámara primero';
      profileSelect.appendChild(opt);
    } else {
      for (const p of profiles) {
        const opt = document.createElement('option');
        opt.value = p.id;
        opt.textContent = `${p.name} (${p.width}×${p.height} · ${p.reprojectionErrorPx.toFixed(2)}px)`;
        profileSelect.appendChild(opt);
      }
    }
    updateAdaptedCamera();
  }

  void refreshProfiles();

  return { refreshProfiles };
}
