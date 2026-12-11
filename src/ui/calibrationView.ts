import { adaptCameraToImage } from '../core/camera/model.ts';
import type { CameraModel, CameraProfile } from '../core/types.ts';
import { CHARUCO_SPECS } from '../pdf/generator.ts';
import {
  deleteCameraProfile,
  listCameraProfiles,
  parseCameraProfileJson,
  saveCameraProfile,
  serializeCameraProfile,
} from '../storage/db.ts';
import type { VisionClient } from '../vision/client.ts';
import type { CharucoCornerDetection } from '../vision/protocol.ts';
import { decodeImageFile, downloadBytes, escapeHtml } from './imageUtils.ts';

interface CapturedCalibrationPhoto {
  readonly id: number;
  readonly filename: string;
  readonly width: number;
  readonly height: number;
  readonly corners: readonly CharucoCornerDetection[];
  readonly markerCount: number;
  readonly errorPx?: number;
}

export interface CalibrationViewHandle {
  refreshProfiles(): Promise<void>;
}

export function mountCalibrationView(
  container: HTMLElement,
  vision: VisionClient,
  visionReady: Promise<void>,
  onProfilesChanged: () => void,
): CalibrationViewHandle {
  let photos: CapturedCalibrationPhoto[] = [];
  let nextPhotoId = 1;
  let lastResult: {
    camera: CameraModel;
    reprojectionErrorPx: number;
    perViewErrorsPx: readonly number[];
    validCount: number;
  } | null = null;
  let previewShowingUndistorted = true;
  let previewOriginal: ImageData | null = null;
  let previewOriginalPhotoId: number | null = null;
  let previewUndistorted: ImageData | null = null;
  let isAnalyzingPhotos = false;

  container.innerHTML = `
    <div class="card">
      <div class="row" style="justify-content: space-between;">
        <div>
          <h2>Perfiles de Cámara Calibrados</h2>
          <p class="muted" style="margin: 0;">Guardados localmente en IndexedDB. Podés exportar/importar JSON para compartir perfiles entre compu y celular.</p>
        </div>
        <div class="row">
          <button class="btn btn-sm" id="cal-btn-import" type="button">Importar JSON</button>
          <input type="file" id="cal-import-input" accept=".json" style="display: none;" />
        </div>
      </div>
      <div id="cal-profiles-list" style="margin-top: 12px;"></div>
    </div>

    <div class="card">
      <h2>Nueva Calibración con Tablero ChArUco</h2>
      <div class="row" style="margin-top: 10px;">
        <label class="muted">
          Tablero impreso:
          <select id="cal-board-format">
            <option value="A4">ChArUco A4 (5×7, celda 34 mm)</option>
            <option value="A3">ChArUco A3 (5×7, celda 50 mm)</option>
          </select>
        </label>
        <button class="btn btn-primary" id="cal-btn-add-photos" type="button">Seleccionar fotos (12–18)</button>
        <button class="btn" id="cal-btn-clear" type="button">Limpiar lista</button>
        <input type="file" id="cal-photos-input" accept="image/*" multiple style="display: none;" />
      </div>

      <div id="cal-status" class="alert" style="display: none;"></div>
      <div id="cal-photos-table"></div>

      <div class="row" style="margin-top: 14px;">
        <button class="btn btn-primary" id="cal-btn-run" type="button" disabled>Calcular Calibración</button>
      </div>
    </div>

    <div class="card" id="cal-result-card" style="display: none;">
      <h2>Resultado de Calibración</h2>
      <div id="cal-metrics"></div>

      <div class="row" style="margin: 14px 0 10px;">
        <input type="text" id="cal-profile-name" placeholder="Ej: Pixel 8 — Gran Angular 0.5x" style="min-width: 260px;" />
        <button class="btn btn-primary" id="cal-btn-save" type="button">Guardar Perfil</button>
      </div>

      <div style="margin-top: 16px;">
        <div class="row" style="justify-content: space-between; margin-bottom: 8px;">
          <h3 style="margin: 0;">Verificación visual de desdistorsión</h3>
          <button class="btn btn-sm" id="cal-btn-toggle-preview" type="button">Mostrando: Desdistorsionada (clic para comparar)</button>
        </div>
        <div class="preview-box">
          <canvas id="cal-preview-canvas"></canvas>
        </div>
      </div>
    </div>
  `;

  const profilesListEl = container.querySelector<HTMLDivElement>('#cal-profiles-list')!;
  const boardSelect = container.querySelector<HTMLSelectElement>('#cal-board-format')!;
  const addPhotosBtn = container.querySelector<HTMLButtonElement>('#cal-btn-add-photos')!;
  const clearBtn = container.querySelector<HTMLButtonElement>('#cal-btn-clear')!;
  const photosInput = container.querySelector<HTMLInputElement>('#cal-photos-input')!;
  const statusEl = container.querySelector<HTMLDivElement>('#cal-status')!;
  const photosTableEl = container.querySelector<HTMLDivElement>('#cal-photos-table')!;
  const runBtn = container.querySelector<HTMLButtonElement>('#cal-btn-run')!;
  const resultCard = container.querySelector<HTMLDivElement>('#cal-result-card')!;
  const metricsEl = container.querySelector<HTMLDivElement>('#cal-metrics')!;
  const profileNameInput = container.querySelector<HTMLInputElement>('#cal-profile-name')!;
  const saveBtn = container.querySelector<HTMLButtonElement>('#cal-btn-save')!;
  const togglePreviewBtn = container.querySelector<HTMLButtonElement>('#cal-btn-toggle-preview')!;
  const previewCanvas = container.querySelector<HTMLCanvasElement>('#cal-preview-canvas')!;
  const importBtn = container.querySelector<HTMLButtonElement>('#cal-btn-import')!;
  const importInput = container.querySelector<HTMLInputElement>('#cal-import-input')!;

  function showStatus(msg: string, kind: 'info' | 'ok' | 'warn' | 'error' = 'info'): void {
    statusEl.style.display = 'block';
    statusEl.className = `alert ${kind === 'info' ? '' : kind}`;
    statusEl.textContent = msg;
  }

  function getReferenceDimensions(): { width: number; height: number } | null {
    const valid = photos.filter((p) => p.corners.length >= 6);
    if (valid.length === 0) return null;
    // Normalize orientation key (W >= H) so portrait + landscape shots from the same sensor group together,
    // preferring landscape (W >= H) as the canonical sensor frame.
    const counts = new Map<string, { w: number; h: number; n: number }>();
    for (const p of valid) {
      const w = Math.max(p.width, p.height);
      const h = Math.min(p.width, p.height);
      const k = `${w}x${h}`;
      const prev = counts.get(k);
      if (prev) prev.n++;
      else counts.set(k, { w, h, n: 1 });
    }
    let best = { w: Math.max(valid[0]!.width, valid[0]!.height), h: Math.min(valid[0]!.width, valid[0]!.height), n: 0 };
    for (const entry of counts.values()) {
      if (entry.n > best.n) best = entry;
    }
    return { width: best.w, height: best.h };
  }

  function isSameSensor(p: CapturedCalibrationPhoto, refDim: { width: number; height: number }): 'exact' | 'rotated' | 'mismatch' {
    if (p.width === refDim.width && p.height === refDim.height) return 'exact';
    if (p.width === refDim.height && p.height === refDim.width) return 'rotated';
    return 'mismatch';
  }

  function getAlignedCorners(
    p: CapturedCalibrationPhoto,
    refDim: { width: number; height: number },
  ): readonly CharucoCornerDetection[] {
    if (isSameSensor(p, refDim) !== 'rotated') return p.corners;
    // Rotate 90 deg CW: (x, y) in (p.width, p.height) -> (p.height - 1 - y, x) in (refDim.width, refDim.height)
    return p.corners.map((c) => ({
      id: c.id,
      x: p.height - 1 - c.y,
      y: c.x,
    }));
  }

  function renderPhotosTable(): void {
    if (photos.length === 0) {
      photosTableEl.innerHTML = '';
      runBtn.disabled = true;
      return;
    }

    const refDim = getReferenceDimensions();
    const usable = photos.filter(
      (p) =>
        p.corners.length >= 6 &&
        (!refDim || isSameSensor(p, refDim) !== 'mismatch'),
    );
    runBtn.disabled = isAnalyzingPhotos || usable.length < 4;

    photosTableEl.innerHTML = `
      <p class="muted" style="margin-top: 12px;">
        Fotos válidas para calibrar: <strong>${usable.length}</strong> de ${photos.length}
        ${refDim ? ` · Sensor base: <span class="mono">${refDim.width}×${refDim.height}</span>` : ''}
        ${usable.length < 10 ? ' (recomendado: al menos 10–15 fotos variadas)' : ''}
      </p>
      <table class="data-table">
        <thead>
          <tr>
            <th>Archivo</th>
            <th>Resolución</th>
            <th>Esquinas ChArUco</th>
            <th>Estado</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          ${photos
            .map((p) => {
              const orient = refDim ? isSameSensor(p, refDim) : 'exact';
              const tooFew = p.corners.length < 6;
              let badge = `<span class="badge badge-high">OK</span>`;
              if (orient === 'mismatch') {
                badge = `<span class="badge badge-low">Otra resolución</span>`;
              } else if (tooFew) {
                badge = `<span class="badge badge-low">Pocas esquinas</span>`;
              } else if (orient === 'rotated') {
                badge = `<span class="badge badge-high">OK (rotada 90°)</span>`;
              } else if (p.corners.length < 12) {
                badge = `<span class="badge badge-medium">Parcial</span>`;
              }
              const errTxt =
                p.errorPx !== undefined ? ` · err ${p.errorPx.toFixed(2)} px` : '';
              return `
                <tr>
                  <td>${escapeHtml(p.filename)}</td>
                  <td class="mono">${p.width}×${p.height}</td>
                  <td class="mono">${p.corners.length}/24 (${p.markerCount} ArUco)${errTxt}</td>
                  <td>${badge}</td>
                  <td><button class="btn btn-sm btn-danger" data-remove-photo="${p.id}" type="button">Quitar</button></td>
                </tr>
              `;
            })
            .join('')}
        </tbody>
      </table>
    `;

    photosTableEl.querySelectorAll<HTMLButtonElement>('[data-remove-photo]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = Number(btn.dataset.removePhoto);
        photos = photos.filter((p) => p.id !== id);
        renderPhotosTable();
      });
    });
  }

  function renderPreviewCanvas(): void {
    const data = previewShowingUndistorted ? previewUndistorted : previewOriginal;
    if (!data) return;
    previewCanvas.width = data.width;
    previewCanvas.height = data.height;
    const ctx = previewCanvas.getContext('2d');
    if (ctx) ctx.putImageData(data, 0, 0);
    togglePreviewBtn.textContent = previewShowingUndistorted
      ? 'Mostrando: Desdistorsionada (clic para ver Original)'
      : 'Mostrando: Original (clic para ver Desdistorsionada)';
  }

  async function refreshProfiles(): Promise<void> {
    const profiles = await listCameraProfiles();
    if (profiles.length === 0) {
      profilesListEl.innerHTML =
        '<p class="muted">Todavía no hay perfiles calibrados. Imprimí el ChArUco y calibrá tu cámara abajo.</p>';
      return;
    }

    profilesListEl.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Nombre</th>
            <th>Resolución</th>
            <th>Focal (fx, fy)</th>
            <th>Distorsión (k1, k2)</th>
            <th>RMSE</th>
            <th>Acciones</th>
          </tr>
        </thead>
        <tbody>
          ${profiles
            .map((p) => {
              const cls =
                p.reprojectionErrorPx <= 0.6
                  ? 'badge-high'
                  : p.reprojectionErrorPx <= 1.2
                    ? 'badge-medium'
                    : 'badge-low';
              return `
                <tr>
                  <td><strong>${escapeHtml(p.name)}</strong></td>
                  <td class="mono">${p.width}×${p.height}</td>
                  <td class="mono">${p.intrinsics.fx.toFixed(1)}, ${p.intrinsics.fy.toFixed(1)}</td>
                  <td class="mono">${p.distortion.k1.toFixed(3)}, ${p.distortion.k2.toFixed(3)}</td>
                  <td><span class="badge ${cls}">${p.reprojectionErrorPx.toFixed(2)} px</span></td>
                  <td class="row">
                    <button class="btn btn-sm" data-export-prof="${escapeHtml(p.id)}" type="button">Exportar</button>
                    <button class="btn btn-sm btn-danger" data-del-prof="${escapeHtml(p.id)}" type="button">Borrar</button>
                  </td>
                </tr>
              `;
            })
            .join('')}
        </tbody>
      </table>
    `;

    profilesListEl.querySelectorAll<HTMLButtonElement>('[data-export-prof]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const prof = profiles.find((p) => p.id === btn.dataset.exportProf);
        if (!prof) return;
        const safeName = prof.name.toLowerCase().replace(/[^a-z0-9]+/g, '_');
        downloadBytes(
          serializeCameraProfile(prof),
          `perfil_camara_${safeName}.json`,
          'application/json',
        );
      });
    });

    profilesListEl.querySelectorAll<HTMLButtonElement>('[data-del-prof]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.dataset.delProf!;
        await deleteCameraProfile(id);
        await refreshProfiles();
        onProfilesChanged();
      });
    });
  }

  addPhotosBtn.addEventListener('click', () => photosInput.click());

  clearBtn.addEventListener('click', () => {
    photos = [];
    lastResult = null;
    previewOriginal = null;
    previewOriginalPhotoId = null;
    previewUndistorted = null;
    resultCard.style.display = 'none';
    statusEl.style.display = 'none';
    renderPhotosTable();
  });

  photosInput.addEventListener('change', async () => {
    const files = Array.from(photosInput.files ?? []);
    photosInput.value = '';
    if (files.length === 0) return;

    const spec = CHARUCO_SPECS[boardSelect.value as 'A4' | 'A3'];
    isAnalyzingPhotos = true;
    addPhotosBtn.disabled = true;
    runBtn.disabled = true;

    try {
      showStatus('Esperando inicialización de OpenCV Worker…');
      await visionReady;

      for (let i = 0; i < files.length; i++) {
        const file = files[i]!;
        showStatus(`Analizando foto ${i + 1} de ${files.length}: ${file.name}…`);
        const decoded = await decodeImageFile(file);
        decoded.bitmap.close();
        const det = await vision.detectCharuco(decoded.imageData, {
          squaresX: spec.squaresX,
          squaresY: spec.squaresY,
          squareLengthMm: spec.squareLengthMm,
          markerLengthMm: spec.markerLengthMm,
        });
        const photoId = nextPhotoId++;
        photos.push({
          id: photoId,
          filename: file.name,
          width: decoded.width,
          height: decoded.height,
          corners: det.corners,
          markerCount: det.markerCount,
        });
        // Keep only ONE ImageData in RAM (preferring landscape sensor orientation) for undistortion preview,
        // avoiding ~50 MB × 15 photos = 750 MB RAM pressure on phones.
        if (det.corners.length >= 6 && (!previewOriginal || (decoded.width >= decoded.height && previewOriginal.width < previewOriginal.height))) {
          previewOriginal = decoded.imageData;
          previewOriginalPhotoId = photoId;
        }
        renderPhotosTable();
      }
      showStatus(`Se procesaron ${files.length} foto(s). Revisá la tabla y presioná "Calcular Calibración".`, 'ok');
    } catch (err) {
      showStatus(
        `Error analizando fotos: ${err instanceof Error ? err.message : String(err)}`,
        'error',
      );
    } finally {
      isAnalyzingPhotos = false;
      addPhotosBtn.disabled = false;
      renderPhotosTable();
    }
  });

  runBtn.addEventListener('click', async () => {
    const refDim = getReferenceDimensions();
    if (!refDim) return;
    const usable = photos.filter(
      (p) => p.corners.length >= 6 && isSameSensor(p, refDim) !== 'mismatch',
    );
    if (usable.length < 4) {
      showStatus('Necesitás al menos 4 fotos válidas del mismo sensor.', 'warn');
      return;
    }

    const spec = CHARUCO_SPECS[boardSelect.value as 'A4' | 'A3'];
    runBtn.disabled = true;
    showStatus(`Calibrando cámara con ${usable.length} fotos en Web Worker…`);

    try {
      const res = await vision.calibrateCamera(
        usable.map((u) => ({ corners: getAlignedCorners(u, refDim) })),
        refDim.width,
        refDim.height,
        {
          squaresX: spec.squaresX,
          squaresY: spec.squaresY,
          squareLengthMm: spec.squareLengthMm,
          markerLengthMm: spec.markerLengthMm,
        },
      );

      // Annotate per-view errors in table
      usable.forEach((u, idx) => {
        const target = photos.find((p) => p.id === u.id);
        if (target) {
          photos = photos.map((p) =>
            p.id === u.id ? { ...p, errorPx: res.perViewErrorsPx[idx] } : p,
          );
        }
      });
      renderPhotosTable();

      lastResult = {
        camera: res.camera,
        reprojectionErrorPx: res.reprojectionErrorPx,
        perViewErrorsPx: res.perViewErrorsPx,
        validCount: usable.length,
      };

      const qualityBadge =
        res.reprojectionErrorPx <= 0.6
          ? '<span class="badge badge-high">Excelente (&le; 0.6 px)</span>'
          : res.reprojectionErrorPx <= 1.2
            ? '<span class="badge badge-medium">Buena (&le; 1.2 px)</span>'
            : '<span class="badge badge-low">Error alto — revisá fotos movidas o quitá outliers</span>';

      const { fx, fy, cx, cy } = res.camera.intrinsics;
      const { k1, k2, p1, p2, k3 } = res.camera.distortion;
      metricsEl.innerHTML = `
        <div class="row" style="margin-bottom: 10px;">
          <strong>RMSE de reproyección:</strong>
          <span class="mono">${res.reprojectionErrorPx.toFixed(3)} px</span>
          ${qualityBadge}
        </div>
        <div class="muted mono">
          Resolución: ${res.camera.width}×${res.camera.height} |
          fx=${fx.toFixed(2)}, fy=${fy.toFixed(2)}, cx=${cx.toFixed(1)}, cy=${cy.toFixed(1)}<br/>
          k1=${k1.toFixed(5)}, k2=${k2.toFixed(5)}, p1=${p1.toFixed(5)}, p2=${p2.toFixed(5)}, k3=${k3.toFixed(5)}
        </div>
      `;

      // Generate undistorted preview if we have a sample photo in memory (adapting 90° rotation if needed)
      if (previewOriginal && photos.some((p) => p.id === previewOriginalPhotoId)) {
        showStatus('Generando vista previa desdistorsionada…');
        const previewCam = adaptCameraToImage(
          res.camera,
          previewOriginal.width,
          previewOriginal.height,
        ).camera;
        previewUndistorted = await vision.undistortImage(previewOriginal, previewCam);
        previewShowingUndistorted = true;
        renderPreviewCanvas();
      }

      resultCard.style.display = 'block';
      showStatus('Calibración completada. Verificá que las líneas del tablero se vean rectas y guardá tu perfil.', 'ok');
    } catch (err) {
      showStatus(
        `Error calibrando: ${err instanceof Error ? err.message : String(err)}`,
        'error',
      );
    } finally {
      runBtn.disabled = false;
    }
  });

  togglePreviewBtn.addEventListener('click', () => {
    previewShowingUndistorted = !previewShowingUndistorted;
    renderPreviewCanvas();
  });

  saveBtn.addEventListener('click', async () => {
    if (!lastResult) return;
    const name = profileNameInput.value.trim();
    if (!name) {
      showStatus('Ingresá un nombre para el perfil (ej. "Celular 1x" o "Celular 0.5x").', 'warn');
      profileNameInput.focus();
      return;
    }
    const profile: CameraProfile = {
      id: `cam_${Date.now()}`,
      name,
      ...lastResult.camera,
      reprojectionErrorPx: lastResult.reprojectionErrorPx,
      calibrationImagesCount: lastResult.validCount,
      createdAt: new Date().toISOString(),
    };
    await saveCameraProfile(profile);
    profileNameInput.value = '';
    showStatus(`Perfil "${name}" guardado en IndexedDB.`, 'ok');
    await refreshProfiles();
    onProfilesChanged();
  });

  importBtn.addEventListener('click', () => importInput.click());
  importInput.addEventListener('change', async () => {
    const file = importInput.files?.[0];
    importInput.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      const prof = parseCameraProfileJson(text);
      await saveCameraProfile(prof);
      await refreshProfiles();
      onProfilesChanged();
      showStatus(`Perfil "${prof.name}" importado correctamente.`, 'ok');
    } catch (err) {
      showStatus(
        `Error importando perfil: ${err instanceof Error ? err.message : String(err)}`,
        'error',
      );
    }
  });

  void refreshProfiles();

  return { refreshProfiles };
}
