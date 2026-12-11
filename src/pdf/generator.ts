import { PDFDocument, rgb, StandardFonts, type PDFPage } from 'pdf-lib';
import { getMarkerCornersMm, SHEET_TEMPLATES } from '../core/geometry/templates.ts';
import type { ArucoSheetTemplate } from '../core/types.ts';
import { getAruco6x6BlackGrid } from './arucoBits.ts';

export const MM_TO_PT = 72 / 25.4;

export interface CharucoSpec {
  readonly format: 'A4' | 'A3';
  readonly pageWidthMm: number;
  readonly pageHeightMm: number;
  readonly squaresX: number;
  readonly squaresY: number;
  readonly squareLengthMm: number;
  readonly markerLengthMm: number;
}

export const CHARUCO_SPECS: Record<'A4' | 'A3', CharucoSpec> = {
  A4: {
    format: 'A4',
    pageWidthMm: 210,
    pageHeightMm: 297,
    squaresX: 5,
    squaresY: 7,
    squareLengthMm: 34,
    markerLengthMm: 26,
  },
  A3: {
    format: 'A3',
    pageWidthMm: 297,
    pageHeightMm: 420,
    squaresX: 5,
    squaresY: 7,
    squareLengthMm: 50,
    markerLengthMm: 38,
  },
};

function mm(val: number): number {
  return val * MM_TO_PT;
}

/**
 * Draws a crisp vector ArUco marker (DICT_4X4_50) on a pdf-lib page.
 * (xTopLeftMm, yTopLeftMm) are measured from the TOP-LEFT corner of the page in mm.
 */
function drawVectorArucoMarker(
  page: PDFPage,
  pageHeightMm: number,
  id: number,
  xTopLeftMm: number,
  yTopLeftMm: number,
  sizeMm: number,
): void {
  const grid = getAruco6x6BlackGrid(id);
  const cellMm = sizeMm / 6;

  // Draw solid white background first (ensures quiet zone inside marker cells)
  page.drawRectangle({
    x: mm(xTopLeftMm),
    y: mm(pageHeightMm - (yTopLeftMm + sizeMm)),
    width: mm(sizeMm),
    height: mm(sizeMm),
    color: rgb(1, 1, 1),
  });

  // Draw black cells slightly overlapped (0.04 mm) to prevent hairline PDF anti-aliasing seams
  const eps = 0.04;
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      if (!grid[r]![c]) continue;
      const cx = xTopLeftMm + c * cellMm;
      const cyTop = yTopLeftMm + r * cellMm;
      const pdfY = pageHeightMm - (cyTop + cellMm);
      page.drawRectangle({
        x: mm(cx - eps / 2),
        y: mm(pdfY - eps / 2),
        width: mm(cellMm + eps),
        height: mm(cellMm + eps),
        color: rgb(0, 0, 0),
      });
    }
  }
}

/**
 * Draws a 100 mm physical verification scale bar with end ticks so the user can check printer scaling.
 */
function drawScaleVerificationBar(
  page: PDFPage,
  font: Awaited<ReturnType<PDFDocument['embedFont']>>,
  xStartMm: number,
  yFromBottomMm: number,
  lengthMm = 100,
): void {
  const y = mm(yFromBottomMm);
  const x0 = mm(xStartMm);
  const x1 = mm(xStartMm + lengthMm);
  const tick = mm(2.5);
  const gray = rgb(0.25, 0.25, 0.25);

  page.drawLine({ start: { x: x0, y }, end: { x: x1, y }, thickness: 0.9, color: gray });
  page.drawLine({ start: { x: x0, y: y - tick }, end: { x: x0, y: y + tick }, thickness: 0.9, color: gray });
  page.drawLine({ start: { x: x1, y: y - tick }, end: { x: x1, y: y + tick }, thickness: 0.9, color: gray });

  // Midpoint 50 mm tick
  const xm = mm(xStartMm + lengthMm / 2);
  page.drawLine({
    start: { x: xm, y: y - tick * 0.6 },
    end: { x: xm, y: y + tick * 0.6 },
    thickness: 0.6,
    color: gray,
  });

  const label = `VERIFICACION DE IMPRESORA: ${lengthMm} mm EXACTOS (imprimir al 100% sin escalar)`;
  page.drawText(label, {
    x: x0,
    y: y + mm(3.2),
    size: 7.5,
    font,
    color: gray,
  });
}

/**
 * Generates an exact vector PDF of a ChArUco camera calibration board matching
 * OpenCV 4.8 `cv.aruco_CharucoBoard(Size(squaresX, squaresY), squareLength, markerLength, DICT_4X4_50)`.
 *
 * Verified convention against OpenCV 4.8:
 * - (col + row) % 2 === 0 -> BLACK chessboard square
 * - (col + row) % 2 === 1 -> WHITE square containing ArUco marker (IDs 0..16, row-major top-to-bottom)
 */
export async function generateCharucoCalibrationPdf(
  format: 'A4' | 'A3' = 'A4',
): Promise<Uint8Array> {
  const spec = CHARUCO_SPECS[format];
  const pdfDoc = await PDFDocument.create();
  const font = await pdfDoc.embedFont(StandardFonts.Helvetica);
  const fontBold = await pdfDoc.embedFont(StandardFonts.HelveticaBold);

  const page = pdfDoc.addPage([mm(spec.pageWidthMm), mm(spec.pageHeightMm)]);

  const boardW = spec.squaresX * spec.squareLengthMm;
  const boardH = spec.squaresY * spec.squareLengthMm;
  const offsetX = (spec.pageWidthMm - boardW) / 2;
  const offsetY = (spec.pageHeightMm - boardH) / 2 - 4; // slight upward shift to give footer room

  // Header
  page.drawText(
    `MOBIUS v2 — TABLERO DE CALIBRACION CHARUCO (${spec.format}: ${spec.squaresX}x${spec.squaresY}, celda ${spec.squareLengthMm} mm, marcador ${spec.markerLengthMm} mm)`,
    {
      x: mm(offsetX),
      y: mm(spec.pageHeightMm - offsetY + 6),
      size: 8.5,
      font: fontBold,
      color: rgb(0.15, 0.15, 0.15),
    },
  );

  // Draw board cells
  let nextMarkerId = 0;
  const markerPad = (spec.squareLengthMm - spec.markerLengthMm) / 2;

  for (let row = 0; row < spec.squaresY; row++) {
    for (let col = 0; col < spec.squaresX; col++) {
      const cellX = offsetX + col * spec.squareLengthMm;
      const cellYTop = offsetY + row * spec.squareLengthMm;

      if ((col + row) % 2 === 0) {
        page.drawRectangle({
          x: mm(cellX),
          y: mm(spec.pageHeightMm - (cellYTop + spec.squareLengthMm)),
          width: mm(spec.squareLengthMm),
          height: mm(spec.squareLengthMm),
          color: rgb(0, 0, 0),
        });
      } else {
        drawVectorArucoMarker(
          page,
          spec.pageHeightMm,
          nextMarkerId++,
          cellX + markerPad,
          cellYTop + markerPad,
          spec.markerLengthMm,
        );
      }
    }
  }

  // Thin outer border around board
  page.drawRectangle({
    x: mm(offsetX),
    y: mm(spec.pageHeightMm - (offsetY + boardH)),
    width: mm(boardW),
    height: mm(boardH),
    borderColor: rgb(0.75, 0.75, 0.75),
    borderWidth: 0.4,
  });

  // 100 mm verification bar in bottom margin
  drawScaleVerificationBar(page, font, offsetX, 11, 100);

  page.drawText(
    'Pegar sobre superficie rigida y plana (vidrio/carton pluma). Sacar 12-18 fotos cubriendo esquinas y angulos.',
    {
      x: mm(offsetX),
      y: mm(5.5),
      size: 7.5,
      font,
      color: rgb(0.35, 0.35, 0.35),
    },
  );

  return pdfDoc.save();
}

/**
 * Generates an exact vector PDF of a printable ArUco reference sheet (A5, A4, or A3)
 * with guaranteed safe printer margins (>= 14 mm) and a 100 mm verification ruler.
 */
export async function generateReferenceSheetPdf(
  templateOrName: 'A5' | 'A4' | 'A3' | ArucoSheetTemplate,
): Promise<Uint8Array> {
  const tpl =
    typeof templateOrName === 'string'
      ? SHEET_TEMPLATES.find((t) => t.name === templateOrName)
      : templateOrName;

  if (!tpl) {
    throw new Error(`Plantilla desconocida: ${String(templateOrName)}`);
  }

  const pdfDoc = await PDFDocument.create();
  const font = await pdfDoc.embedFont(StandardFonts.Helvetica);
  const fontBold = await pdfDoc.embedFont(StandardFonts.HelveticaBold);

  const page = pdfDoc.addPage([mm(tpl.pageWidthMm), mm(tpl.pageHeightMm)]);

  // Header info inside safe area
  const m0 = tpl.markers[0]!;
  const m1 = tpl.markers[1]!;
  const m2 = tpl.markers[2]!;
  const spanX = Math.abs(m1.centerMm.x - m0.centerMm.x);
  const spanY = Math.abs(m2.centerMm.y - m0.centerMm.y);

  const centerX = tpl.pageWidthMm / 2;
  const centerY = tpl.pageHeightMm / 2;

  // Draw the 4 vector ArUco markers at exact physical coordinates
  for (const marker of tpl.markers) {
    const corners = getMarkerCornersMm(marker.centerMm, marker.markerSizeMm);
    const tl = corners[0];
    drawVectorArucoMarker(
      page,
      tpl.pageHeightMm,
      marker.id,
      tl.x,
      tl.y,
      marker.markerSizeMm,
    );

    // Subtle ID label below marker
    const labelYBottom = tpl.pageHeightMm - (tl.y + marker.markerSizeMm + 3.8);
    page.drawText(`ID ${marker.id}`, {
      x: mm(marker.centerMm.x - 4.5),
      y: mm(labelYBottom),
      size: 7.5,
      font,
      color: rgb(0.4, 0.4, 0.4),
    });
  }

  // Subtle center crosshair + instructions (away from marker quiet zones!)
  const crossHalf = 6;
  page.drawLine({
    start: { x: mm(centerX - crossHalf), y: mm(tpl.pageHeightMm - centerY) },
    end: { x: mm(centerX + crossHalf), y: mm(tpl.pageHeightMm - centerY) },
    thickness: 0.4,
    color: rgb(0.7, 0.7, 0.7),
  });
  page.drawLine({
    start: { x: mm(centerX), y: mm(tpl.pageHeightMm - (centerY - crossHalf)) },
    end: { x: mm(centerX), y: mm(tpl.pageHeightMm - (centerY + crossHalf)) },
    thickness: 0.4,
    color: rgb(0.7, 0.7, 0.7),
  });

  page.drawText(`MOBIUS v2 — HOJA ${tpl.name}`, {
    x: mm(centerX - 24),
    y: mm(tpl.pageHeightMm - centerY + 14),
    size: 10,
    font: fontBold,
    color: rgb(0.25, 0.25, 0.25),
  });

  page.drawText(
    `Centros: ${spanX} x ${spanY} mm | Marcadores: ${m0.markerSizeMm} mm (DICT_4X4_50)`,
    {
      x: mm(centerX - 44),
      y: mm(tpl.pageHeightMm - centerY + 8),
      size: 7.5,
      font,
      color: rgb(0.4, 0.4, 0.4),
    },
  );

  // 100 mm verification bar centered horizontally inside the safe middle area
  const barLen = 100;
  drawScaleVerificationBar(page, font, centerX - barLen / 2, tpl.pageHeightMm - centerY - 22, barLen);

  return pdfDoc.save();
}
