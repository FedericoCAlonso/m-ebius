import type {
  ArucoMarkerDetection,
  ArucoSheetTemplate,
  DetectedSheet,
  Point2D,
} from '../types.ts';

/**
 * Standard printable ArUco reference sheets with SAFE margins (>= 18 mm to page edge).
 * Fixes the v1 bug where markers overflowed the page edge and triggered printer auto-scaling.
 *
 * All sheets use DICT_4X4_50 with non-overlapping IDs:
 * - A5: IDs 0..3  (20 mm markers, 100×150 mm center span inside 148×210 mm page, >= 14 mm edge margin)
 * - A4: IDs 4..7  (30 mm markers, 140×220 mm center span inside 210×297 mm page, >= 20 mm edge margin)
 * - A3: IDs 8..11 (45 mm markers, 210×320 mm center span inside 297×420 mm page, >= 21 mm edge margin)
 */
export const SHEET_TEMPLATES: readonly ArucoSheetTemplate[] = [
  createRectSheetTemplate('A5', 148, 210, [0, 1, 2, 3], 100, 150, 20),
  createRectSheetTemplate('A4', 210, 297, [4, 5, 6, 7], 140, 220, 30),
  createRectSheetTemplate('A3', 297, 420, [8, 9, 10, 11], 210, 320, 45),
];

/**
 * Legacy v1 printed sheet templates (20 mm markers with larger center spans),
 * supported optionally in case the user still has v1 sheets printed.
 */
export const LEGACY_V1_TEMPLATES: readonly ArucoSheetTemplate[] = [
  createRectSheetTemplate('A5 (v1)', 148, 210, [0, 1, 2, 3], 110, 170, 20),
  createRectSheetTemplate('A4 (v1)', 210, 297, [4, 5, 6, 7], 170, 260, 20),
  createRectSheetTemplate('A3 (v1)', 297, 420, [8, 9, 10, 11], 260, 380, 20),
];

/**
 * Exposes our printable ChArUco calibration boards (5x7, DICT_4X4_50, IDs 0..16)
 * as high-precision coplanar reference sheets (up to 17 markers = 68 sub-pixel corners!).
 */
export function createCharucoAsSheetTemplate(
  name: string,
  pageWidthMm: number,
  pageHeightMm: number,
  squaresX: number,
  squaresY: number,
  squareLengthMm: number,
  markerLengthMm: number,
): ArucoSheetTemplate {
  const markers: { id: number; centerMm: Point2D; markerSizeMm: number }[] = [];
  let nextId = 0;
  for (let row = 0; row < squaresY; row++) {
    for (let col = 0; col < squaresX; col++) {
      if ((col + row) % 2 === 1) {
        markers.push({
          id: nextId++,
          centerMm: {
            x: (col + 0.5) * squareLengthMm,
            y: (row + 0.5) * squareLengthMm,
          },
          markerSizeMm: markerLengthMm,
        });
      }
    }
  }
  return { name, pageWidthMm, pageHeightMm, markers };
}

export const CHARUCO_SHEET_TEMPLATES: Record<'A4' | 'A3', ArucoSheetTemplate> = {
  A4: createCharucoAsSheetTemplate('ChArUco A4', 210, 297, 5, 7, 34, 26),
  A3: createCharucoAsSheetTemplate('ChArUco A3', 297, 420, 5, 7, 50, 38),
};

/**
 * Orders 4 clicked rectangle corners reliably into clockwise image order [TL, TR, BR, BL]
 * so clicking in Z-order or counter-clockwise never creates a self-intersecting bowtie quad.
 */
export function orderRectangleCornersCW(
  pts: readonly [Point2D, Point2D, Point2D, Point2D],
): readonly [Point2D, Point2D, Point2D, Point2D] {
  const cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) / 4;
  const cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) / 4;

  // Sort clockwise in image coordinates (Y down => ascending atan2(y - cy, x - cx))
  const sorted = [...pts].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx),
  );

  // Rotate array so index 0 is Top-Left (minimum x + y)
  let tlIdx = 0;
  let minSum = Infinity;
  for (let i = 0; i < 4; i++) {
    const s = sorted[i]!.x + sorted[i]!.y;
    if (s < minSum) {
      minSum = s;
      tlIdx = i;
    }
  }

  return [
    sorted[tlIdx % 4]!,
    sorted[(tlIdx + 1) % 4]!,
    sorted[(tlIdx + 2) % 4]!,
    sorted[(tlIdx + 3) % 4]!,
  ];
}

export function createRectSheetTemplate(
  name: string,
  pageWidthMm: number,
  pageHeightMm: number,
  ids: readonly [number, number, number, number],
  spanXMm: number,
  spanYMm: number,
  markerSizeMm: number,
): ArucoSheetTemplate {
  const halfX = spanXMm / 2;
  const halfY = spanYMm / 2;
  const cx = pageWidthMm / 2;
  const cy = pageHeightMm / 2;

  return {
    name,
    pageWidthMm,
    pageHeightMm,
    markers: [
      { id: ids[0], centerMm: { x: cx - halfX, y: cy - halfY }, markerSizeMm }, // Top-Left
      { id: ids[1], centerMm: { x: cx + halfX, y: cy - halfY }, markerSizeMm }, // Top-Right
      { id: ids[2], centerMm: { x: cx - halfX, y: cy + halfY }, markerSizeMm }, // Bottom-Left
      { id: ids[3], centerMm: { x: cx + halfX, y: cy + halfY }, markerSizeMm }, // Bottom-Right
    ],
  };
}

/**
 * Returns the 4 physical corner coordinates (mm) of a square ArUco marker
 * in OpenCV's clockwise order: [TL, TR, BR, BL].
 */
export function getMarkerCornersMm(
  centerMm: Point2D,
  markerSizeMm: number,
): readonly [Point2D, Point2D, Point2D, Point2D] {
  const h = markerSizeMm / 2;
  return [
    { x: centerMm.x - h, y: centerMm.y - h }, // TL
    { x: centerMm.x + h, y: centerMm.y - h }, // TR
    { x: centerMm.x + h, y: centerMm.y + h }, // BR
    { x: centerMm.x - h, y: centerMm.y + h }, // BL
  ];
}

/**
 * Extracts all 2D-to-2D corner correspondences (up to 16 per sheet) from a DetectedSheet.
 * Uses all 4 corners of each detected marker (preserving OpenCV's clockwise order),
 * avoiding the projective center-averaging bias of v1.
 */
export function extractSheetCorrespondences(sheet: DetectedSheet): {
  objectPointsMm: Point2D[];
  imagePointsPx: Point2D[];
} {
  const specById = new Map(sheet.template.markers.map((m) => [m.id, m]));
  const objectPointsMm: Point2D[] = [];
  const imagePointsPx: Point2D[] = [];

  for (const det of sheet.detections) {
    const spec = specById.get(det.id);
    if (!spec) continue;
    const cornersMm = getMarkerCornersMm(spec.centerMm, spec.markerSizeMm);
    for (let k = 0; k < 4; k++) {
      objectPointsMm.push(cornersMm[k]!);
      imagePointsPx.push(det.corners[k]!);
    }
  }

  return { objectPointsMm, imagePointsPx };
}

/**
 * Groups raw marker detections into complete or partial sheets (>= minMarkers, default 3).
 * Supports multiple sheets of the same or different templates in a single image.
 */
export function groupMarkersIntoSheets(
  detections: readonly ArucoMarkerDetection[],
  templates: readonly ArucoSheetTemplate[] = SHEET_TEMPLATES,
  minMarkers = 3,
): DetectedSheet[] {
  const byId = new Map<number, ArucoMarkerDetection[]>();
  for (const det of detections) {
    const arr = byId.get(det.id);
    if (arr) arr.push(det);
    else byId.set(det.id, [det]);
  }

  const used = new Set<ArucoMarkerDetection>();
  const sheets: DetectedSheet[] = [];

  const markerCenterPx = (m: ArucoMarkerDetection): Point2D => ({
    x: (m.corners[0].x + m.corners[1].x + m.corners[2].x + m.corners[3].x) / 4,
    y: (m.corners[0].y + m.corners[1].y + m.corners[2].y + m.corners[3].y) / 4,
  });

  for (const template of templates) {
    // Try seeding from any unused marker belonging to this template
    for (const seedSpec of template.markers) {
      const seedCandidates = byId.get(seedSpec.id) ?? [];
      for (const seed of seedCandidates) {
        if (used.has(seed)) continue;
        const seedCenter = markerCenterPx(seed);
        const matched: ArucoMarkerDetection[] = [seed];

        for (const otherSpec of template.markers) {
          if (otherSpec.id === seedSpec.id) continue;
          const cands = (byId.get(otherSpec.id) ?? []).filter((c) => !used.has(c));
          if (cands.length === 0) continue;
          // Pick closest unused marker of that ID
          let best = cands[0]!;
          let bestDist = Infinity;
          for (const c of cands) {
            const cc = markerCenterPx(c);
            const d = Math.hypot(cc.x - seedCenter.x, cc.y - seedCenter.y);
            if (d < bestDist) {
              bestDist = d;
              best = c;
            }
          }
          matched.push(best);
        }

        if (matched.length >= minMarkers) {
          for (const m of matched) used.add(m);
          sheets.push({ template, detections: matched });
        }
      }
    }
  }

  return sheets;
}

export type DetectionPatternMode =
  | 'auto'
  | 'sheets_v2'
  | 'charuco_a4'
  | 'charuco_a3'
  | 'sheets_v1';

/**
 * Matches raw ArUco detections according to the selected reference pattern mode.
 * In 'auto' mode, if markers with ID >= 12 are present (exclusive to the 5x7 ChArUco board IDs 0..16),
 * it automatically matches as a ChArUco A4 board instead of mis-grouping IDs 0..11 as three sheets!
 */
export function groupMarkersByMode(
  detections: readonly ArucoMarkerDetection[],
  mode: DetectionPatternMode = 'auto',
): DetectedSheet[] {
  if (mode === 'charuco_a4') {
    return groupMarkersIntoSheets(detections, [CHARUCO_SHEET_TEMPLATES.A4], 4);
  }
  if (mode === 'charuco_a3') {
    return groupMarkersIntoSheets(detections, [CHARUCO_SHEET_TEMPLATES.A3], 4);
  }
  if (mode === 'sheets_v1') {
    return groupMarkersIntoSheets(detections, LEGACY_V1_TEMPLATES, 3);
  }
  if (mode === 'sheets_v2') {
    return groupMarkersIntoSheets(detections, SHEET_TEMPLATES, 3);
  }

  // Auto mode: detect ChArUco board if IDs 12..16 appear
  const hasCharucoOnlyIds = detections.some((d) => d.id >= 12 && d.id <= 16);
  if (hasCharucoOnlyIds) {
    return groupMarkersIntoSheets(detections, [CHARUCO_SHEET_TEMPLATES.A4], 4);
  }
  return groupMarkersIntoSheets(detections, SHEET_TEMPLATES, 3);
}
