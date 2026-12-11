/**
 * Exact 4x4 interior bit patterns for OpenCV DICT_4X4_50 (IDs 0..17),
 * extracted directly from cv.getPredefinedDictionary(cv.DICT_4X4_50).generateImageMarker().
 * '1' = white cell, '0' = black cell. Row-major top-to-bottom, left-to-right.
 */
export const DICT_4X4_50_BITS: readonly string[] = [
  '1011010100110010', // ID 0
  '0000111110011010', // ID 1
  '0011001100101101', // ID 2
  '1001100101000110', // ID 3
  '0101010010011110', // ID 4
  '0111100111001101', // ID 5
  '1001111000101110', // ID 6
  '1100010011110010', // ID 7
  '1111111011011010', // ID 8
  '1100111101010110', // ID 9
  '1111100110010001', // ID 10
  '0001000110100111', // ID 11
  '0000111010110111', // ID 12
  '0010101000001111', // ID 13
  '0010010010110001', // ID 14
  '0010011000111110', // ID 15
  '0100011001100101', // ID 16
  '0110011000000000', // ID 17
];

/**
 * Returns a 6x6 boolean grid (true = BLACK, false = WHITE) for a DICT_4X4_50 marker
 * with 1-bit black border, row 0 = top, col 0 = left.
 */
export function getAruco6x6BlackGrid(id: number): boolean[][] {
  const bits = DICT_4X4_50_BITS[id];
  if (!bits || bits.length !== 16) {
    throw new Error(`DICT_4X4_50 ID ${id} fuera de rango soportado (0..${DICT_4X4_50_BITS.length - 1}).`);
  }

  const grid: boolean[][] = [];
  for (let r = 0; r < 6; r++) {
    const row: boolean[] = [];
    for (let c = 0; c < 6; c++) {
      if (r === 0 || r === 5 || c === 0 || c === 5) {
        row.push(true); // 1-bit solid black border
      } else {
        const bitChar = bits[(r - 1) * 4 + (c - 1)];
        row.push(bitChar === '0'); // '0' = black, '1' = white
      }
    }
    grid.push(row);
  }
  return grid;
}
