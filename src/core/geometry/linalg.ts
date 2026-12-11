import type { Mat3, Vec3 } from '../types.ts';

export function vec3(x: number, y: number, z: number): Vec3 {
  return { x, y, z };
}

export function add3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

export function sub3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

export function scale3(v: Vec3, s: number): Vec3 {
  return { x: v.x * s, y: v.y * s, z: v.z * s };
}

export function dot3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function cross3(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

export function norm3(v: Vec3): number {
  return Math.hypot(v.x, v.y, v.z);
}

export function normalize3(v: Vec3): Vec3 {
  const n = norm3(v);
  if (n < 1e-15) {
    throw new Error('Cannot normalize zero-length 3D vector.');
  }
  return { x: v.x / n, y: v.y / n, z: v.z / n };
}

export function dist3(a: Vec3, b: Vec3): number {
  return norm3(sub3(a, b));
}

export function mat3MulVec(m: Mat3, v: Vec3): Vec3 {
  return {
    x: m[0] * v.x + m[1] * v.y + m[2] * v.z,
    y: m[3] * v.x + m[4] * v.y + m[5] * v.z,
    z: m[6] * v.x + m[7] * v.y + m[8] * v.z,
  };
}

export function mat3Mul(a: Mat3, b: Mat3): Mat3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],

    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],

    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

export function mat3Transpose(m: Mat3): Mat3 {
  return [
    m[0], m[3], m[6],
    m[1], m[4], m[7],
    m[2], m[5], m[8],
  ];
}

export function mat3Det(m: Mat3): number {
  return (
    m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) +
    m[2] * (m[3] * m[7] - m[4] * m[6])
  );
}

export function mat3Invert(m: Mat3): Mat3 | null {
  const det = mat3Det(m);
  if (Math.abs(det) < 1e-15) return null;
  const inv = 1 / det;
  return [
    (m[4] * m[8] - m[5] * m[7]) * inv,
    (m[2] * m[7] - m[1] * m[8]) * inv,
    (m[1] * m[5] - m[2] * m[4]) * inv,

    (m[5] * m[6] - m[3] * m[8]) * inv,
    (m[0] * m[8] - m[2] * m[6]) * inv,
    (m[2] * m[3] - m[0] * m[5]) * inv,

    (m[3] * m[7] - m[4] * m[6]) * inv,
    (m[1] * m[6] - m[0] * m[7]) * inv,
    (m[0] * m[4] - m[1] * m[3]) * inv,
  ];
}

export function mat3FromCols(c0: Vec3, c1: Vec3, c2: Vec3): Mat3 {
  return [
    c0.x, c1.x, c2.x,
    c0.y, c1.y, c2.y,
    c0.z, c1.z, c2.z,
  ];
}

export function mat3Col(m: Mat3, col: 0 | 1 | 2): Vec3 {
  if (col === 0) return { x: m[0], y: m[3], z: m[6] };
  if (col === 1) return { x: m[1], y: m[4], z: m[7] };
  return { x: m[2], y: m[5], z: m[8] };
}

/**
 * Solves dense square linear system A * x = b using Gaussian elimination with partial pivoting.
 * A is row-major Float64Array of size n*n, b is Float64Array of size n.
 * Returns null if singular.
 */
export function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const M = new Float64Array(n * (n + 1));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      M[r * (n + 1) + c] = A[r * n + c]!;
    }
    M[r * (n + 1) + n] = b[r]!;
  }

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col * (n + 1) + col]!);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(M[r * (n + 1) + col]!);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-14) return null;

    if (pivotRow !== col) {
      for (let c = col; c <= n; c++) {
        const tmp = M[col * (n + 1) + c]!;
        M[col * (n + 1) + c] = M[pivotRow * (n + 1) + c]!;
        M[pivotRow * (n + 1) + c] = tmp;
      }
    }

    const pivot = M[col * (n + 1) + col]!;
    for (let r = col + 1; r < n; r++) {
      const factor = M[r * (n + 1) + col]! / pivot;
      if (factor === 0) continue;
      M[r * (n + 1) + col] = 0;
      for (let c = col + 1; c <= n; c++) {
        M[r * (n + 1) + c] = M[r * (n + 1) + c]! - factor * M[col * (n + 1) + c]!;
      }
    }
  }

  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r * (n + 1) + n]!;
    for (let c = r + 1; c < n; c++) {
      sum -= M[r * (n + 1) + c]! * x[c]!;
    }
    x[r] = sum / M[r * (n + 1) + r]!;
  }
  return x;
}

/**
 * Symmetric eigendecomposition via cyclic Jacobi rotations.
 * Input S is symmetric n×n in row-major Float64Array.
 * Returns eigenvalues (descending) and eigenvectors (columns of V, row-major n×n).
 */
export function jacobiEigenSymmetric(
  S: Float64Array,
  n: number,
  maxSweeps = 100,
): { eigenvalues: Float64Array; eigenvectors: Float64Array } {
  const A = new Float64Array(S);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = Math.abs(A[p * n + q]!);
        if (apq > maxOff) maxOff = apq;
      }
    }
    if (maxOff < 1e-14) break;

    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q]!;
        if (Math.abs(apq) < 1e-15) continue;

        const app = A[p * n + p]!;
        const aqq = A[q * n + q]!;
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = 0;
        A[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * n + p]!;
          const arq = A[r * n + q]!;
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          A[r * n + p] = nrp;
          A[p * n + r] = nrp;
          A[r * n + q] = nrq;
          A[q * n + r] = nrq;
        }

        for (let r = 0; r < n; r++) {
          const vrp = V[r * n + p]!;
          const vrq = V[r * n + q]!;
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  // Sort eigenvalues descending
  const indices = Array.from({ length: n }, (_, i) => i);
  indices.sort((i, j) => A[j * n + j]! - A[i * n + i]!);

  const eigenvalues = new Float64Array(n);
  const eigenvectors = new Float64Array(n * n);
  for (let col = 0; col < n; col++) {
    const srcCol = indices[col]!;
    eigenvalues[col] = A[srcCol * n + srcCol]!;
    for (let r = 0; r < n; r++) {
      eigenvectors[r * n + col] = V[r * n + srcCol]!;
    }
  }

  return { eigenvalues, eigenvectors };
}

/**
 * Projects an arbitrary 3x3 matrix M onto the nearest proper rotation matrix in SO(3)
 * (minimizing Frobenius norm ||R - M||_F) via Polar Decomposition / SVD.
 */
export function projectToSO3(M: Mat3): Mat3 {
  // Compute S = M^T * M (3x3 symmetric positive semi-definite)
  const Mt = mat3Transpose(M);
  const S3 = mat3Mul(Mt, M);
  const { eigenvalues, eigenvectors } = jacobiEigenSymmetric(new Float64Array(S3), 3);

  const V: Mat3 = [
    eigenvectors[0]!, eigenvectors[1]!, eigenvectors[2]!,
    eigenvectors[3]!, eigenvectors[4]!, eigenvectors[5]!,
    eigenvectors[6]!, eigenvectors[7]!, eigenvectors[8]!,
  ];

  const s0 = Math.sqrt(Math.max(0, eigenvalues[0]!));
  const s1 = Math.sqrt(Math.max(0, eigenvalues[1]!));
  const s2 = Math.sqrt(Math.max(0, eigenvalues[2]!));

  // Columns of U = M * V * Sigma^{-1}
  const MV = mat3Mul(M, V);
  const u0 = s0 > 1e-12 ? scale3(mat3Col(MV, 0), 1 / s0) : vec3(1, 0, 0);
  const u1 = s1 > 1e-12 ? scale3(mat3Col(MV, 1), 1 / s1) : normalize3(cross3(u0, vec3(0, 0, 1)));
  let u2 = s2 > 1e-12 ? scale3(mat3Col(MV, 2), 1 / s2) : normalize3(cross3(u0, u1));

  // Ensure proper rotation det(U * V^T) = +1
  let U = mat3FromCols(normalize3(u0), normalize3(u1), normalize3(u2));
  let R = mat3Mul(U, mat3Transpose(V));
  if (mat3Det(R) < 0) {
    u2 = scale3(u2, -1);
    U = mat3FromCols(normalize3(u0), normalize3(u1), normalize3(u2));
    R = mat3Mul(U, mat3Transpose(V));
  }
  return R;
}

/**
 * Computes a normalized 2D homography H (3x3) mapping srcPts[i] -> dstPts[i]
 * using Normalized Direct Linear Transform (Hartley's algorithm).
 * Works for N >= 4 point correspondences.
 */
export function computeHomographyDLT(
  srcPts: readonly { x: number; y: number }[],
  dstPts: readonly { x: number; y: number }[],
): Mat3 {
  const n = srcPts.length;
  if (n < 4 || dstPts.length !== n) {
    throw new Error(`Homography requires >= 4 matching points (got ${n} and ${dstPts.length}).`);
  }

  const normSrc = normalizePoints2D(srcPts);
  const normDst = normalizePoints2D(dstPts);

  // Build A^T * A (9x9 symmetric) directly to find smallest singular vector of A
  const AtA = new Float64Array(81);
  const row1 = new Float64Array(9);
  const row2 = new Float64Array(9);

  for (let i = 0; i < n; i++) {
    const sx = normSrc.pts[i]!.x;
    const sy = normSrc.pts[i]!.y;
    const dx = normDst.pts[i]!.x;
    const dy = normDst.pts[i]!.y;

    row1[0] = -sx; row1[1] = -sy; row1[2] = -1;
    row1[3] = 0;   row1[4] = 0;   row1[5] = 0;
    row1[6] = dx * sx; row1[7] = dx * sy; row1[8] = dx;

    row2[0] = 0;   row2[1] = 0;   row2[2] = 0;
    row2[3] = -sx; row2[4] = -sy; row2[5] = -1;
    row2[6] = dy * sx; row2[7] = dy * sy; row2[8] = dy;

    for (let r = 0; r < 9; r++) {
      for (let c = r; c < 9; c++) {
        const val = row1[r]! * row1[c]! + row2[r]! * row2[c]!;
        AtA[r * 9 + c] = AtA[r * 9 + c]! + val;
      }
    }
  }
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < r; c++) {
      AtA[r * 9 + c] = AtA[c * 9 + r]!;
    }
  }

  const { eigenvectors } = jacobiEigenSymmetric(AtA, 9, 150);
  // Smallest eigenvalue is at column 8
  const Hnorm: Mat3 = [
    eigenvectors[0 * 9 + 8]!, eigenvectors[1 * 9 + 8]!, eigenvectors[2 * 9 + 8]!,
    eigenvectors[3 * 9 + 8]!, eigenvectors[4 * 9 + 8]!, eigenvectors[5 * 9 + 8]!,
    eigenvectors[6 * 9 + 8]!, eigenvectors[7 * 9 + 8]!, eigenvectors[8 * 9 + 8]!,
  ];

  // Denormalize: H = T_dst^{-1} * Hnorm * T_src
  const TdstInv = mat3Invert(normDst.T);
  if (!TdstInv) throw new Error('Degenerate destination points in homography.');
  const Hraw = mat3Mul(mat3Mul(TdstInv, Hnorm), normSrc.T);

  const scale = Math.abs(Hraw[8]) > 1e-12 ? Hraw[8] : 1;
  return [
    Hraw[0] / scale, Hraw[1] / scale, Hraw[2] / scale,
    Hraw[3] / scale, Hraw[4] / scale, Hraw[5] / scale,
    Hraw[6] / scale, Hraw[7] / scale, Hraw[8] / scale,
  ];
}

function normalizePoints2D(pts: readonly { x: number; y: number }[]): {
  pts: { x: number; y: number }[];
  T: Mat3;
} {
  let mx = 0;
  let my = 0;
  for (const p of pts) {
    mx += p.x;
    my += p.y;
  }
  mx /= pts.length;
  my /= pts.length;

  let meanDist = 0;
  for (const p of pts) {
    meanDist += Math.hypot(p.x - mx, p.y - my);
  }
  meanDist /= pts.length;
  const s = meanDist > 1e-12 ? Math.SQRT2 / meanDist : 1;

  const normPts = pts.map((p) => ({
    x: (p.x - mx) * s,
    y: (p.y - my) * s,
  }));

  const T: Mat3 = [
    s, 0, -s * mx,
    0, s, -s * my,
    0, 0, 1,
  ];
  return { pts: normPts, T };
}
