import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import type { CameraProfile } from '../core/types.ts';

interface MobiusDB extends DBSchema {
  cameraProfiles: {
    key: string;
    value: CameraProfile;
    indexes: { 'by-createdAt': string };
  };
}

const DB_NAME = 'mobius-v2';
const DB_VERSION = 1;

let dbPromise: Promise<IDBPDatabase<MobiusDB>> | null = null;

function getDB(): Promise<IDBPDatabase<MobiusDB>> {
  if (!dbPromise) {
    dbPromise = openDB<MobiusDB>(DB_NAME, DB_VERSION, {
      upgrade(db) {
        if (!db.objectStoreNames.contains('cameraProfiles')) {
          const store = db.createObjectStore('cameraProfiles', { keyPath: 'id' });
          store.createIndex('by-createdAt', 'createdAt');
        }
      },
    });
  }
  return dbPromise;
}

export async function listCameraProfiles(): Promise<CameraProfile[]> {
  const db = await getDB();
  const all = await db.getAll('cameraProfiles');
  return all.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function saveCameraProfile(profile: CameraProfile): Promise<void> {
  const db = await getDB();
  await db.put('cameraProfiles', profile);
}

export async function deleteCameraProfile(id: string): Promise<void> {
  const db = await getDB();
  await db.delete('cameraProfiles', id);
}

export function serializeCameraProfile(profile: CameraProfile): string {
  return JSON.stringify({ schema: 'mobius-camera-profile-v2', profile }, null, 2);
}

export function parseCameraProfileJson(raw: string): CameraProfile {
  const parsed = JSON.parse(raw) as unknown;
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Archivo JSON inválido.');
  }
  const obj = parsed as Record<string, unknown>;
  const candidate = (obj.profile ?? obj) as Record<string, unknown>;

  if (
    typeof candidate.name !== 'string' ||
    typeof candidate.width !== 'number' ||
    typeof candidate.height !== 'number' ||
    !candidate.intrinsics ||
    !candidate.distortion
  ) {
    throw new Error('El archivo no contiene un perfil de cámara Möbius v2 válido.');
  }

  const intr = candidate.intrinsics as Record<string, unknown>;
  const dist = candidate.distortion as Record<string, unknown>;
  const nums = [
    intr.fx, intr.fy, intr.cx, intr.cy,
    dist.k1, dist.k2, dist.p1, dist.p2, dist.k3,
  ];
  if (nums.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
    throw new Error('Parámetros numéricos de calibración inválidos.');
  }

  return {
    id: typeof candidate.id === 'string' && candidate.id ? candidate.id : `cam_${Date.now()}`,
    name: candidate.name.trim() || 'Cámara importada',
    width: candidate.width,
    height: candidate.height,
    intrinsics: {
      fx: intr.fx as number,
      fy: intr.fy as number,
      cx: intr.cx as number,
      cy: intr.cy as number,
    },
    distortion: {
      k1: dist.k1 as number,
      k2: dist.k2 as number,
      p1: dist.p1 as number,
      p2: dist.p2 as number,
      k3: dist.k3 as number,
    },
    reprojectionErrorPx:
      typeof candidate.reprojectionErrorPx === 'number' ? candidate.reprojectionErrorPx : 0,
    calibrationImagesCount:
      typeof candidate.calibrationImagesCount === 'number' ? candidate.calibrationImagesCount : 0,
    createdAt:
      typeof candidate.createdAt === 'string' ? candidate.createdAt : new Date().toISOString(),
  };
}
