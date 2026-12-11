/**
 * Minimal interface for OpenCV.js WASM heap-allocated objects that must be freed with .delete().
 */
export interface Deletable {
  delete(): void;
}

/**
 * RAII-style scope for OpenCV.js objects.
 * Every object registered with `track()` is guaranteed to be `.delete()`d in LIFO order
 * when `withMats()` exits (normally or via exception).
 */
export class MatScope {
  private readonly items: Deletable[] = [];

  track<T extends Deletable>(obj: T): T {
    this.items.push(obj);
    return obj;
  }

  dispose(): void {
    for (let i = this.items.length - 1; i >= 0; i--) {
      try {
        this.items[i]!.delete();
      } catch {
        // Ignore already-freed handles during teardown
      }
    }
    this.items.length = 0;
  }
}

export function withMats<R>(fn: (scope: MatScope) => R): R {
  const scope = new MatScope();
  try {
    return fn(scope);
  } finally {
    scope.dispose();
  }
}
