export interface PooledTexture {
  readonly id: number;
  readonly width: number;
  readonly height: number;
  readonly usage: GPUTextureUsageFlags;
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
}

interface PoolEntry {
  item: PooledTexture;
  key: string;
  refCount: number;
  destroyed: boolean;
}

export interface TexturePoolStats {
  totalAllocated: number;
  liveCheckedOut: number;
  availableInPool: number;
  recycleHits: number;
}

export type TextureFactory = (
  width: number,
  height: number,
  usage: GPUTextureUsageFlags,
) => { texture: GPUTexture; view: GPUTextureView };

/**
 * Reference-counted `rgba32float` GPU texture pool.
 * A 4K (3840x2160) `rgba32float` texture is ~33 MB, so intermediate DAG buffers
 * are recycled immediately once downstream consumers finish with them.
 */
export class Rgba32FloatTexturePool {
  private readonly factory: TextureFactory;
  private readonly freeByKey = new Map<string, PoolEntry[]>();
  private readonly byId = new Map<number, PoolEntry>();
  private nextId = 1;
  private totalAllocated = 0;
  private recycleHits = 0;

  constructor(
    device: GPUDevice,
    factoryOverride?: TextureFactory,
  ) {
    this.factory =
      factoryOverride ??
      ((width, height, usage) => {
        const texture = device.createTexture({
          size: { width, height, depthOrArrayLayers: 1 },
          format: 'rgba32float',
          usage,
        });
        return { texture, view: texture.createView() };
      });
  }

  private makeKey(width: number, height: number, usage: GPUTextureUsageFlags): string {
    return `${width}x${height}:${usage}`;
  }

  /**
   * Acquire a `rgba32float` texture with refCount = 1.
   */
  public acquire(
    width: number,
    height: number,
    usage: GPUTextureUsageFlags,
  ): PooledTexture {
    const key = this.makeKey(width, height, usage);
    const bucket = this.freeByKey.get(key);
    if (bucket && bucket.length > 0) {
      const entry = bucket.pop()!;
      entry.refCount = 1;
      this.recycleHits++;
      return entry.item;
    }

    const { texture, view } = this.factory(width, height, usage);
    const item: PooledTexture = {
      id: this.nextId++,
      width,
      height,
      usage,
      texture,
      view,
    };
    const entry: PoolEntry = {
      item,
      key,
      refCount: 1,
      destroyed: false,
    };
    this.byId.set(item.id, entry);
    this.totalAllocated++;
    return item;
  }

  public retain(item: PooledTexture): void {
    const entry = this.byId.get(item.id);
    if (!entry || entry.destroyed) {
      throw new Error(`Cannot retain unknown or destroyed texture #${item.id}`);
    }
    entry.refCount++;
  }

  public release(item: PooledTexture): void {
    const entry = this.byId.get(item.id);
    if (!entry || entry.destroyed) return;
    entry.refCount--;
    if (entry.refCount <= 0) {
      entry.refCount = 0;
      let bucket = this.freeByKey.get(entry.key);
      if (!bucket) {
        bucket = [];
        this.freeByKey.set(entry.key, bucket);
      }
      bucket.push(entry);
    }
  }

  /**
   * Destroy idle textures that do not match the active image dimensions (e.g. after loading a new still).
   */
  public pruneOtherDimensions(activeWidth: number, activeHeight: number): void {
    for (const [key, bucket] of this.freeByKey.entries()) {
      const kept: PoolEntry[] = [];
      for (const entry of bucket) {
        if (
          entry.item.width !== activeWidth ||
          entry.item.height !== activeHeight
        ) {
          entry.item.texture.destroy();
          entry.destroyed = true;
          this.byId.delete(entry.item.id);
        } else {
          kept.push(entry);
        }
      }
      if (kept.length > 0) this.freeByKey.set(key, kept);
      else this.freeByKey.delete(key);
    }
  }

  public destroyAll(): void {
    for (const entry of this.byId.values()) {
      if (!entry.destroyed) {
        entry.item.texture.destroy();
        entry.destroyed = true;
      }
    }
    this.byId.clear();
    this.freeByKey.clear();
  }

  public getStats(): TexturePoolStats {
    let availableInPool = 0;
    for (const bucket of this.freeByKey.values()) {
      availableInPool += bucket.length;
    }
    const liveCheckedOut = this.byId.size - availableInPool;
    return {
      totalAllocated: this.totalAllocated,
      liveCheckedOut,
      availableInPool,
      recycleHits: this.recycleHits,
    };
  }
}
