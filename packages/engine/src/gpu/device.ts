export interface GpuContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  preferredCanvasFormat: GPUTextureFormat;
  supportsFloat32Filterable: boolean;
  maxTextureDimension2D: number;
  maxStorageBufferBindingSize: number;
}

export class WebGpuUnsupportedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WebGpuUnsupportedError';
  }
}

/**
 * Initialize WebGPU-only device context (no WebGL2 fallback).
 * Requests optional `float32-filterable` when available; gracefully falls back
 * to manual `textureLoad` bilinear sampling otherwise.
 */
export async function initGpuContext(): Promise<GpuContext> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    throw new WebGpuUnsupportedError(
      'WebGPU is not available in this browser. Primera Web requires a modern desktop browser with WebGPU enabled (Chrome, Edge, Safari 26+, or Firefox Nightly).',
    );
  }

  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) {
    throw new WebGpuUnsupportedError(
      'Failed to acquire a WebGPU GPUAdapter. Ensure hardware acceleration is enabled.',
    );
  }

  const supportsFloat32Filterable = adapter.features.has('float32-filterable');
  const requiredFeatures: GPUFeatureName[] = [];
  if (supportsFloat32Filterable) {
    requiredFeatures.push('float32-filterable');
  }

  // Request generous limits up to adapter ceiling for 4K/8K rgba32float images
  const maxTex2D = Math.min(adapter.limits.maxTextureDimension2D, 16384);
  const maxBuf = Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024);
  const maxStorage = Math.min(
    adapter.limits.maxStorageBufferBindingSize,
    256 * 1024 * 1024,
  );

  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxTextureDimension2D: maxTex2D,
      maxBufferSize: maxBuf,
      maxStorageBufferBindingSize: maxStorage,
    },
  });

  const preferredCanvasFormat = navigator.gpu.getPreferredCanvasFormat();

  return {
    adapter,
    device,
    preferredCanvasFormat,
    supportsFloat32Filterable,
    maxTextureDimension2D: device.limits.maxTextureDimension2D,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
  };
}
