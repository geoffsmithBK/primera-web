import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react()],
  optimizeDeps: {
    exclude: ['web-tree-sitter'],
  },
  assetsInclude: ['**/*.wasm', '**/*.dctl'],
  server: {
    fs: {
      allow: ['../..'],
    },
  },
  build: {
    target: 'es2022',
  },
});
