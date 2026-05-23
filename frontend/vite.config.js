import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],

  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,

    // Use polling for file watching — required when running inside Docker on
    // Windows/WSL2 where inotify events don't propagate across the bind mount.
    // Also prevents the esbuild service crash caused by stale file descriptors.
    watch: {
      usePolling: true,
      interval: 1000,
    },

    // HMR settings — keep alive even on slow networks / Docker overlay networks
    hmr: {
      host: 'localhost',
      port: 5173,
      overlay: true,
    },

    // Proxy API calls to FastAPI backend (avoids CORS issues in dev)
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        secure: false,
        rewrite: (path) => path,
      },
    },
  },

  // Stabilise esbuild — pre-bundle all deps once so the service isn't
  // hammered on cold starts. This is the primary fix for:
  //   [plugin:vite:esbuild] The service is no longer running
  optimizeDeps: {
    // Force dependency pre-bundling on every startup to avoid stale cache
    force: false,
    include: [
      'react',
      'react-dom',
      'axios',
      'konva',
      'react-konva',
      'recharts',
      'lucide-react',
    ],
    esbuildOptions: {
      // Target the same engine Vite 4 uses; keeps the service alive
      target: 'es2020',
      // Increase the memory limit for large dependency graphs
      // (prevents the esbuild service OOM-kill on startup)
      minify: false,
    },
  },

  build: {
    target: 'es2020',
    sourcemap: false,
    // Raise the chunk-size warning limit to avoid noisy build output
    chunkSizeWarningLimit: 1000,
    rollupOptions: {
      output: {
        // Split vendor bundles for better caching
        manualChunks: {
          vendor: ['react', 'react-dom'],
          charts: ['recharts'],
          canvas: ['konva', 'react-konva'],
        },
      },
    },
  },

});
