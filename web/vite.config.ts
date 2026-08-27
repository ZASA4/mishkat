import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
      // The Metrics page imports the committed evaluation JSON directly, so the numbers
      // it shows are literally the files in the repository rather than a copy that can
      // drift. That requires reaching outside web/, hence the alias and the fs.allow.
      '@results': path.resolve(__dirname, '../evals/results'),
      '@benchmarks': path.resolve(__dirname, '../docs/benchmarks'),
    },
  },
  server: {
    port: 5173,
    fs: { allow: ['..'] },
    // The API runs on its own port in development. Proxying keeps the frontend's fetch
    // calls same-origin, which means no CORS preflight on every SSE request — and a
    // preflight on a streaming endpoint is a real source of first-token latency.
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/health': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
  build: { outDir: 'dist', sourcemap: true },
})
