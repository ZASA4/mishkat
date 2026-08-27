import { defineConfig } from 'vitest/config'
import path from 'node:path'

// Kept separate from vite.config.ts on purpose. vitest ships its own nested copy of
// vite, so the two `Plugin` types are structurally identical but nominally different —
// putting the React plugin here makes `tsc -b` fail with a 20-line type mismatch. It is
// not needed: esbuild transforms JSX from the tsconfig's `"jsx": "react-jsx"` setting.
export default defineConfig({
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
      '@results': path.resolve(__dirname, '../evals/results'),
      '@benchmarks': path.resolve(__dirname, '../docs/benchmarks'),
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test-setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
  },
})
