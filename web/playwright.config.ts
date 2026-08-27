import { defineConfig, devices } from '@playwright/test'

/**
 * The e2e suite drives the built app against a *mocked* API.
 *
 * Deliberate: the real backend needs a 4.7 GB model and ten seconds per answer, which
 * would make the suite too slow to run on every commit and would make it fail whenever
 * the model phrased something differently. What is under test here is the frontend —
 * SSE parsing, citation chips, the source panel, RTL, the theme — and those are exactly
 * the things a mocked stream exercises deterministically. The backend has its own 579
 * tests, including the real streaming endpoint.
 */
export default defineConfig({
  testDir: './e2e',
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 2 : 0,
  workers: process.env.CI ? 1 : undefined,
  reporter: process.env.CI ? [['github'], ['html', { open: 'never' }]] : [['list']],
  use: {
    baseURL: 'http://127.0.0.1:4173',
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    // --host 127.0.0.1 is required: vite preview otherwise binds `localhost`, which
    // resolves to ::1 first, and Playwright polls 127.0.0.1 and times out.
    command: 'npm run build && npm run preview -- --port 4173 --strictPort --host 127.0.0.1',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: !process.env.CI,
    timeout: 180_000,
    // npm on this machine needs its cache pointed somewhere writable; the Playwright
    // subprocess does not inherit the shell export, and the failure it produces
    // ("webServer was not able to start, exit code 2") says nothing about the cause.
    env: { NPM_CONFIG_CACHE: process.env.NPM_CONFIG_CACHE ?? '../.npm-cache' },
    stdout: 'pipe',
    stderr: 'pipe',
  },
})
