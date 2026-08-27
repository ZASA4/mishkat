import { test } from '@playwright/test'
import { mockApi } from './fixtures'

/**
 * Captures the screenshots the README and docs use.
 *
 * Run with `npm run screenshots`. Uses the same mocked API as the e2e suite so the
 * images are deterministic — a screenshot that changes because the model phrased
 * something differently is not documentation, it is noise.
 */

const SHOTS = '../docs/screenshots'

test.use({ viewport: { width: 1440, height: 900 } })

test('chat with a cited answer and the source panel', async ({ page }) => {
  await mockApi(page)
  await page.goto('/')
  await page.getByRole('textbox', { name: /ask anything/i }).fill(
    'Why divide by the square root of d_k in scaled dot-product attention?',
  )
  await page.getByRole('button', { name: /^Ask$/ }).click()
  await page.getByText(/prevents the dot products/).waitFor()
  await page.getByRole('button', { name: /Transformers and the Attention/ }).click()
  await page.getByText(/is not cosmetic/).waitFor()
  await page.screenshot({ path: `${SHOTS}/01-chat-citation.png` })
})

test('chat in Arabic, right to left', async ({ page }) => {
  await mockApi(page)
  await page.goto('/')
  await page.getByRole('button', { name: /العربية/ }).click()
  await page.getByRole('textbox').first().fill('لماذا نقسم على الجذر التربيعي لبعد المفتاح؟')
  await page.getByRole('button', { name: /اسأل/ }).click()
  await page.getByText(/prevents the dot products/).waitFor()
  await page.screenshot({ path: `${SHOTS}/02-chat-arabic-rtl.png` })
})

test('library', async ({ page }) => {
  await mockApi(page)
  await page.goto('/')
  await page.getByRole('button', { name: /library/i }).click()
  await page.getByText('معالجة اللغة العربية الطبيعية').waitFor()
  await page.screenshot({ path: `${SHOTS}/03-library.png` })
})

test('metrics, rendered from the committed eval results', async ({ page }) => {
  await mockApi(page)
  await page.goto('/')
  await page.getByRole('button', { name: /metrics/i }).click()
  await page.getByText(/Retrieval ablation/).waitFor()
  await page.screenshot({ path: `${SHOTS}/04-metrics.png`, fullPage: true })
})

test('metrics in dark mode', async ({ page }) => {
  await mockApi(page)
  await page.goto('/')
  await page.getByRole('button', { name: /theme/i }).click()
  await page.getByRole('button', { name: /metrics/i }).click()
  await page.getByText(/Retrieval ablation/).waitFor()
  await page.screenshot({ path: `${SHOTS}/05-metrics-dark.png`, fullPage: true })
})
