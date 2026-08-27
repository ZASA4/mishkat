import { expect, test } from '@playwright/test'
import { mockApi } from './fixtures'

test.describe('chat flow', () => {
  test('streams an answer and opens the cited source', async ({ page }) => {
    await mockApi(page)
    await page.goto('/')

    await expect(page.getByRole('heading', { name: 'Mishkat' })).toBeVisible()

    const input = page.getByRole('textbox', { name: /ask anything/i })
    await input.fill('Why divide by the square root of d_k?')
    await page.getByRole('button', { name: /^Ask$/ }).click()

    // The answer arrives token by token and ends with a citation chip.
    await expect(page.getByText(/prevents the dot products/)).toBeVisible()
    const chip = page.getByRole('button', { name: /Transformers and the Attention Mechanism/ })
    await expect(chip).toBeVisible()

    // Sources are disclosed before generation finishes, and are listed under the answer.
    await expect(page.getByText(/Sources \(1\)/)).toBeVisible()

    // Clicking the chip opens the source panel with the exact quoted span.
    await chip.click()
    await expect(page.getByText(/is not cosmetic/)).toBeVisible()
    await expect(page.getByRole('link', { name: /open source file/i })).toBeVisible()
  })

  test('shows throughput and the trace id once generation completes', async ({ page }) => {
    await mockApi(page)
    await page.goto('/')
    await page.getByRole('textbox', { name: /ask anything/i }).fill('anything')
    await page.getByRole('button', { name: /^Ask$/ }).click()
    await expect(page.getByText(/4\.3 tok\/s/)).toBeVisible()
    await expect(page.getByText(/Trace e2etrac/)).toBeVisible()
  })

  test('marks a refusal rather than presenting it as an answer', async ({ page }) => {
    await mockApi(page, { refused: true })
    await page.goto('/')
    await page.getByRole('textbox', { name: /ask anything/i }).fill('unanswerable question')
    await page.getByRole('button', { name: /^Ask$/ }).click()
    await expect(page.getByText(/Not enough in the material/)).toBeVisible()
  })

  test('sends on Enter and keeps a newline on Shift+Enter', async ({ page }) => {
    await mockApi(page)
    await page.goto('/')
    const input = page.getByRole('textbox', { name: /ask anything/i })
    await input.fill('first line')
    await input.press('Shift+Enter')
    await input.type('second line')
    await expect(input).toHaveValue(/first line\nsecond line/)
    await input.press('Enter')
    await expect(page.getByText(/prevents the dot products/)).toBeVisible()
  })
})

test.describe('interface', () => {
  test('switches to Arabic and flips the layout to RTL', async ({ page }) => {
    await mockApi(page)
    await page.goto('/')
    await expect(page.locator('html')).toHaveAttribute('dir', 'ltr')

    await page.getByRole('button', { name: /العربية/ }).click()
    await expect(page.locator('html')).toHaveAttribute('dir', 'rtl')
    await expect(page.locator('html')).toHaveAttribute('lang', 'ar')
    await expect(page.getByRole('heading', { name: 'مشكاة' })).toBeVisible()
  })

  test('toggles dark mode and remembers it across a reload', async ({ page }) => {
    await mockApi(page)
    await page.goto('/')
    await page.getByRole('button', { name: /theme/i }).click()
    await expect(page.locator('html')).toHaveClass(/dark/)
    await page.reload()
    await expect(page.locator('html')).toHaveClass(/dark/)
  })

  test('navigates between sections with keyboard shortcuts', async ({ page }) => {
    await mockApi(page)
    await page.goto('/')
    await page.locator('body').press('l')
    await expect(page.getByText(/documents/)).toBeVisible()
    await page.locator('body').press('m')
    await expect(page.getByRole('heading', { name: /metrics/i })).toBeVisible()
    await page.locator('body').press('c')
    await expect(page.getByRole('textbox', { name: /ask anything/i })).toBeVisible()
  })

  test('library lists documents and marks the OCR source', async ({ page }) => {
    await mockApi(page)
    await page.goto('/')
    await page.getByRole('button', { name: /library/i }).click()
    await expect(page.getByText('معالجة اللغة العربية الطبيعية')).toBeVisible()
    await expect(page.getByText('OCR')).toBeVisible()
    await expect(page.getByText('71')).toBeVisible()
  })

  test('metrics page renders the committed evaluation numbers', async ({ page }) => {
    await mockApi(page)
    await page.goto('/')
    await page.getByRole('button', { name: /metrics/i }).click()
    // These come from evals/results/baseline.json via a direct import, so a stale page
    // is impossible by construction.
    await expect(page.getByText('nDCG@10').first()).toBeVisible()
    await expect(page.getByText('0.996').first()).toBeVisible()
    await expect(page.getByText(/Apple M3 Pro/)).toBeVisible()
    await expect(page.getByText(/Hybrid \+ reranker/)).toBeVisible()
  })
})
