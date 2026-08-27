import { describe, expect, it } from 'vitest'
import { STRINGS, t } from './i18n'

describe('i18n', () => {
  it('has the same keys in both locales', () => {
    // A missing Arabic string renders as `undefined` in the UI, which is the kind of
    // defect that only ever shows up in the language the author does not test in.
    expect(Object.keys(STRINGS.ar).sort()).toEqual(Object.keys(STRINGS.en).sort())
  })

  it('has no empty strings', () => {
    for (const [locale, table] of Object.entries(STRINGS)) {
      for (const [key, value] of Object.entries(table)) {
        expect(value.length, `${locale}.${key}`).toBeGreaterThan(0)
      }
    }
  })

  it('returns the requested locale', () => {
    expect(t('en', 'chat')).toBe('Chat')
    expect(t('ar', 'chat')).toBe('المحادثة')
  })

  it('substitutes placeholders', () => {
    expect(t('en', 'cardOf', { n: 2, total: 7 })).toBe('Card 2 of 7')
    expect(t('ar', 'cardOf', { n: 2, total: 7 })).toBe('البطاقة 2 من 7')
  })

  it('leaves an unsubstituted placeholder alone rather than crashing', () => {
    expect(t('en', 'cardOf')).toContain('{n}')
  })
})
