import { describe, expect, it } from 'vitest'
import { dirOf, formatMs, formatTimestamp, isRtl } from './utils'

describe('isRtl', () => {
  it('detects Arabic', () => {
    expect(isRtl('الانتباه الذاتي')).toBe(true)
    expect(isRtl('ما هو الانتباه الذاتي؟')).toBe(true)
  })

  it('detects Latin', () => {
    expect(isRtl('self-attention')).toBe(false)
    expect(isRtl('What is self-attention?')).toBe(false)
  })

  it('counts letters only, so digits and punctuation do not tip the balance', () => {
    expect(isRtl('الانتباه 2017 !!!')).toBe(true)
    expect(isRtl('Adam 0.001 (beta-2 = 0.999)')).toBe(false)
  })

  it('handles empty and letterless input', () => {
    expect(isRtl('')).toBe(false)
    expect(isRtl('123 --- ...')).toBe(false)
  })

  it('agrees with the backend on a mostly-Arabic question with a Latin term', () => {
    // mishkat.arabic.is_rtl uses the same >= 0.5 letter ratio.
    expect(isRtl('ما هو الانتباه الذاتي في المحولات؟')).toBe(true)
  })
})

describe('dirOf', () => {
  it('returns a direction attribute value', () => {
    expect(dirOf('الشبكات العصبية')).toBe('rtl')
    expect(dirOf('neural networks')).toBe('ltr')
  })
})

describe('formatTimestamp', () => {
  it('matches the backend locator labels', () => {
    expect(formatTimestamp(0)).toBe('00:00')
    expect(formatTimestamp(9.4)).toBe('00:09')
    expect(formatTimestamp(61)).toBe('01:01')
    expect(formatTimestamp(247.4)).toBe('04:07')
    expect(formatTimestamp(3725)).toBe('1:02:05')
  })
})

describe('formatMs', () => {
  it('switches to seconds past a second', () => {
    expect(formatMs(43)).toBe('43 ms')
    expect(formatMs(965)).toBe('965 ms')
    expect(formatMs(1024)).toBe('1.02 s')
    expect(formatMs(15639)).toBe('15.6 s')
  })
})
