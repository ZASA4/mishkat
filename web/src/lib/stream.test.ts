import { describe, expect, it } from 'vitest'
import { parseFrames } from './stream'

describe('parseFrames', () => {
  it('parses a complete frame', () => {
    const { events, rest } = parseFrames('event: token\ndata: {"text":"hi"}\n\n')
    expect(events).toEqual([{ event: 'token', data: '{"text":"hi"}' }])
    expect(rest).toBe('')
  })

  it('keeps an incomplete trailing frame for the next chunk', () => {
    // The reason this function exists: with Arabic at ~3 bytes per character, an event
    // straddling two network chunks is the common case, not the edge case.
    const first = parseFrames('event: token\ndata: {"text":"الانتباه"}\n\nevent: tok')
    expect(first.events).toHaveLength(1)
    expect(first.rest).toBe('event: tok')

    const second = parseFrames(first.rest + 'en\ndata: {"text":"الذاتي"}\n\n')
    expect(second.events).toEqual([{ event: 'token', data: '{"text":"الذاتي"}' }])
    expect(second.rest).toBe('')
  })

  it('parses several frames from one chunk', () => {
    const { events } = parseFrames(
      'event: start\ndata: {"trace_id":"abc"}\n\nevent: token\ndata: {"text":"x"}\n\n',
    )
    expect(events.map((event) => event.event)).toEqual(['start', 'token'])
  })

  it('joins multi-line data fields', () => {
    const { events } = parseFrames('event: token\ndata: line one\ndata: line two\n\n')
    expect(events[0]?.data).toBe('line one\nline two')
  })

  it('ignores comment keep-alives', () => {
    const { events } = parseFrames(': keep-alive\n\nevent: token\ndata: {"text":"x"}\n\n')
    expect(events).toHaveLength(1)
  })

  it('ignores a frame with no data', () => {
    expect(parseFrames('event: token\n\n').events).toHaveLength(0)
  })

  it('handles an empty buffer', () => {
    expect(parseFrames('')).toEqual({ events: [], rest: '' })
  })
})
