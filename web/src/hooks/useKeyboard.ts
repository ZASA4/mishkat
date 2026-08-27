import { useEffect } from 'react'

export interface Shortcut {
  /** Lower-case key, as reported by KeyboardEvent.key. */
  key: string
  meta?: boolean
  shift?: boolean
  handler: () => void
  description: string
}

/**
 * Bind global keyboard shortcuts.
 *
 * Typing keys are ignored while focus is in a field, otherwise pressing "l" to write
 * a question would navigate to the Library instead. Chorded shortcuts (⌘K, ⌘Enter)
 * still fire, because those are unambiguous.
 */
export function useKeyboard(shortcuts: Shortcut[], enabled = true): void {
  useEffect(() => {
    if (!enabled) return

    function onKeyDown(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null
      const typing =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable === true

      for (const shortcut of shortcuts) {
        const meta = shortcut.meta ? event.metaKey || event.ctrlKey : !event.metaKey && !event.ctrlKey
        const shift = shortcut.shift ? event.shiftKey : !event.shiftKey
        if (event.key.toLowerCase() !== shortcut.key || !meta || !shift) continue
        if (typing && !shortcut.meta) continue
        event.preventDefault()
        shortcut.handler()
        return
      }
    }

    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [shortcuts, enabled])
}
