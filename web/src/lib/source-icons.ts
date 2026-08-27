import { AudioLines, FileText, FileType2, Presentation, ScanLine } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'

const ICONS: Record<string, LucideIcon> = {
  pdf: FileText,
  pptx: Presentation,
  docx: FileType2,
  markdown: FileType2,
  text: FileType2,
  audio: AudioLines,
}

/** The icon for a source kind. Scanned documents get the scanner glyph. */
export function sourceIcon(kind: string, ocr = false): LucideIcon {
  if (ocr) return ScanLine
  return ICONS[kind] ?? FileText
}
