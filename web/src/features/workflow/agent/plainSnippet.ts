const MAX_SNIPPET_INPUT = 320

/** Strip Markdown syntax from the leading 320 chars into an O(1), linear, idempotent 1-line preview. */
export function plainSnippet(raw: string | null | undefined): string {
  if (!raw) return ''
  let text = raw.slice(0, MAX_SNIPPET_INPUT)
  if (raw.length > MAX_SNIPPET_INPUT) {
    const last = text.charCodeAt(text.length - 1)
    if (last >= 0xd800 && last <= 0xdbff) text = text.slice(0, -1)
  }
  text = text.replace(/\r\n?/g, '\n')
  text = text.replace(/\\([\\`*_{}[\]()#+\-.!|])/g, '$1')
  text = text.replace(/(?:`{3,}|~{3,})[ \t]*[a-zA-Z0-9_+-]{0,20}(?=\s|$)/g, ' ')
  text = text.replace(/<br\s*\/?>/gi, ' ')
  text = text.replace(/!\[([^\]]*)\]\([^)\n]*\)?/g, '$1')
  text = text.replace(/\[([^\]]+)\]\([^)\n]*\)?/g, '$1')
  text = text.replace(/\[([^\]]+)\]\[[^\]]*\]/g, '$1')
  text = text.replace(/`+([^`]+)`+/g, '$1').replace(/`+/g, '')
  text = text.replace(/(?:^|\s)\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?(?=\s|$)/g, ' ')
  text = text.replace(/^\s*\|+\s*|\s*\|+\s*$/gm, '').replace(/(?:\s*\|\s*)+/g, ' ')
  text = text.replace(/^[ \t]*#{1,6}[ \t]+/gm, '').replace(/(^|\s)#{1,6}[ \t]+/g, '$1')
  text = text.replace(/^[ \t]*(?:>[ \t]?)+/gm, '')
  text = text.replace(/^[ \t]*(?:[-*_][ \t]*){3,}$/gm, ' ')
  text = text.replace(/^[ \t]*[-*+][ \t]+/gm, '')
  for (let pass = 0; pass < 2; pass++) {
    text = text.replace(/\*\*([^\s*](?:[^*\n]*?[^\s*])?)\*\*/g, '$1')
    text = text.replace(/(^|[^\w])__([^\s_](?:[^_\n]*?[^\s_])?)__(?=[^\w]|$)/g, '$1$2')
    text = text.replace(/~~([^\s~](?:[^~\n]*?[^\s~])?)~~/g, '$1')
    text = text.replace(/(^|[^\w*])\*([^\s*](?:[^*\n]*?[^\s*])?)\*(?=[^\w*]|$)/g, '$1$2')
    text = text.replace(/(^|[^\w_])_([^\s_](?:[^_\n]*?[^\s_])?)_(?=[^\w_]|$)/g, '$1$2')
  }
  text = text.replace(/\*\*|~~/g, '')
  text = text.replace(/(^|[^\w])__(?=\S)|(?<=\S)__(?=[^\w]|$)/g, '$1')
  text = text.replace(/(^|\s)\*(?=\S)/g, '$1').replace(/(^|\s)\*+$/g, '')
  return text.replace(/\s+/g, ' ').trim()
}
