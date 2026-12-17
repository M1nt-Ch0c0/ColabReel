import { Fragment, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import Markdown, { type Components } from 'react-markdown'

const components: Components = {
  a: ({ href, children }) => href
    ? <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>
    : <>{children}</>,
  img: ({ alt }) => <>{alt}</>,
}

const inlineComponents: Components = {
  ...components,
  p: ({ children }) => <>{children}</>,
}

function externalLink(url: string) {
  const trimmed = url.trim()
  if (!/^https?:\/\//i.test(trimmed)) return undefined
  try {
    const parsed = new URL(trimmed)
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.href : undefined
  } catch {
    return undefined
  }
}

type Align = 'left' | 'center' | 'right' | undefined
type Block =
  | { kind: 'md'; text: string }
  | { kind: 'table'; headers: string[]; aligns: Align[]; rows: string[][]; quoted?: boolean }

const BR_TAG = /^<br\s*\/?>/i

function countRun(text: string, from: number, ch: string): number {
  let n = 0
  while (from + n < text.length && text[from + n] === ch) n++
  return n
}

function hasClosingBackticks(text: string, from: number, tickLen: number): boolean {
  for (let i = from; i < text.length; i++) {
    if (text[i] === '`') {
      const len = countRun(text, i, '`')
      if (len === tickLen) return true
      i += len - 1
    }
  }
  return false
}

function stripOuterPipes(line: string): string {
  let core = line.trim()
  if (core.startsWith('|')) core = core.slice(1)
  if (core.endsWith('|')) {
    let slashes = 0
    for (let i = core.length - 2; i >= 0 && core[i] === '\\'; i--) slashes++
    if (slashes % 2 === 0) core = core.slice(0, -1)
  }
  return core
}

function splitPipeRow(line: string): string[] {
  const core = stripOuterPipes(line)
  const cells: string[] = []
  let current = ''
  let codeTicks = 0
  for (let i = 0; i < core.length; i++) {
    const ch = core[i]
    if (ch === '\\' && core[i + 1] === '|') {
      current += '|'
      i++
    } else if (ch === '\\' && core[i + 1] === '\\') {
      current += '\\\\'
      i++
    } else if (ch === '`') {
      const len = countRun(core, i, '`')
      current += core.slice(i, i + len)
      if (codeTicks === 0) {
        if (hasClosingBackticks(core, i + len, len)) codeTicks = len
      } else if (len === codeTicks) {
        codeTicks = 0
      }
      i += len - 1
    } else if (ch === '|' && codeTicks === 0) {
      cells.push(current.trim())
      current = ''
    } else {
      current += ch
    }
  }
  cells.push(current.trim())
  return cells
}

function parseSeparator(line: string, expectedCols: number): Align[] | null {
  if (!line.includes('|') && expectedCols > 1) return null
  if (!line.includes('-')) return null
  const cells = splitPipeRow(line)
  if (cells.length !== expectedCols || cells.length === 0) return null
  const aligns: Align[] = []
  for (const cell of cells) {
    if (!/^:?\s*-{1,}\s*:?$/.test(cell)) return null
    if (cell.startsWith(':') && cell.endsWith(':')) aligns.push('center')
    else if (cell.endsWith(':')) aligns.push('right')
    else if (cell.startsWith(':')) aligns.push('left')
    else aligns.push(undefined)
  }
  return aligns
}

function stripQuotePrefix(line: string): { quoted: boolean; text: string } {
  const match = /^\s*(?:>\s?)+/.exec(line)
  return match ? { quoted: true, text: line.slice(match[0].length) } : { quoted: false, text: line }
}

function splitCellLines(cell: string): string[] {
  const parts: string[] = []
  let current = ''
  let codeTicks = 0
  for (let i = 0; i < cell.length; i++) {
    const ch = cell[i]
    if (ch === '`') {
      const len = countRun(cell, i, '`')
      current += cell.slice(i, i + len)
      if (codeTicks === 0) {
        if (hasClosingBackticks(cell, i + len, len)) codeTicks = len
      } else if (len === codeTicks) {
        codeTicks = 0
      }
      i += len - 1
      continue
    }
    if (codeTicks === 0 && ch === '<') {
      const br = BR_TAG.exec(cell.slice(i))
      if (br) {
        parts.push(current.trim())
        current = ''
        i += br[0].length - 1
        continue
      }
    }
    current += ch
  }
  parts.push(current.trim())
  return parts
}

function escapeLeadingBlockSyntax(line: string): string {
  const trimmed = line.trim()
  if (!trimmed) return ''
  // Neutralize CommonMark block triggers so table cells remain strictly inline.
  if (/^([-*_])(?:[ \t]*\1){2,}[ \t]*$/.test(trimmed)) return `\\${trimmed}`
  if (/^#{1,6}(?=[ \t]|$)/.test(trimmed)) return `\\${trimmed}`
  if (trimmed.startsWith('>')) return `\\${trimmed}`
  if (/^[-+*](?=[ \t]|$)/.test(trimmed)) return `\\${trimmed}`
  if (/^~{3,}/.test(trimmed)) return `\\${trimmed}`
  const fence = /^(`{3,})/.exec(trimmed)
  if (fence && !hasClosingBackticks(trimmed, fence[1].length, fence[1].length)) {
    return `\\${trimmed}`
  }
  const ordered = /^(\d{1,9})([.)])(?=[ \t]|$)/.exec(trimmed)
  if (ordered) return `${ordered[1]}\\${ordered[2]}${trimmed.slice(ordered[0].length)}`
  return trimmed
}

function parseMarkdownBlocks(raw: string): Block[] {
  if (!raw) return []
  const lines = raw.replace(/\r\n?/g, '\n').split('\n')
  const blocks: Block[] = []
  let mdLines: string[] = []
  let fence: { char: string; len: number } | null = null

  const flushMd = () => {
    if (!mdLines.length) return
    const joined = mdLines.join('\n')
    if (joined.trim()) blocks.push({ kind: 'md', text: joined })
    mdLines = []
  }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    const fenceMatch = /^\s*(`{3,}|~{3,})(.*)$/.exec(line)
    if (fence) {
      mdLines.push(line)
      if (fenceMatch && fenceMatch[1][0] === fence.char && fenceMatch[1].length >= fence.len && !fenceMatch[2].trim()) {
        fence = null
      }
      continue
    }
    if (fenceMatch && !(fenceMatch[1][0] === '`' && fenceMatch[2].includes('`'))) {
      fence = { char: fenceMatch[1][0], len: fenceMatch[1].length }
      mdLines.push(line)
      continue
    }

    const headerScope = stripQuotePrefix(line)
    const nextScope = i + 1 < lines.length ? stripQuotePrefix(lines[i + 1]) : null
    if (
      nextScope
      && headerScope.quoted === nextScope.quoted
      && headerScope.text.includes('|')
      && !/^\s*#{1,6}\s/.test(headerScope.text)
    ) {
      const headers = splitPipeRow(headerScope.text)
      const aligns = headers.length >= 2 || /^\s*\||\|\s*$/.test(headerScope.text)
        ? parseSeparator(nextScope.text, headers.length)
        : null
      if (aligns) {
        flushMd()
        const hasLeadingPipe = /^\s*\|/.test(headerScope.text)
        const rows: string[][] = []
        let j = i + 2
        while (j < lines.length) {
          let rowLine = lines[j]
          if (headerScope.quoted) {
            const rowScope = stripQuotePrefix(rowLine)
            if (!rowScope.quoted) break
            rowLine = rowScope.text
          }
          if (
            !rowLine.trim()
            || !rowLine.includes('|')
            || /^\s*(?:`{3,}|~{3,}|#{1,6}\s)/.test(rowLine)
            || (!headerScope.quoted && hasLeadingPipe && /^\s*>/.test(rowLine))
          ) break
          const parsed = splitPipeRow(rowLine)
          const normalized = headers.map((_, idx) => parsed[idx] ?? '')
          rows.push(normalized)
          j++
        }
        blocks.push({ kind: 'table', headers, aligns, rows, quoted: headerScope.quoted })
        i = j - 1
        continue
      }
    }

    mdLines.push(line)
  }
  flushMd()
  return blocks
}

function CellMarkdown({ cell }: { cell: string }) {
  const lines = splitCellLines(cell)
  return (
    <div className="agent-table-cell">
      {lines.map((line, idx) => {
        const inline = escapeLeadingBlockSyntax(line)
        return (
          <Fragment key={idx}>
            {idx > 0 && <br />}
            {inline && (
              <Markdown skipHtml urlTransform={externalLink} components={inlineComponents}>
                {inline}
              </Markdown>
            )}
          </Fragment>
        )
      })}
    </div>
  )
}

function TableWrap({ children }: { children: ReactNode }) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const [overflow, setOverflow] = useState({ left: false, right: false })
  const syncOverflow = useCallback(() => {
    const el = wrapRef.current
    if (!el) return
    const maxScroll = el.scrollWidth - el.clientWidth
    const left = el.scrollLeft > 1
    const right = maxScroll > 1 && el.scrollLeft < maxScroll - 1
    setOverflow(prev => (prev.left === left && prev.right === right ? prev : { left, right }))
  }, [])

  useLayoutEffect(syncOverflow, [syncOverflow, children])
  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    window.addEventListener('resize', syncOverflow)
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(syncOverflow) : undefined
    ro?.observe(el)
    if (el.firstElementChild) ro?.observe(el.firstElementChild)
    return () => { window.removeEventListener('resize', syncOverflow); ro?.disconnect() }
  }, [syncOverflow])

  return (
    <div className="agent-table-box" data-overflow-left={overflow.left ? '' : undefined} data-overflow-right={overflow.right ? '' : undefined}>
      <div ref={wrapRef} className="agent-table-wrap" onScroll={syncOverflow}>{children}</div>
    </div>
  )
}

export const ChatMarkdown = memo(function ChatMarkdown({ text }: { text: string }) {
  const blocks = useMemo(() => parseMarkdownBlocks(text ?? ''), [text])
  return (
    <div className="agent-markdown">
      {blocks.map((block, index) => {
        if (block.kind === 'md') {
          return <Markdown key={index} skipHtml urlTransform={externalLink} components={components}>{block.text}</Markdown>
        }
        const table = (
          <TableWrap>
            <table data-cols={block.headers.length}>
              <thead>
                <tr>
                  {block.headers.map((cell, ci) => (
                    <th key={ci} style={block.aligns[ci] ? { textAlign: block.aligns[ci] } : undefined}>
                      <CellMarkdown cell={cell} />
                    </th>
                  ))}
                </tr>
              </thead>
              {block.rows.length > 0 && (
                <tbody>
                  {block.rows.map((row, ri) => (
                    <tr key={ri}>
                      {row.map((cell, ci) => (
                        <td key={ci} style={block.aligns[ci] ? { textAlign: block.aligns[ci] } : undefined}>
                          <CellMarkdown cell={cell} />
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              )}
            </table>
          </TableWrap>
        )
        return block.quoted ? <blockquote key={index}>{table}</blockquote> : <Fragment key={index}>{table}</Fragment>
      })}
    </div>
  )
})
