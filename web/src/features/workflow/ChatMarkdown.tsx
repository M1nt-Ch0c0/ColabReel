import { memo, useMemo } from 'react'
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
  if (!/^https?:\/\//i.test(url)) return undefined
  try { return new URL(url).href } catch { return undefined }
}

type Align = 'left' | 'center' | 'right' | undefined
type Block =
  | { kind: 'md'; text: string }
  | { kind: 'table'; headers: string[]; aligns: Align[]; rows: string[][] }

function splitPipeRow(line: string): string[] {
  const trimmed = line.trim()
  const core = trimmed.replace(/^\|/, '').replace(/\|$/, '')
  const cells: string[] = []
  let current = ''
  for (let i = 0; i < core.length; i++) {
    const ch = core[i]
    if (ch === '\\' && core[i + 1] === '|') {
      current += '|'
      i++
    } else if (ch === '|') {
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
  if (!line.includes('|')) return null
  const cells = splitPipeRow(line)
  if (cells.length !== expectedCols || cells.length === 0) return null
  const aligns: Align[] = []
  for (const cell of cells) {
    if (!/^:?-{1,}:?$/.test(cell)) return null
    if (cell.startsWith(':') && cell.endsWith(':')) aligns.push('center')
    else if (cell.endsWith(':')) aligns.push('right')
    else if (cell.startsWith(':')) aligns.push('left')
    else aligns.push(undefined)
  }
  return aligns
}

function parseMarkdownBlocks(raw: string): Block[] {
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
    if (fenceMatch) {
      fence = { char: fenceMatch[1][0], len: fenceMatch[1].length }
      mdLines.push(line)
      continue
    }

    if (i + 1 < lines.length && line.includes('|') && !/^\s*(?:#{1,6}\s|>)/.test(line)) {
      const headers = splitPipeRow(line)
      const aligns = headers.length >= 2 || /^\s*\|/.test(line)
        ? parseSeparator(lines[i + 1], headers.length)
        : null
      if (aligns) {
        flushMd()
        const rows: string[][] = []
        let j = i + 2
        while (j < lines.length) {
          const rowLine = lines[j]
          if (!rowLine.trim() || !rowLine.includes('|') || /^\s*(?:`{3,}|~{3,}|#{1,6}\s|>)/.test(rowLine)) break
          const parsed = splitPipeRow(rowLine)
          const normalized = headers.map((_, idx) => parsed[idx] ?? '')
          rows.push(normalized)
          j++
        }
        blocks.push({ kind: 'table', headers, aligns, rows })
        i = j - 1
        continue
      }
    }

    mdLines.push(line)
  }
  flushMd()
  return blocks
}

export const ChatMarkdown = memo(function ChatMarkdown({ text }: { text: string }) {
  const blocks = useMemo(() => parseMarkdownBlocks(text), [text])
  return <div className="agent-markdown">
    {blocks.map((block, index) => block.kind === 'md'
      ? <Markdown key={index} skipHtml urlTransform={externalLink} components={components}>{block.text}</Markdown>
      : <div key={index} className="agent-table-wrap">
          <table>
            <thead>
              <tr>
                {block.headers.map((cell, ci) => (
                  <th key={ci} style={block.aligns[ci] ? { textAlign: block.aligns[ci] } : undefined}>
                    <Markdown skipHtml urlTransform={externalLink} components={inlineComponents}>{cell}</Markdown>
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
                        <Markdown skipHtml urlTransform={externalLink} components={inlineComponents}>{cell}</Markdown>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            )}
          </table>
        </div>)}
  </div>
})
