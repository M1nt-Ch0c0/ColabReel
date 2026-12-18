import { Check, Copy } from 'lucide-react'
import {
  Children, cloneElement, Fragment, isValidElement, memo, useCallback, useEffect, useLayoutEffect,
  useMemo, useRef, useState, type ReactElement, type ReactNode,
} from 'react'
import Markdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { copyText } from '../../lib/util'
import { AGENT_COPY as C, STAGE_REF_PATTERN } from './agentCopy'

export type StageRefTarget =
  | { kind: 'round'; id: string; label: string }
  | { kind: 'shot'; n: number; label: string }

const MEDIA_ORIGIN = 'https://studio.invalid'
const CONTROL_CHAR_RE = /[\x00-\x1f\x7f]/ // eslint-disable-line no-control-regex
const ENCODED_TRAVERSAL_RE = /%(?:2e|2f|5c)/i

export function safeStudioMediaUrl(url: string): string | undefined {
  const trimmed = url.trim()
  if (!trimmed.startsWith('/') || trimmed.startsWith('//') || trimmed.includes('\\')) return undefined
  if (CONTROL_CHAR_RE.test(trimmed) || ENCODED_TRAVERSAL_RE.test(trimmed)) return undefined
  try {
    const parsed = new URL(trimmed, MEDIA_ORIGIN)
    if (parsed.origin !== MEDIA_ORIGIN) return undefined
    if (!/^\/api\/(?:rounds|workflows|reference)(?:\/|$)/.test(parsed.pathname)) return undefined
    return `${parsed.pathname}${parsed.search}`
  } catch {
    return undefined
  }
}

function safeMarkdownUrl(url: string, key?: string): string {
  if (key === 'src') return safeStudioMediaUrl(url) ?? ''
  const trimmed = url.trim()
  if (!/^https?:\/\//i.test(trimmed)) return ''
  try {
    const parsed = new URL(trimmed)
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.href : ''
  } catch {
    return ''
  }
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

function extractText(node: ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(extractText).join('')
  if (isValidElement<{ children?: ReactNode }>(node)) return extractText(node.props.children)
  return ''
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const [copied, setCopied] = useState(false)
  const timerRef = useRef<number>(0)

  useEffect(() => () => window.clearTimeout(timerRef.current), [])

  let language = ''
  const childArray = Children.toArray(children)
  const first = childArray[0]
  if (isValidElement<{ className?: string; children?: ReactNode }>(first)) {
    const match = /language-([A-Za-z0-9_+-]+)/.exec(first.props.className ?? '')
    if (match) language = match[1]
  }
  const rawCode = extractText(children).replace(/\n$/, '')

  async function handleCopy() {
    if (!rawCode) return
    const ok = await copyText(rawCode)
    if (!ok) return
    setCopied(true)
    window.clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => setCopied(false), 1600)
  }

  return (
    <div className="agent-code-block">
      <div className="agent-code-head">
        <span className="agent-code-lang" data-user-content={language ? '' : undefined}>
          {language || C.agent.markdown.codeFallback}
        </span>
        <button
          type="button"
          className="agent-code-copy"
          aria-label={copied ? C.agent.markdown.copiedCode : C.agent.markdown.copyCode}
          onClick={() => void handleCopy()}
        >
          {copied ? <Check size={12} /> : <Copy size={12} />}
          <span>{copied ? C.agent.markdown.copiedCode : C.agent.markdown.copyCode}</span>
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  )
}

function renderStageChips(
  node: ReactNode,
  onStageRef: (target: StageRefTarget) => void,
  knownRoundIds?: ReadonlySet<string>,
): ReactNode {
  if (typeof node === 'string') {
    STAGE_REF_PATTERN.lastIndex = 0
    if (!STAGE_REF_PATTERN.test(node)) return node
    STAGE_REF_PATTERN.lastIndex = 0
    const out: ReactNode[] = []
    let last = 0
    let match: RegExpExecArray | null
    let keySeq = 0
    while ((match = STAGE_REF_PATTERN.exec(node)) !== null) {
      const full = match[0]
      const roundId = match[1]
      const shotNum = match[2] ? Number(match[2]) : 0
      const validRound = !!roundId && (!knownRoundIds || knownRoundIds.has(roundId))
      const validShot = shotNum > 0
      if (!validRound && !validShot) continue
      if (match.index > last) out.push(node.slice(last, match.index))
      const target: StageRefTarget = validRound
        ? { kind: 'round', id: roundId, label: C.agent.markdown.stageRound(roundId) }
        : { kind: 'shot', n: shotNum, label: C.agent.markdown.stageShot(shotNum) }
      out.push(
        <button
          key={`ref-${keySeq++}`}
          type="button"
          className="agent-stage-chip"
          onClick={() => onStageRef(target)}
        >
          {full}
        </button>,
      )
      last = match.index + full.length
    }
    if (last === 0) return node
    if (last < node.length) out.push(node.slice(last))
    return out
  }
  if (Array.isArray(node)) {
    return node.map((child, idx) => <Fragment key={idx}>{renderStageChips(child, onStageRef, knownRoundIds)}</Fragment>)
  }
  if (isValidElement<{ children?: ReactNode }>(node)) {
    const tag = (node as ReactElement).type
    if (tag === 'code' || tag === 'pre' || tag === 'a' || tag === 'button') return node
    if (node.props.children === undefined) return node
    return cloneElement(node, undefined, renderStageChips(node.props.children, onStageRef, knownRoundIds))
  }
  return node
}

const BR_HTML_RE = /^<br\s*\/?>$/i
const SEPARATOR_CELL_RE = /^:?\s*-{1,}\s*:?$/

function countCharRun(text: string, from: number, ch: string): number {
  let n = 0
  while (from + n < text.length && text[from + n] === ch) n++
  return n
}

function hasClosingTicks(text: string, from: number, tickLen: number): boolean {
  for (let i = from; i < text.length; i++) {
    if (text[i] === '`') {
      const len = countCharRun(text, i, '`')
      if (len === tickLen) return true
      i += len - 1
    }
  }
  return false
}

function splitQuotePrefix(line: string): { prefix: string; body: string } {
  const match = /^(\s*(?:>\s?)+)/.exec(line)
  return match ? { prefix: match[1], body: line.slice(match[1].length) } : { prefix: '', body: line }
}

function parseFenceOpen(body: string): { ch: '`' | '~'; len: number } | null {
  const match = /^\s{0,3}(`{3,}|~{3,})(.*)$/.exec(body)
  if (!match) return null
  const fence = match[1]
  const ch = fence[0] as '`' | '~'
  // CommonMark: backtick info strings cannot contain backticks (prevents inline ```foo``` false positives).
  if (ch === '`' && match[2].includes('`')) return null
  return { ch, len: fence.length }
}

function isFenceClose(body: string, fence: { ch: '`' | '~'; len: number }): boolean {
  const trimmed = body.trim()
  if (trimmed.length < fence.len) return false
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] !== fence.ch) return false
  }
  return true
}

function escapePipesInCodeSpans(row: string): string {
  let out = ''
  let codeTicks = 0
  for (let i = 0; i < row.length; i++) {
    const ch = row[i]
    if (ch === '`') {
      const len = countCharRun(row, i, '`')
      out += row.slice(i, i + len)
      if (codeTicks === 0) {
        if (hasClosingTicks(row, i + len, len)) codeTicks = len
      } else if (len === codeTicks) {
        codeTicks = 0
      }
      i += len - 1
    } else if (ch === '|' && codeTicks > 0) {
      let slashes = 0
      for (let k = i - 1; k >= 0 && row[k] === '\\'; k--) slashes++
      out += slashes % 2 === 1 ? '|' : '\\|'
    } else {
      out += ch
    }
  }
  return out
}

function countTableRowCells(row: string): number {
  let core = row.trim()
  if (!core.includes('|')) return 0
  if (core.startsWith('|')) core = core.slice(1)
  if (core.endsWith('|')) {
    let slashes = 0
    for (let i = core.length - 2; i >= 0 && core[i] === '\\'; i--) slashes++
    if (slashes % 2 === 0) core = core.slice(0, -1)
  }
  let count = 1
  let codeTicks = 0
  for (let i = 0; i < core.length; i++) {
    const ch = core[i]
    if (ch === '\\' && (core[i + 1] === '|' || core[i + 1] === '\\')) {
      i++
    } else if (ch === '`') {
      const len = countCharRun(core, i, '`')
      if (codeTicks === 0) {
        if (hasClosingTicks(core, i + len, len)) codeTicks = len
      } else if (len === codeTicks) {
        codeTicks = 0
      }
      i += len - 1
    } else if (ch === '|' && codeTicks === 0) {
      count++
    }
  }
  return count
}

function normalizeSeparatorRow(row: string, expectedCols: number): string | null {
  if (expectedCols <= 0 || !row.includes('-')) return null
  if (!row.includes('|') && expectedCols > 1) return null
  let core = row.trim()
  const leadPipe = core.startsWith('|')
  const trailPipe = core.endsWith('|')
  if (leadPipe) core = core.slice(1)
  if (trailPipe) core = core.slice(0, -1)
  const rawCells = core.split('|').map(cell => cell.trim())
  if (rawCells.length !== expectedCols) return null
  const normalized: string[] = []
  for (const cell of rawCells) {
    if (!SEPARATOR_CELL_RE.test(cell)) return null
    normalized.push(cell.replace(/\s+/g, ''))
  }
  return `${leadPipe ? '| ' : ''}${normalized.join(' | ')}${trailPipe ? ' |' : ''}`
}

/**
 * Normalize common LLM GFM table quirks before remark-gfm parses:
 * - Spaced alignment delimiters like `| : --- : |` -> `| :---: |`
 * - Unescaped `|` inside backtick inline code spans in table cells (`mode | opt` -> `mode \| opt`)
 * Preserves fenced code blocks and blockquoted tables untouched.
 */
export function preprocessMarkdownTables(source: string): string {
  if (!source || !source.includes('|')) return source
  const lines = source.split('\n')
  const out = [...lines]
  let fence: { ch: '`' | '~'; len: number; quoteDepth: number } | null = null

  for (let i = 0; i < lines.length; i++) {
    const { prefix, body } = splitQuotePrefix(lines[i])
    const quoteDepth = (prefix.match(/>/g) ?? []).length
    if (fence) {
      if (quoteDepth === fence.quoteDepth && isFenceClose(body, fence)) {
        fence = null
      }
      continue
    }
    const opened = parseFenceOpen(body)
    if (opened) {
      fence = { ...opened, quoteDepth }
      continue
    }
    if (i + 1 >= lines.length || !body.includes('|')) continue
    const next = splitQuotePrefix(lines[i + 1])
    const nextQuoteDepth = (next.prefix.match(/>/g) ?? []).length
    if (nextQuoteDepth !== quoteDepth) continue
    const cols = countTableRowCells(body)
    const normalizedSep = normalizeSeparatorRow(next.body, cols)
    if (!normalizedSep) continue

    out[i] = prefix + escapePipesInCodeSpans(body)
    out[i + 1] = next.prefix + normalizedSep
    let j = i + 2
    while (j < lines.length) {
      const row = splitQuotePrefix(lines[j])
      const rowQuoteDepth = (row.prefix.match(/>/g) ?? []).length
      if (rowQuoteDepth !== quoteDepth || !row.body.trim() || !row.body.includes('|') || parseFenceOpen(row.body)) {
        break
      }
      out[j] = row.prefix + escapePipesInCodeSpans(row.body)
      j++
    }
    i = j - 1
  }
  return out.join('\n')
}

interface MdastNode {
  type: string
  value?: string
  children?: MdastNode[]
  data?: { hName?: string; hProperties?: Record<string, unknown> }
}

function walkMdast(node: MdastNode): void {
  if (!node.children) return
  if (node.type === 'table') {
    const firstRow = node.children.find(child => child.type === 'tableRow')
    const cols = firstRow?.children?.length ?? 0
    if (cols > 0) {
      node.data ??= {}
      node.data.hProperties = { ...(node.data.hProperties ?? {}), 'data-cols': String(cols) }
    }
  }
  for (let i = 0; i < node.children.length; i++) {
    const child = node.children[i]
    if (child.type === 'html' && typeof child.value === 'string' && BR_HTML_RE.test(child.value.trim())) {
      node.children[i] = { type: 'safeBr', data: { hName: 'br' } }
      continue
    }
    walkMdast(child)
  }
}

function remarkSafeTableAndBr() {
  return (tree: MdastNode) => {
    walkMdast(tree)
  }
}

const REMARK_PLUGINS = [remarkGfm, remarkSafeTableAndBr]

export const ChatMarkdown = memo(function ChatMarkdown({
  text,
  onStageRef,
  knownRoundIds,
}: {
  text: string
  onStageRef?: (target: StageRefTarget) => void
  knownRoundIds?: ReadonlySet<string>
}) {
  const preparedText = useMemo(() => preprocessMarkdownTables(text ?? ''), [text])
  const components = useMemo<Components>(() => {
    const wrapChips = (children: ReactNode) =>
      onStageRef ? renderStageChips(children, onStageRef, knownRoundIds) : children
    return {
      a: ({ href, children }) => href
        ? <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>
        : <>{children}</>,
      img: ({ src, alt }) => {
        const safeSrc = typeof src === 'string' ? safeStudioMediaUrl(src) : undefined
        return safeSrc
          ? <img className="agent-md-img" loading="lazy" src={safeSrc} alt={alt || ''} />
          : <>{alt}</>
      },
      pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
      table: ({ children, ...props }) => {
        const dataCols = (props as Record<string, unknown>)['data-cols']
        return (
          <TableWrap>
            <table data-cols={typeof dataCols === 'string' ? dataCols : undefined}>{children}</table>
          </TableWrap>
        )
      },
      p: ({ children }) => <p>{wrapChips(children)}</p>,
      li: ({ children, ...rest }) => <li {...rest}>{wrapChips(children)}</li>,
      td: ({ children, style }) => <td style={style}><div className="agent-table-cell">{wrapChips(children)}</div></td>,
      th: ({ children, style }) => <th style={style}><div className="agent-table-cell">{children}</div></th>,
    }
  }, [knownRoundIds, onStageRef])

  return (
    <div className="agent-markdown">
      <Markdown skipHtml remarkPlugins={REMARK_PLUGINS} urlTransform={safeMarkdownUrl} components={components}>
        {preparedText}
      </Markdown>
    </div>
  )
})
