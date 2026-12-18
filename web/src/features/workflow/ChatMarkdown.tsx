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

const REMARK_PLUGINS = [remarkGfm]

export const ChatMarkdown = memo(function ChatMarkdown({
  text,
  onStageRef,
  knownRoundIds,
}: {
  text: string
  onStageRef?: (target: StageRefTarget) => void
  knownRoundIds?: ReadonlySet<string>
}) {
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
      table: ({ children }) => <TableWrap><table>{children}</table></TableWrap>,
      p: ({ children }) => <p>{wrapChips(children)}</p>,
      li: ({ children, ...rest }) => <li {...rest}>{wrapChips(children)}</li>,
      td: ({ children, style }) => <td style={style}><div className="agent-table-cell">{wrapChips(children)}</div></td>,
      th: ({ children, style }) => <th style={style}><div className="agent-table-cell">{children}</div></th>,
    }
  }, [knownRoundIds, onStageRef])

  return (
    <div className="agent-markdown">
      <Markdown skipHtml remarkPlugins={REMARK_PLUGINS} urlTransform={safeMarkdownUrl} components={components}>
        {text ?? ''}
      </Markdown>
    </div>
  )
})
