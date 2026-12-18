import { CircleAlert, Film, ImageIcon, ImagePlus, RefreshCw, RotateCcw } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useEffect, useId, useState } from 'react'
import { api, ApiError } from '../../api/client'
import type { Operation, OperationItem } from '../../api/types'
import { grabOptions, isGrabbing, needsGpuGrab, useStore } from '../../store/store'
import { expand, fade, instant, quick, spring, springSmall } from '../../ui/motion'
import { AGENT_COPY as C, errorCopy, framesLabel, sizeLabel } from './agentCopy'

const copy = C.operation
const tones: Record<Operation['state'], string> = {
  awaiting_approval: 'run',
  queued: '',
  running: 'run',
  partial: 'warn',
  done: 'ok',
  failed: 'bad',
  canceled: '',
  unknown: '',
}

export const operationActive = (state: Operation['state']) => state === 'queued' || state === 'running'
export const operationReconciling = (op: Operation) => op.state === 'unknown' || op.items.some(item => item.state === 'unknown')
export const operationNeedsAttention = (op: Operation) =>
  op.state === 'awaiting_approval' || operationActive(op.state) || operationReconciling(op)

export function OperationCard({ operation, update, disabled, animateEntry = true, reconciling = true, onRefresh }: {
  operation: Operation
  update: (op: Operation) => void
  disabled?: boolean
  animateEntry?: boolean
  reconciling?: boolean
  onRefresh?: () => void
}) {
  const reduce = useReducedMotion()
  const { operation_id: id, state, kind, done, total, items } = operation
  const titleId = useId()
  const [busy, setBusy] = useState<'approve' | 'cancel' | 'retry' | string>()
  const [width, setWidth] = useState<number>()
  const [computeBlocked, setComputeBlocked] = useState(false)
  const [seenFailed, setSeenFailed] = useState<Readonly<Record<string, OperationItem>>>({})

  const authed = useStore(s => s.status?.colab.authed)
  const grabbing = useStore(s => isGrabbing(s.status))
  const prestart = useStore(needsGpuGrab)
  const waitingForGpu = useStore(s =>
    s.status?.queue.some(job => job.stage === 'waiting_for_gpu' && items.some(item => item.job_id === job.id)) ?? false,
  )
  const confirmLabel = prestart ? (grabbing ? copy.prestart : copy.prestartGrab) : copy.confirm
  const needsCompute = state === 'awaiting_approval' && (authed === false || operation.needs_compute || (computeBlocked && authed !== true))

  useEffect(() => {
    if (computeBlocked && authed === true && !operation.needs_compute) setComputeBlocked(false)
  }, [computeBlocked, authed, operation.needs_compute])

  useEffect(() => {
    setSeenFailed(prev => {
      let next: Record<string, OperationItem> | null = null
      for (const item of items) {
        if (item.state === 'failed') {
          if (prev[item.item_key] !== item) {
            next ??= { ...prev }
            next[item.item_key] = item
          }
        } else if (item.state !== 'queued' && item.state !== 'running') {
          if (Object.hasOwn(prev, item.item_key)) {
            next ??= { ...prev }
            delete next[item.item_key]
          }
        }
      }
      return next ?? prev
    })
  }, [items])

  const locked = disabled || !!busy
  const hasResults = operation.results.length > 0
  const media = hasResults ? operation.results : operation.references
  const failures = items.filter(item => item.state === 'failed')
  const visibleFailures = items.filter(item => item.state === 'failed' || Object.hasOwn(seenFailed, item.item_key))
  const hasUnknown = items.some(item => item.state === 'unknown')
  const canConfirm = state === 'awaiting_approval'
  const canRetryFailed = (state === 'failed' || state === 'partial' || state === 'unknown') && failures.length > 0
  const canRetryCanceled = (state === 'canceled' || state === 'partial') && items.some(item => item.state === 'canceled')
  const canRetry = canRetryFailed || canRetryCanceled
  const canView = (state === 'done' || state === 'partial') && hasResults
  // Respect max-2-button footer discipline even in `partial` + `unknown` edge cases.
  const canCancel = (state === 'awaiting_approval' || state === 'queued' || state === 'running' || hasUnknown)
    && !(canRetry && canView)
  const hasFooter = canCancel || canConfirm || canRetry || canView
  const cancelNote = (state === 'canceled' || canRetryCanceled) ? copy.cancelReason(operation.cancel_reason) : ''
  const Icon = kind === 'video' ? Film : ImageIcon

  async function act(action: 'approve' | 'cancel' | 'retry', item?: string) {
    if (locked) return
    const store = useStore.getState()
    const wait_for_gpu = (action !== 'cancel' && needsGpuGrab(store)) || undefined
    const grab = wait_for_gpu && !isGrabbing(store.status) ? grabOptions(store) : undefined
    if (grab && !grab.gpu_pool.length) {
      store.toast(C.toast.chooseCompute, 'err')
      store.openSheet('settings', { focus: 'compute' })
      return
    }
    setBusy(item ?? action)
    try {
      const compute = { grab, wait_for_gpu, held_only: true }
      const next = action === 'approve'
        ? await api.wf.approveOperation(id, compute)
        : action === 'cancel'
          ? await api.wf.cancelOperation(id)
          : await api.wf.retryOperation(id, item ? [item] : undefined, compute)
      update(next)
      if (action === 'approve' && operationActive(next.state)) store.toast(C.toast.queued, 'ok')
      if (action === 'approve') setComputeBlocked(false)
      void store.refresh()
    } catch (error) {
      const code = error instanceof ApiError ? error.code : undefined
      const reason = typeof (error instanceof ApiError ? error.details?.reason : undefined) === 'string'
        ? String((error as ApiError).details.reason)
        : undefined
      if (action === 'approve' && code === 'colab_unauthed') {
        setComputeBlocked(true)
        void store.refresh()
      } else {
        store.toast(errorCopy(code, reason).text, 'err')
      }
    } finally {
      setBusy(undefined)
    }
  }

  async function view(roundId?: string) {
    const store = useStore.getState()
    const targetId = roundId ?? operation.results[0]?.id
    if (!targetId) return
    await store.loadRounds()
    store.setViewing(targetId)
    store.openSheet('lightbox', { id: targetId })
  }

  async function useAsRef(roundId: string) {
    if (locked) return
    const store = useStore.getState()
    setBusy(`ref:${roundId}`)
    try {
      await api.useRound(roundId, kind === 'video' ? 'video' : 'first')
      store.toast(C.toast.refSet, 'ok')
      void store.refresh()
    } catch (error) {
      store.toast(errorCopy(error instanceof ApiError ? error.code : undefined).text, 'err')
    } finally {
      setBusy(undefined)
    }
  }

  return (
    <motion.article
      className="op-card"
      data-state={state}
      initial={reduce || !animateEntry ? false : { opacity: 0, y: 8, scale: .985 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={reduce ? instant : spring}
    >
      <header className="op-h">
        <Icon size={15} />
        <b id={titleId}>{copy.title[kind](total)}</b>
        <span className="grow" />
        <AnimatePresence mode="popLayout" initial={false}>
          <motion.span
            className={`tag ${tones[state]}`}
            key={state}
            initial={reduce ? false : { opacity: 0, y: 3 }}
            animate={{ opacity: 1, y: 0 }}
            exit={reduce ? { opacity: 0 } : { opacity: 0, y: -3 }}
            transition={reduce ? instant : quick}
          >
            {state === 'unknown' && reconciling && <span className="spinner" />}
            {state === 'queued' && waitingForGpu ? copy.waitingForGpu : copy.state[state]}
          </motion.span>
        </AnimatePresence>
        {hasUnknown && !reconciling && onRefresh && (
          <button className="iconbtn sm" aria-label={copy.refresh} disabled={locked} onClick={onRefresh}>
            <RefreshCw size={13} />
          </button>
        )}
      </header>
      <p className="op-meta">
        <span data-user-content="">{operation.model}</span>
        {' · '}
        {sizeLabel(operation.width, operation.height)}
        {operation.num_frames ? ` · ${framesLabel(operation.num_frames)}` : ''}
      </p>
      {cancelNote && <p className="op-cancel-note">{cancelNote}</p>}
      {media.length > 0 && (
        <div
          className={hasResults ? 'op-results' : 'proposal-refs'}
          aria-label={hasResults ? copy.view : C.proposal.refsAria(media.length)}
        >
          {media.slice(0, 4).map((ref, i) => (
            hasResults ? (
              <motion.div
                key={ref.id}
                className="op-result-tile"
                initial={reduce || !animateEntry ? false : { opacity: 0, scale: .96 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={reduce ? instant : { ...springSmall, delay: i * .04 }}
              >
                <button
                  type="button"
                  className="op-result-preview"
                  disabled={disabled}
                  aria-label={copy.previewResultAria(i + 1)}
                  onClick={() => void view(ref.id)}
                >
                  <img
                    loading="lazy"
                    src={ref.thumb}
                    alt={C.proposal.refAlt(ref.label || C.board.refs)}
                    data-user-content=""
                  />
                </button>
                <button
                  type="button"
                  className="iconbtn sm op-result-ref"
                  disabled={locked}
                  aria-label={copy.useAsRefAria(i + 1)}
                  onClick={() => void useAsRef(ref.id)}
                >
                  {busy === `ref:${ref.id}` ? <span className="spinner" /> : <ImagePlus size={12} />}
                </button>
              </motion.div>
            ) : (
              <motion.img
                key={ref.id}
                loading="lazy"
                src={ref.thumb}
                alt={C.proposal.refAlt(ref.label || C.board.refs)}
                data-user-content=""
                initial={false}
                animate={{ opacity: 1, scale: 1 }}
                transition={instant}
              />
            )
          ))}
          {media.length > 4 && <span>{C.proposal.moreRefs(media.length - 4)}</span>}
        </div>
      )}
      {(state === 'queued' || state === 'running' || state === 'partial') && (
        <div className="op-progress">
          <div
            className={`bar thin${state === 'queued' ? ' indet' : ''}`}
            role="progressbar"
            aria-labelledby={titleId}
            aria-valuemin={state === 'queued' ? undefined : 0}
            aria-valuemax={state === 'queued' ? undefined : total}
            aria-valuenow={state === 'queued' ? undefined : done}
            aria-valuetext={state === 'queued' ? (waitingForGpu ? copy.waitingForGpu : copy.state.queued) : copy.progress(done, total)}
          >
            <i style={state === 'queued' ? undefined : { width: `${(done / Math.max(1, total)) * 100}%` }} />
          </div>
          <span className="tabular">{copy.progress(done, total)}</span>
        </div>
      )}
      <ul className="op-items">
        <AnimatePresence initial={false}>
          {visibleFailures.slice(0, 3).map(item => {
            const cached = seenFailed[item.item_key]
            const code = item.error_code ?? cached?.error_code
            const label = errorCopy(code).text
            return (
              <motion.li
                key={item.item_key}
                layout={reduce ? false : 'position'}
                initial={false}
                exit={reduce ? { opacity: 0 } : { opacity: 0, height: 0, transition: expand }}
                transition={reduce ? instant : spring}
              >
                <div className="op-item">
                  <span>{copy.item(item.seq)}</span>
                  <AnimatePresence mode="wait" initial={false}>
                    <motion.span
                      className="op-item-error grow"
                      key={code ?? 'unknown'}
                      initial={reduce ? false : { opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      transition={reduce ? instant : quick}
                    >
                      {label}
                    </motion.span>
                  </AnimatePresence>
                  <button
                    className="iconbtn sm"
                    aria-label={copy.retryItem}
                    disabled={locked || item.state !== 'failed'}
                    onClick={() => void act('retry', item.item_key)}
                  >
                    {busy === item.item_key || item.state !== 'failed' ? <span className="spinner" /> : <RotateCcw size={14} />}
                  </button>
                </div>
              </motion.li>
            )
          })}
        </AnimatePresence>
        {visibleFailures.length > 3 && <li className="op-more">{copy.moreItems(visibleFailures.length - 3)}</li>}
      </ul>
      {needsCompute && (
        <div className="warnbox">
          <CircleAlert size={14} />
          <span className="grow">{copy.needsCompute}</span>
          <button className="btn sm" onClick={() => useStore.getState().openSheet('settings')}>{copy.connect}</button>
        </div>
      )}
      <AnimatePresence mode="wait" initial={false}>
        {hasFooter && (
          <motion.footer
            className="op-f"
            key={state}
            initial={reduce ? false : { opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={reduce ? { opacity: 0 } : { opacity: 0, y: -4, transition: quick }}
            transition={reduce ? instant : fade}
          >
            {canCancel && (
              <button className="btn sm ghost" disabled={locked} onClick={() => void act('cancel')}>
                {state === 'running' ? copy.stop : copy.cancel}
              </button>
            )}
            {canConfirm && (
              <button
                className="btn sm primary"
                disabled={locked || needsCompute}
                style={busy === 'approve' ? { minWidth: width } : undefined}
                onClick={event => {
                  setWidth(event.currentTarget.offsetWidth)
                  void act('approve')
                }}
              >
                <span className="proposal-spinner">{busy === 'approve' && <span className="spinner" />}</span>
                {confirmLabel}
              </button>
            )}
            {canRetry && (
              <button className="btn sm primary" disabled={locked} onClick={() => void act('retry')}>
                {busy === 'retry' && <span className="spinner" />}
                {canRetryFailed ? copy.retryFailed(failures.length) : copy.retryCanceled}
              </button>
            )}
            {canView && (
              <button className="btn sm" disabled={disabled} onClick={() => void view()}>
                {copy.view}
              </button>
            )}
          </motion.footer>
        )}
      </AnimatePresence>
    </motion.article>
  )
}
