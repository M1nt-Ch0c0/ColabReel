import { adjacentRound, galleryResults } from './gallery'
// 作品库相关弹层：清理、回收站、灯箱、A/B 对比、挑选参考图。
import { motion, useIsPresent, useReducedMotion } from 'motion/react'
import { ChevronLeft, ChevronRight, Download, Film, GitCompare, ImagePlus, RotateCcw, Star, Trash2, Wind, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError, media } from '../../api/client'
import type { CleanupBody, CleanupResult, Round, TrashResponse } from '../../api/types'
import { ago, cx, fmtBytes, now, rid } from '../../lib/util'
import { useStore } from '../../store/store'
import { fade, instant, springSmall } from '../../ui/motion'
import { flushActiveNumericInput, NumericInput } from '../../ui/NumericInput'
import { Drawer, Modal, Scrim, Toggle, useConfirm } from '../../ui/Overlay'
import { ProgressiveImage } from '../../ui/ProgressiveImage'
import { Library } from './Library'

const TRASH_BATCH_SIZE = 2000

export function LibrarySheet() {
  const close = useStore(s => s.closeSheet)
  return <Drawer title="作品库" onClose={close}><Library inSheet /></Drawer>
}

export function CleanupSheet() {
  const close = useStore(s => s.closeSheet)
  const rounds = useStore(s => s.rounds)
  const toast = useStore(s => s.toast)
  const load = useStore(s => s.loadRounds)
  const ask = useConfirm(s => s.ask)
  const [daysOn, setDaysOn] = useState(true); const [days, setDays] = useState(30)
  const [keepOn, setKeepOn] = useState(false); const [keep, setKeep] = useState(50)
  const [mbOn, setMbOn] = useState(false); const [mb, setMb] = useState(2048)
  const [kind, setKind] = useState<'' | 'image' | 'video'>('')
  const [starred, setStarred] = useState(false); const [perm, setPerm] = useState(false)
  const [preview, setPreview] = useState<{ key: string; result?: CleanupResult; error?: string } | null>(null)
  const [revision, refresh] = useState(0)
  const [busy, setBusy] = useState(false)
  const inFlight = useRef(false)
  const body = { older_than_days: daysOn ? days : null, keep_latest: keepOn ? keep : null, max_mb: mbOn ? mb : null, kind, include_starred: starred, permanent: perm }
  const serialized = JSON.stringify(body)
  const key = revision + ':' + serialized
  const plan = preview?.key === key ? preview.result : undefined
  const err = !daysOn && !keepOn && !mbOn ? '至少勾选一个条件' : preview?.key === key ? preview.error : undefined
  useEffect(() => {
    const filters: CleanupBody = JSON.parse(serialized)
    if (filters.older_than_days == null && filters.keep_latest == null && filters.max_mb == null) return
    let active = true
    const t = setTimeout(() => api.cleanup({ ...filters, dry_run: true })
      .then(result => { if (active) setPreview({ key, result }) })
      .catch(e => { if (active) setPreview({ key, error: e instanceof Error ? e.message : '预览失败' }) }), 250)
    return () => { active = false; clearTimeout(t) }
  }, [key, serialized])
  const go = async () => {
    flushActiveNumericInput()
    if (!plan?.count || inFlight.current) return
    inFlight.current = true
    setBusy(true)
    const expected_ids = [...plan.matched]
    try {
      if (body.permanent && !(await ask({ title: `永久删除 ${expected_ids.length} 个作品？`, body: '文件会立刻删除，无法恢复。', ok: '永久删除', danger: true }))) return
      const r = await api.cleanup({ ...body, expected_ids, dry_run: false })
      close(); await load()
      toast(`已清理 ${(r.deleted || []).length} 个，释放 ${fmtBytes(r.bytes)}`, 'ok', body.permanent ? undefined : {
        label: '撤销',
        fn: async () => {
          const deleted = r.deleted || []
          if (!deleted.length) return
          let restoredCount = 0
          let restoredAny = false
          try {
            for (let i = 0; i < deleted.length; i += TRASH_BATCH_SIZE) {
              const res = await api.restore(deleted.slice(i, i + TRASH_BATCH_SIZE))
              restoredCount += res.restored.length
              restoredAny = true
            }
            await load()
          } catch (restoreErr) {
            if (restoredAny) await load()
            const msg = restoreErr instanceof Error ? restoreErr.message : '恢复失败'
            useStore.getState().toast(restoredCount > 0 ? `已恢复 ${restoredCount} 个，其余恢复失败：${msg}` : msg, 'err')
          }
        },
      })
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) refresh(n => n + 1)
      toast(e instanceof Error ? e.message : '清理失败', 'err')
    } finally { inFlight.current = false; setBusy(false) }
  }
  return (
    <Modal title="清理旧作品" icon={<Wind size={16} />} onClose={close}
      foot={<><button className="btn" onClick={close}>取消</button><button className="btn solid-danger" disabled={busy || !plan?.count} onClick={() => void go()}><Trash2 size={14} />{plan?.count ? `删除 ${plan.count} 个` : '删除'}</button></>}>
      <label className="opt"><input type="checkbox" checked={daysOn} onChange={e => { setDaysOn(e.target.checked); setMbOn(false); refresh(n => n + 1) }} />删除 <NumericInput className="inl" min={0} step={1} value={days} preserveOnEmpty onValidChange={v => { setDays(v); refresh(n => n + 1) }} onCommit={v => { if (v !== undefined) { setDays(v); refresh(n => n + 1) } }} /> 天前生成的作品</label>
      <label className="opt"><input type="checkbox" checked={keepOn} onChange={e => { setKeepOn(e.target.checked); setMbOn(false); refresh(n => n + 1) }} />只保留最近 <NumericInput className="inl" integer min={0} value={keep} preserveOnEmpty onValidChange={v => { setKeep(v); refresh(n => n + 1) }} onCommit={v => { if (v !== undefined) { setKeep(v); refresh(n => n + 1) } }} /> 个</label>
      <label className="opt"><input type="checkbox" checked={mbOn} onChange={e => { setMbOn(e.target.checked); if (e.target.checked) { setDaysOn(false); setKeepOn(false) } refresh(n => n + 1) }} />总占用压到 <NumericInput className="inl" min={0} step={10} value={mb} preserveOnEmpty onValidChange={v => { setMb(v); refresh(n => n + 1) }} onCommit={v => { if (v !== undefined) { setMb(v); refresh(n => n + 1) } }} /> MB 以内</label>
      <div className="row wrap">
        <select value={kind} onChange={e => { setKind(e.target.value as typeof kind); refresh(n => n + 1) }} style={{ width: 'auto' }}><option value="">图片和视频</option><option value="image">只清理图片</option><option value="video">只清理视频</option></select>
        <Toggle on={starred} onChange={v => { setStarred(v); refresh(n => n + 1) }}>包括收藏的</Toggle>
        <Toggle on={perm} onChange={v => { setPerm(v); refresh(n => n + 1) }}>跳过回收站</Toggle>
      </div>
      <div className="preview-box">
        {err ? <span className="dim">{err}</span> : !plan ? <span className="spinner" /> : plan.count ? (
          <>
            <span>将{perm ? <b className="bad-text">永久删除</b> : '移入回收站'} <b>{plan.count}</b> 个作品，释放 <b>{fmtBytes(plan.bytes)}</b>{starred ? '' : '，收藏的不动'}。</span>
            <div className="mini">{plan.matched.slice(0, 14).map(id => { const r = rounds.find(x => x.id === id); return r ? <img key={id} src={media.thumb(r)} alt={rid(id)} /> : null })}{plan.count > 14 && <span className="mini-more">+{plan.count - 14}</span>}</div>
          </>
        ) : <span className="dim">没有符合条件的作品</span>}
      </div>
      {perm && <div className="warnbox">跳过回收站的删除无法恢复。</div>}
    </Modal>
  )
}

export function TrashSheet() {
  const close = useStore(s => s.closeSheet)
  const toast = useStore(s => s.toast)
  const load = useStore(s => s.loadRounds)
  const ask = useConfirm(s => s.ask)
  const [data, setData] = useState<TrashResponse | null>(null)
  const [sel, setSel] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const inFlight = useRef(false)
  const reload = useCallback(() => {
    void api.trash().then(setData).catch(e => toast(e instanceof Error ? e.message : '读取回收站失败', 'err'))
  }, [toast])
  useEffect(() => { reload() }, [reload])
  const restore = async (ids: string[]) => {
    const snapshot = [...ids]
    if (!snapshot.length || busy || inFlight.current) return
    inFlight.current = true
    setBusy(true)
    let restoredCount = 0
    const completedIds = new Set<string>()
    try {
      for (let i = 0; i < snapshot.length; i += TRASH_BATCH_SIZE) {
        const batch = snapshot.slice(i, i + TRASH_BATCH_SIZE)
        const r = await api.restore(batch)
        restoredCount += r.restored.length
        for (const id of batch) completedIds.add(id)
        for (const id of r.restored) completedIds.add(id)
      }
      toast(`已恢复 ${restoredCount} 个`, 'ok')
      setSel(prev => prev.filter(id => !completedIds.has(id)))
      reload()
      await load()
    } catch (e) {
      if (completedIds.size) {
        setSel(prev => prev.filter(id => !completedIds.has(id)))
        reload()
        await load()
      }
      const msg = e instanceof Error ? e.message : '恢复失败'
      toast(restoredCount > 0 ? `已恢复 ${restoredCount} 个，其余恢复失败：${msg}` : msg, 'err')
    }
    finally { inFlight.current = false; setBusy(false) }
  }
  const purge = async (ids: string[]) => {
    const snapshot = [...ids]
    if (busy || inFlight.current || !snapshot.length) return
    if (!(await ask({ title: `彻底删除 ${snapshot.length} 个作品？`, body: '删除后无法恢复。', ok: '彻底删除', danger: true }))) return
    if (inFlight.current) return
    inFlight.current = true
    setBusy(true)
    let bytes = 0
    const completedIds = new Set<string>()
    try {
      for (let i = 0; i < snapshot.length; i += TRASH_BATCH_SIZE) {
        const batch = snapshot.slice(i, i + TRASH_BATCH_SIZE)
        const r = await api.purge({ ids: batch })
        bytes += r.bytes
        for (const id of batch) completedIds.add(id)
      }
      toast(`已彻底删除，释放 ${fmtBytes(bytes)}`, 'ok')
      setSel(prev => prev.filter(id => !completedIds.has(id)))
      reload()
    } catch (e) {
      if (completedIds.size) {
        setSel(prev => prev.filter(id => !completedIds.has(id)))
        reload()
      }
      toast(e instanceof Error ? e.message : '清除失败', 'err')
    }
    finally { inFlight.current = false; setBusy(false) }
  }
  const items = data?.items || []
  return (
    <Modal title="回收站" icon={<Trash2 size={16} />} onClose={close} wide
      foot={<>
        <span className="dim grow">{data ? `${data.count} 个 · ${fmtBytes(data.bytes)} · 保留 ${data.retention_days} 天` : ''}</span>
        <button className="btn" disabled={busy || !sel.length} onClick={() => void restore(sel)}><RotateCcw size={14} />恢复所选</button>
        <button className="btn danger" disabled={busy || !sel.length} onClick={() => void purge(sel)}>彻底删除所选</button>
        <button className="btn solid-danger" disabled={busy || !items.length} onClick={() => void purge(items.map(i => i.id))}>清空回收站</button>
      </>}>
      {!items.length ? <div className="empty"><Trash2 size={20} /><b>回收站是空的</b><span>删除的作品会在这里保留 7 天。</span></div> : (
        <>
          <div className="row"><button className="btn sm ghost" disabled={busy} onClick={() => setSel(sel.length === items.length ? [] : items.map(i => i.id))}>{sel.length === items.length ? '取消全选' : '全选'}</button></div>
          <div className="trash-grid">
            {items.map(r => (
              <button key={r.id} disabled={busy} className={cx('trash-tile', sel.includes(r.id) && 'sel')} onClick={() => setSel(s => s.includes(r.id) ? s.filter(x => x !== r.id) : [...s, r.id])}>
                <img src={media.trashThumb(r)} alt="" />
                <span className="tile-id">{rid(r.id)}</span>
                <span className="trash-meta">{r.purge_at ? `${Math.max(0, Math.ceil((r.purge_at - now()) / 86400))} 天后清除` : ''}</span>
                <span className={cx('tile-check', sel.includes(r.id) && 'on')} />
              </button>
            ))}
          </div>
        </>
      )}
    </Modal>
  )
}

interface LightboxAssetItem {
  src: string
  thumb?: string
  title?: string
  download?: string
}

export function Lightbox() {
  const reduce = useReducedMotion()
  const present = useIsPresent()
  const args = useStore(s => s.sheetArgs)
  const close = useStore(s => s.closeSheet)
  const rounds = useStore(s => s.rounds)
  const roundsRev = useStore(s => s.roundsRev)
  const setViewing = useStore(s => s.setViewing)
  const filter = useStore(s => s.galleryFilter)

  const assetItems = useMemo(
    () => (Array.isArray(args.items) ? (args.items as LightboxAssetItem[]).filter(it => !!it?.src) : null),
    [args.items],
  )
  const isAssetMode = !!(assetItems && assetItems.length > 0)
  const scopedIds = useMemo(
    () => (Array.isArray(args.ids) ? (args.ids as unknown[]).filter((x): x is string => typeof x === 'string') : null),
    [args.ids],
  )

  const [id, setId] = useState(String(args.id || ''))
  const [assetIdx, setAssetIdx] = useState(() => {
    const len = Array.isArray(args.items) ? args.items.length : 0
    return len > 0 ? Math.max(0, Math.min(Number(args.index) || 0, len - 1)) : 0
  })
  const dialogRef = useRef<HTMLDivElement>(null)

  const results = useMemo(() => {
    if (scopedIds && scopedIds.length > 0) {
      return scopedIds.map(sid => rounds.find(x => x.id === sid)).filter((x): x is Round => !!x)
    }
    return galleryResults(rounds, filter)
  }, [scopedIds, rounds, filter])
  const r = useMemo(() => (isAssetMode ? undefined : rounds.find(x => x.id === id)), [isAssetMode, rounds, id])
  const activeAsset = isAssetMode ? assetItems![Math.min(assetIdx, assetItems!.length - 1)] : undefined

  const go = useCallback((d: number) => {
    if (isAssetMode && assetItems) {
      if (assetItems.length <= 1) return
      setAssetIdx(i => (i + d + assetItems.length) % assetItems.length)
      return
    }
    const next = adjacentRound(results, id, d)
    if (next) {
      setId(next.id)
      if (!scopedIds) setViewing(next.id)
    }
  }, [isAssetMode, assetItems, results, id, scopedIds, setViewing])

  useEffect(() => {
    if (!isAssetMode && roundsRev >= 0 && !r) {
      close()
    }
  }, [isAssetMode, roundsRev, r, close])

  useEffect(() => {
    if (!present || (!r && !activeAsset)) return
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing || e.keyCode === 229 || e.metaKey || e.ctrlKey || e.altKey) return
      if (useConfirm.getState().open) return
      if (e.target instanceof HTMLVideoElement) return
      if (e.target instanceof Element && e.target.closest('input, textarea, select, [contenteditable]')) return
      if (e.key === 'ArrowLeft') { e.preventDefault(); go(-1) }
      else if (e.key === 'ArrowRight') { e.preventDefault(); go(1) }
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [present, r, activeAsset, go])

  if (!r && !activeAsset) return null
  const hasNav = isAssetMode ? (assetItems!.length > 1) : results.some(item => item.id !== id)
  const label = activeAsset ? `全屏预览 ${activeAsset.title || '参考图'}` : `全屏预览 ${rid(r!.id)}`
  return (
    <Scrim onClose={close} dialogRef={dialogRef} className="lightbox-scrim">
      <div ref={dialogRef} tabIndex={-1} className="lightbox" role="dialog" aria-modal="true" aria-label={label}>
        <motion.div
          className="lb-media"
          initial={reduce ? false : { opacity: 0, scale: 0.97 }}
          animate={{ opacity: 1, scale: 1 }}
          exit={reduce ? { opacity: 0 } : { opacity: 0, scale: 0.97 }}
          transition={reduce ? instant : { ...springSmall, opacity: fade }}
        >
          {activeAsset ? (
            <ProgressiveImage src={activeAsset.src} thumbSrc={activeAsset.thumb} alt={activeAsset.title || ''} />
          ) : r!.kind === 'video' ? (
            <video
              key={r!.id}
              src={media.round(r!.id, r!.mtime)}
              controls
              autoPlay
              loop
              playsInline
              poster={r!.has_thumb ? media.thumb(r!) : undefined}
            />
          ) : (
            <ProgressiveImage
              src={media.round(r!.id, r!.mtime)}
              thumbSrc={r!.has_thumb ? media.thumb(r!) : undefined}
              alt=""
              width={r!.width}
              height={r!.height}
            />
          )}
        </motion.div>
        <div className="lb-bar glass">
          {activeAsset ? (
            <>
              <b className="lb-title">{activeAsset.title || '参考图'}</b>
              {assetItems!.length > 1 && <span className="dim tabular">{assetIdx + 1}/{assetItems!.length}</span>}
              <span className="grow" />
              <a className="iconbtn" href={activeAsset.download || activeAsset.src} download aria-label="下载"><Download size={16} /></a>
            </>
          ) : (
            <>
              <b>{rid(r!.id)}</b><span className="dim">{r!.width}×{r!.height} · {ago(r!.created_at)}</span>
              <span className="grow" />
              <a className="iconbtn" href={media.download(r!.id)} download aria-label="下载"><Download size={16} /></a>
            </>
          )}
          <button className="iconbtn" data-autofocus="" onClick={close} aria-label="关闭"><X size={16} /></button>
        </div>
        {hasNav && <>
          <button className="vnav l" onClick={() => go(-1)} aria-label="上一张"><ChevronLeft size={22} /></button>
          <button className="vnav r" onClick={() => go(1)} aria-label="下一张"><ChevronRight size={22} /></button>
        </>}
      </div>
    </Scrim>
  )
}

export function CompareSheet() {
  const args = useStore(s => s.sheetArgs)
  const close = useStore(s => s.closeSheet)
  const rounds = useStore(s => s.rounds)
  const imgs = rounds.filter(r => r.kind === 'image')
  const [a, setA] = useState(String(args.a || args.id || imgs[0]?.id || ''))
  const [b, setB] = useState(String(args.b || imgs.find(r => r.id !== a)?.id || ''))
  const [pos, setPos] = useState(50)
  const box = useRef<HTMLDivElement>(null)
  const ra = imgs.find(r => r.id === a), rb = imgs.find(r => r.id === b)
  const move = (x: number) => { const el = box.current; if (!el) return; const rc = el.getBoundingClientRect(); setPos(Math.max(0, Math.min(100, (x - rc.left) / rc.width * 100))) }
  return (
    <Modal title="A / B 对比" icon={<GitCompare size={16} />} onClose={close} wide>
      <div className="g2">
        <select aria-label="对比图 A" value={a} onChange={e => setA(e.target.value)}>{imgs.map(r => <option key={r.id} value={r.id}>A · {rid(r.id)} {r.prompt.slice(0, 24)}</option>)}</select>
        <select aria-label="对比图 B" value={b} onChange={e => setB(e.target.value)}>{imgs.map(r => <option key={r.id} value={r.id}>B · {rid(r.id)} {r.prompt.slice(0, 24)}</option>)}</select>
      </div>
      {ra && rb ? (
        <div ref={box} className="compare" role="slider" tabIndex={0}
          aria-label="对比分隔线" aria-valuenow={Math.round(pos)} aria-valuemin={0} aria-valuemax={100}
          onKeyDown={e => {
            const values: Record<string, number> = { ArrowLeft: pos - 5, ArrowRight: pos + 5, Home: 0, End: 100 }
            if (!Object.hasOwn(values, e.key)) return
            e.preventDefault()
            setPos(Math.min(100, Math.max(0, values[e.key])))
          }}
          style={{ aspectRatio: `${ra.width || 1}/${ra.height || 1}` }}
          onPointerDown={e => { (e.target as HTMLElement).setPointerCapture(e.pointerId); move(e.clientX) }}
          onPointerMove={e => { if (e.buttons) move(e.clientX) }}>
          <img src={media.round(rb.id, rb.mtime)} alt="B" draggable={false} />
          <img src={media.round(ra.id, ra.mtime)} alt="A" draggable={false} style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }} />
          <span className="cmp-line" style={{ left: `${pos}%` }}><i /></span>
          <span className="cmp-tag l">A</span><span className="cmp-tag r">B</span>
        </div>
      ) : <div className="empty"><b>至少需要两张图片</b></div>}
      <p className="help">拖动分隔线或用左右方向键查看细节。</p>
    </Modal>
  )
}

export function PickerSheet() {
  const args = useStore(s => s.sheetArgs)
  const close = useStore(s => s.closeSheet)
  const rounds = useStore(s => s.rounds)
  const toast = useStore(s => s.toast)
  const patch = useStore(s => s.patchDraft)
  const onPick = args.onPick as ((r: Round) => void) | undefined
  const videos = args.slot === 'video'
  const character = args.slot === 'first' && args.character === true
  const items = useMemo(() => rounds.filter(r => r.kind === (videos ? 'video' : 'image')), [rounds, videos])
  const setVideoRef = useStore(s => s.setVideoRef)
  const videoRefBusy = useStore(s => s.videoRefBusy)
  const [busy, setBusy] = useState(false)
  const pick = async (r: Round) => {
    if (busy) return
    if (onPick) { close(); onPick(r); return }
    if (videos) { if (await setVideoRef(r.id)) close(); return }
    setBusy(true)
    try {
      const slot = (args.slot as 'first' | 'last') || 'first'
      const st0 = useStore.getState().status
      const keyframe = slot === 'first' && args.keyframe === true
      const res = await api.useRound(r.id, slot, slot === 'first' && !keyframe && !character && !!st0?.references.items.length)
      const st = useStore.getState().status; if (st) useStore.setState({ status: { ...st, references: res.references } })
      if (slot === 'first' && useStore.getState().workspace === 'image') patch({ useRef: true, chain: false })
      if (keyframe) patch({ useFirstFrame: true })
      toast(`已将 ${rid(r.id)} 设为${slot === 'last' ? '尾帧' : keyframe ? '首帧' : character ? '人设图' : '参考图'}`, 'ok'); close()
    } catch (e) { toast(e instanceof Error ? e.message : '设置失败', 'err') }
    finally { setBusy(false) }
  }
  return (
    <Modal title={videos ? '从作品库选视频' : character ? '从作品库选人设图' : '从作品库挑选'} icon={videos ? <Film size={16} /> : <ImagePlus size={16} />} onClose={close} wide>
      {!items.length ? <div className="empty"><b>{videos ? '作品库里还没有视频' : '作品库里还没有图片'}</b></div> : (
        <div className="trash-grid">
          {items.map(r => (
            <button key={r.id} className="trash-tile" disabled={busy || (videos && videoRefBusy)} onClick={() => void pick(r)} title={r.prompt}>
              {videos && !r.has_thumb ? <Film size={24} /> : <img src={media.thumb(r)} alt="" />}<span className="tile-id">{rid(r.id)}</span>
              {r.starred && <span className="tile-star"><Star size={11} fill="currentColor" /></span>}
            </button>
          ))}
        </div>
      )}
    </Modal>
  )
}
