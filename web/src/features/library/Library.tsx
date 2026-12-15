import { galleryResults } from './gallery'
import { ImportMedia } from './ImportMedia'
// 作品库：宽屏时常驻右侧，窄屏时作为抽屉打开。按日期分组，支持筛选、搜索、多选和拖拽到参考图。
import { motion } from 'motion/react'
import { CheckSquare, Film, Search, Sparkles, Star, Trash2, Wind, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { api, media } from '../../api/client'
import type { Round } from '../../api/types'
import { cx, dateLabel, fmtBytes, rid } from '../../lib/util'
import { useStore } from '../../store/store'
import { useConfirm } from '../../ui/Overlay'

const PAGE = 60

export function Library({ inSheet }: { inSheet?: boolean }) {
  const rounds = useStore(s => s.rounds)
  const filter = useStore(s => s.galleryFilter)
  const viewing = useStore(s => s.viewing)
  const setViewing = useStore(s => s.setViewing)
  const selecting = useStore(s => s.selecting)
  const selected = useStore(s => s.selected)
  const toggle = useStore(s => s.toggleSelect)
  const open = useStore(s => s.openSheet)
  const close = useStore(s => s.closeSheet)
  const [page, setPage] = useState(PAGE)
  const showRound = (id: string) => {
    setViewing(id)
    if (inSheet) close()
    else if (matchMedia('(max-width: 1180px)').matches) useStore.getState().setLibraryOpen(false)
    if (matchMedia('(max-width: 760px)').matches) requestAnimationFrame(() => document.querySelector('.stage')?.scrollIntoView())
  }
  const setFilter = (p: Partial<typeof filter>) => { useStore.setState({ galleryFilter: { ...filter, ...p } }); setPage(PAGE) }
  const items = useMemo(() => galleryResults(rounds, filter), [rounds, filter])
  const groups = useMemo(() => {
    const g: { label: string; items: Round[] }[] = []
    for (const r of items.slice(0, page)) {
      const l = dateLabel(r.created_at)
      if (g.length && g[g.length - 1].label === l) g[g.length - 1].items.push(r)
      else g.push({ label: l, items: [r] })
    }
    return g
  }, [items, page])
  const stats = { all: rounds.length, image: rounds.filter(r => r.kind === 'image').length, video: rounds.filter(r => r.kind === 'video').length, star: rounds.filter(r => r.starred).length }
  const bytes = rounds.reduce((a, r) => a + r.bytes, 0)

  const onTile = (r: Round, e: React.MouseEvent) => {
    if (selecting || e.metaKey || e.ctrlKey) { if (!selecting) useStore.setState({ selecting: true }); toggle(r.id); return }
    showRound(r.id)
  }

  return (
    <div className={cx('library', inSheet && 'in-sheet')}>
      <div className="lib-head">
        <h2>作品库</h2><span className="dim tabular">{fmtBytes(bytes)}</span>
        <span className="grow" />
        <button className={cx('iconbtn sm', selecting && 'on')} title="多选" aria-pressed={selecting} onClick={() => useStore.setState({ selecting: !selecting, selected: [] })}><CheckSquare size={15} /></button>
        <button className="iconbtn sm" title="清理旧作品" onClick={() => open('cleanup')}><Wind size={15} /></button>
        <button className="iconbtn sm" title="回收站" onClick={() => open('trash')}><Trash2 size={15} /></button>
        {!inSheet && <button className="iconbtn sm dock-close" aria-label="收起作品库" onClick={() => useStore.getState().setLibraryOpen(false)}><X size={15} /></button>}
      </div>
      <div className="lib-import-row">
        <div className="lib-search"><Search size={14} /><input type="search" aria-label="搜索作品" value={filter.q} placeholder="搜索提示词、模型或编号" onChange={e => setFilter({ q: e.target.value })} /></div>
        <ImportMedia inSheet={inSheet} />
      </div>
      <div className="chips lib-filters">
        <button className={cx('chip', !filter.kind && !filter.starred && 'on')} onClick={() => setFilter({ kind: '', starred: false })}>全部 {stats.all}</button>
        <button className={cx('chip', filter.kind === 'image' && 'on')} onClick={() => setFilter({ kind: 'image', starred: false })}>图片 {stats.image}</button>
        <button className={cx('chip', filter.kind === 'video' && 'on')} onClick={() => setFilter({ kind: 'video', starred: false })}>视频 {stats.video}</button>
        <button aria-label={`已收藏 ${stats.star} 个`} className={cx('chip', filter.starred && 'on')} onClick={() => setFilter({ starred: !filter.starred, kind: '' })}><Star size={12} />{stats.star}</button>
      </div>
      {selecting && <SelBar visible={items} />}
      <div className="lib-scroll">
        {!items.length && (
          <div className="empty"><Sparkles size={20} /><b>{rounds.length ? '没有匹配的作品' : '作品会出现在这里'}</b><span>{rounds.length ? '换个关键词，或清除筛选条件。' : '生成完成后自动保存，可以收藏、复用参数或拖到参考图。'}</span>
            {!!rounds.length && <button className="btn sm" onClick={() => setFilter({ q: '', kind: '', starred: false })}>清除筛选</button>}
          </div>
        )}
        {groups.map(g => (
          <div key={g.label} className="lib-group">
            <div className="lib-date">{g.label}</div>
            <div className="lib-grid">
              {g.items.map(r => (
                <motion.button layout="position" key={r.id} className={cx('tile', viewing === r.id && 'on', selected.includes(r.id) && 'sel')}
                  aria-pressed={selecting ? selected.includes(r.id) : viewing === r.id} draggable onDragStart={e => (e as unknown as React.DragEvent).dataTransfer.setData('text/x-round', r.id)}
                  onClick={e => onTile(r, e)} onDoubleClick={() => open('lightbox', { id: r.id })}
                  style={{ aspectRatio: `${r.width || 1} / ${r.height || 1}` }} title={r.prompt}>
                  <img src={media.thumb(r)} alt="" loading="lazy" />
                  <span className="tile-id">{rid(r.id)}</span>
                  {r.kind === 'video' && <span className="tile-kind"><Film size={11} />{r.media_duration_s != null ? `${+r.media_duration_s.toFixed(2)}s` : ''}</span>}
                  {r.starred && <span className="tile-star"><Star size={11} fill="currentColor" /></span>}
                  {selecting && <span className={cx('tile-check', selected.includes(r.id) && 'on')} />}
                </motion.button>
              ))}
            </div>
          </div>
        ))}
        {items.length > page && <button className="btn sm more" onClick={() => setPage(p => p + PAGE)}>再显示 {Math.min(PAGE, items.length - page)} 个</button>}
      </div>
    </div>
  )
}

function SelBar({ visible }: { visible: Round[] }) {
  const selected = useStore(s => s.selected)
  const rounds = useStore(s => s.rounds)
  const toast = useStore(s => s.toast)
  const open = useStore(s => s.openSheet)
  const load = useStore(s => s.loadRounds)
  const ask = useConfirm(s => s.ask)
  const [busy, setBusy] = useState(false)
  const n = selected.length
  const star = async (v: boolean) => {
    if (!n || busy) return
    setBusy(true)
    try {
      await api.star(selected, v)
      await load()
      toast(v ? `已收藏 ${n} 个` : `已取消收藏 ${n} 个`, 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '操作失败', 'err') }
    finally { setBusy(false) }
  }
  const del = async () => {
    if (!n || busy) return
    const starred = selected.filter(id => rounds.find(r => r.id === id)?.starred).length
    const ok = await ask({
      title: `删除 ${n} 个作品？`,
      body: (
        <>
          会移入回收站，7 天内可以恢复。
          {starred > 0 && (
            <>
              <br />
              <strong>其中 {starred} 个是收藏的。</strong>
            </>
          )}
        </>
      ),
      ok: '删除',
      danger: true,
    })
    if (!ok) return
    setBusy(true)
    try {
      const r = await api.deleteRounds(selected)
      useStore.setState({ selected: [] })
      await load()
      toast(`已删除 ${r.deleted.length} 个`, 'ok', {
        label: '撤销',
        fn: async () => {
          try { await api.restore(r.deleted); await load() }
          catch (err) { useStore.getState().toast(err instanceof Error ? err.message : '恢复失败', 'err') }
        },
      })
    } catch (e) { toast(e instanceof Error ? e.message : '删除失败', 'err') }
    finally { setBusy(false) }
  }
  const imgs = selected.filter(id => rounds.find(r => r.id === id)?.kind === 'image')
  return (
    <div className="selbar">
      <b className="tabular">已选 {n}</b>
      <button className="btn sm ghost" disabled={busy} onClick={() => useStore.setState({ selected: visible.map(r => r.id) })}>全选</button>
      <button className="btn sm ghost" disabled={busy} onClick={() => useStore.setState({ selected: [] })}>清除</button>
      <span className="grow" />
      <button className="btn sm" disabled={busy || imgs.length !== 2} title="选两张图片" onClick={() => open('compare', { a: imgs[0], b: imgs[1] })}>对比</button>
      <button className="btn sm" disabled={busy || !n} onClick={() => void star(true)}>收藏</button>
      <button className="btn sm" disabled={busy || !n} onClick={() => void star(false)}>取消收藏</button>
      <button className="btn sm danger" disabled={busy || !n} onClick={() => void del()}>删除</button>
      <button className="btn sm primary" disabled={busy} onClick={() => useStore.setState({ selecting: false, selected: [] })}>完成</button>
    </div>
  )
}
