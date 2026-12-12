import { useRef, useState } from 'react'
import { Upload } from 'lucide-react'
import { api } from '../../api/client'
import { rid } from '../../lib/util'
import { useStore } from '../../store/store'

export function ImportMedia({ inSheet, stage = false }: { inSheet?: boolean; stage?: boolean }) {
  const input = useRef<HTMLInputElement>(null)
  const [importing, setImporting] = useState(false)
  const importFile = async (file: File) => {
    const s = useStore.getState()
    const kind = file.type === 'video/mp4' || /\.mp4$/i.test(file.name) ? 'video' : 'image'
    const max = kind === 'video' ? s.cfg?.limits.video_upload_max_mb || 64 : s.cfg?.limits.upload_max_mb || 12
    if (file.size > max * 1048576) { s.toast(`文件超过 ${max} MB`, 'err'); return }
    setImporting(true)
    try {
      const r = await api.importMedia(file, kind)
      await s.loadRounds()
      useStore.setState({ galleryFilter: { kind: '', q: '', starred: false } })
      s.setViewing(r.id)
      if (inSheet) s.closeSheet()
      else if (matchMedia('(max-width: 1180px)').matches) s.setLibraryOpen(false)
      if (matchMedia('(max-width: 760px)').matches) requestAnimationFrame(() => document.querySelector('.stage')?.scrollIntoView())
      s.toast(`已导入 ${rid(r.id)}`, 'ok')
    } catch (e) { s.toast(e instanceof Error ? e.message : '导入失败', 'err') }
    finally { setImporting(false) }
  }
  return <>
    <button className={stage ? "btn" : "btn sm"} title="导入图片或视频" aria-label={stage ? "导入素材到预览区" : "导入图片或视频"} disabled={importing} onClick={() => input.current?.click()}>{importing ? <span className="spinner" /> : <Upload size={14} />}{stage ? '导入素材' : '导入'}</button>
    <input ref={input} type="file" aria-label={stage ? '选择预览素材' : '选择本地素材'} accept="image/png,image/jpeg,image/webp,video/mp4,.mp4" hidden onChange={e => { const file = e.target.files?.[0]; e.target.value = ''; if (file) void importFile(file) }} />
  </>
}
