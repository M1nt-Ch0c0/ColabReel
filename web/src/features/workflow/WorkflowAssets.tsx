import { Copy, Upload, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, media } from '../../api/client'
import type { WfRun, WfStep } from '../../api/types'
import { rid } from '../../lib/util'
import { useStore } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'

export type DraftFiles = { files: File[]; change: (next: File[]) => void }
export type RunAction = (fn: () => Promise<{ run: WfRun }>, msg?: string) => void

function LocalImage({ file, remove }: { file: File; remove: () => void }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    const src = URL.createObjectURL(file)
    setUrl(src)
    return () => URL.revokeObjectURL(src)
  }, [file])
  return <figure className="ref-tile">{url && <img src={url} alt={file.name} />}
    <button className="ref-x" aria-label={C.workspace.removeFileAria(file.name)} onClick={remove}><X size={12} /></button></figure>
}

export function GalleryItems({ ids, videos = false, change }: {
  ids: string[]; videos?: boolean; change: (ids: string[]) => void
}) {
  const open = useStore(s => s.openSheet), rounds = useStore(s => s.rounds)
  return <div className="asset-row">
    {ids.map((id, index) => {
      const round = rounds.find(r => r.id === id)
      return <figure key={id + ':' + index} className="ref-tile">
        {round && (round.kind === 'image' || round.has_thumb) && <img src={media.thumb(round)} alt={round.prompt || rid(id)} />}
        <figcaption>{rid(id)}</figcaption>
        <button className="ref-x" aria-label={C.workspace.removeRoundAria(rid(id))} onClick={() => change(ids.filter((_, n) => n !== index))}><X size={12} /></button>
      </figure>
    })}
    <button className="ref-add" type="button" onClick={() => open('picker', { slot: videos ? 'video' : 'image',
      onPick: (r: { id: string }) => change(videos ? [...ids, r.id] : [...new Set([...ids, r.id])]) })}>
      <Copy size={15} />{videos ? C.workspace.addClipFromLibrary : C.workspace.pickFromLibrary}
    </button>
  </div>
}

export function AssetInputs({ step, run, local, onAct, change }: {
  step: WfStep; run?: WfRun; local?: DraftFiles; onAct?: RunAction; change: (ids: string[]) => void
}) {
  const toast = useStore(s => s.toast), maxMB = useStore(s => s.cfg?.limits.upload_max_mb ?? 12)
  const fileRef = useRef<HTMLInputElement>(null)
  function upload(files: File[]) {
    if (!files.length) return
    if (files.some(f => !['image/png', 'image/jpeg', 'image/webp'].includes(f.type) || f.size > maxMB * 1048576)) {
      toast(C.workspace.uploadLimitError(maxMB), 'err')
      return
    }
    if (local) local.change([...local.files, ...files])
    else if (run && onAct) onAct(async () => {
      try {
        for (const file of files) await api.wf.uploadAsset(run.id, file, step.id)
      } catch (e) { toast(e instanceof Error ? e.message : C.workspace.uploadFailed, 'err') }
      return api.wf.run(run.id)
    })
  }
  return <div className="node-assets" onDragOver={e => { if (e.dataTransfer.types.includes('Files')) e.preventDefault() }}
    onDrop={e => { e.preventDefault(); if (!e.currentTarget.closest('fieldset:disabled')) upload([...e.dataTransfer.files]) }}>
    <div className="asset-row">
      {run && (step.config.asset_files as string[] || []).map(f => <figure key={f} className="ref-tile">
        <img src={media.assetThumb(run.id, f)} alt={f} />
        <button className="ref-x" aria-label={C.workspace.removeFileAria(f)} onClick={() => onAct?.(async () => {
          await api.wf.deleteAsset(run.id, f)
          return api.wf.run(run.id)
        })}><X size={12} /></button>
      </figure>)}
      {local?.files.map((file, i) => (
        <LocalImage
          key={`${file.name}:${file.size}:${file.lastModified}:${i}`}
          file={file}
          remove={() => local.change(local.files.filter((_, n) => n !== i))}
        />
      ))}
      <button className="ref-add" type="button" onClick={() => fileRef.current?.click()}><Upload size={15} />{C.workspace.upload}</button>
      <input ref={fileRef} type="file" accept="image/png,image/jpeg,image/webp" multiple hidden onChange={e => {
        if (e.target.files) upload([...e.target.files])
        e.target.value = ''
      }} />
    </div>
    <GalleryItems ids={step.config.round_ids || []} change={change} />
  </div>
}
