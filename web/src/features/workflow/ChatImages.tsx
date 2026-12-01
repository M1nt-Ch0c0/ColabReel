import { X } from 'lucide-react'
import { useRef, useState } from 'react'
import { media } from '../../api/client'
import { AGENT_COPY } from './agentCopy'
import type { DraftImage } from './useChatImages'

const copy = AGENT_COPY.agent.composer

export function ChatImages({ session, entries, remove }: {
  session: string; entries: DraftImage[]; remove?: (key: string) => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [preview, setPreview] = useState<{ src: string; name: string } | null>(null)
  if (!entries.length) return null
  return <div className="agent-images">
    {entries.map(({ key, name, image, error }) => {
      const src = image && ('id' in image ? media.chatImage(session, image.id) : image.data_url)
      return <div key={key} className="agent-image">
        {src ? <button type="button" className="agent-image-open" aria-label={copy.imagePreview(name)} onClick={() => {
          setPreview({ src, name })
          dialog.current?.showModal()
        }}><img src={src} alt={name} loading="lazy" /></button>
          : <span className="agent-image-status" role={error ? 'alert' : 'status'}>{error || copy.imageLoading}</span>}
        {remove && <button type="button" className="agent-image-remove" aria-label={copy.imageRemove(name)} onClick={() => remove(key)}><X size={12} /></button>}
      </div>
    })}
    <dialog ref={dialog} className="agent-image-dialog" aria-label={preview?.name} onKeyDown={e => e.stopPropagation()}
      onClose={() => setPreview(null)} onClick={e => { if (e.target === e.currentTarget) dialog.current?.close() }}>
      {preview && <><img src={preview.src} alt={preview.name} />
        <button type="button" className="agent-image-remove" aria-label={AGENT_COPY.agent.note.close} onClick={() => dialog.current?.close()}><X size={16} /></button></>}
    </dialog>
  </div>
}
