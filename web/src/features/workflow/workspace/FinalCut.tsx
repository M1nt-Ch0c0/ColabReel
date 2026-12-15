import { media } from '../../../api/client'
import { rid } from '../../../lib/util'
import { useStore } from '../../../store/store'

export function FinalCut({ id }: { id: string }) {
  const r = useStore(s => s.rounds.find(x => x.id === id))
  const setWs = useStore(s => s.setWorkspace)
  const setViewing = useStore(s => s.setViewing)
  if (!r) return null
  return (
    <div className="final-cut">
      <img src={media.thumb(r)} alt="" />
      <div>
        <b>成片 {rid(id)}</b>
        <span className="dim">{r.duration_s ? `${r.duration_s} 秒 · ` : ''}{r.width}×{r.height}</span>
      </div>
      <span className="grow" />
      <button className="btn sm" onClick={() => { setWs('video'); setViewing(id) }}>在舞台查看</button>
    </div>
  )
}
