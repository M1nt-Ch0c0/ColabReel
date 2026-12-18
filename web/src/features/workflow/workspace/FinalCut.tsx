import { media } from '../../../api/client'
import { rid } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'

export function FinalCut({ id }: { id: string }) {
  const r = useStore(s => s.rounds.find(x => x.id === id))
  const setWs = useStore(s => s.setWorkspace)
  const setViewing = useStore(s => s.setViewing)
  if (!r) return null
  return (
    <div className="final-cut">
      <img src={media.thumb(r)} alt="" />
      <div>
        <b>{C.workspace.finalCutTitle(rid(id))}</b>
        <span className="dim">{C.workspace.finalCutMeta(r.width, r.height, r.duration_s)}</span>
      </div>
      <span className="grow" />
      <button className="btn sm" onClick={() => { setWs('video'); setViewing(id) }}>{C.workspace.viewOnStage}</button>
    </div>
  )
}
