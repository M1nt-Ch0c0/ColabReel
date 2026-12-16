// 假后端路由入口：实现完整 API 行为，让前端在没有 Python 服务的情况下完整可验收。
// 生成任务按真实阶段推进（排队 → 拉起实例 → 上传 → 生成 → 回传），工作流逐步执行并产出示例图。
import { isRepositoryId, normalizeVideoModel, parseModelLink, parseModelRepository } from '../lib/hfLinks'
import { requestId } from '../lib/util'
import { makeArt } from './art'
import { openChatHistory } from './chatHistory'
import type {
  ComfyPreset, CropBox, GeneratePayload, GrabOptions, LlmProvider, LlmProviderBody,
  Lora, ProxyTest, ResourceReport, RewriteBody, RewriteInput, ShotEdit,
  StudioPreset, WfDef,
} from '../api/types'
import { validateWorkflowGraph } from '../features/workflow/workflowGraph'
import {
  BUILTIN_WF, CLIP_TYPES, COMFY_BUILTIN, COMFY_TEMPLATES, DEFAULTS, GPUS, LIMITS, LLM_MODELS,
  MODELS, S, SAMPLERS, SCHEDULERS, SEED_ROUNDS, STEP_CATALOG, STUDIO_BUILTIN,
  VIDEO_OFFLOAD_MODES, VIDEO_WF,
  armIdle, blobs, bumpGrabSequence, bumpRev, bumpRunRevision, cancelJob, config, disposeMockBlobs,
  driveRun, enqueue, err, fail, freshStates, log, makeRun, maskKey, mockShots, newId, ok, pump,
  refsReport, rememberMockLora, repairSelection, runSummary, sec, stampOutput, startGrab, stats,
  status, stopGrab, syncColabMeta, uid, wfLog,
} from './core'
import type { RefRec } from './core'
import {
  activeRewrites, agentRoute, body, bumpConversationRev, chatImageUrl, chatImages,
  conversationRevisions, conversations, hasActiveTurnForScope, mockOperations, mockRewrite,
  mockSessions, mockWrite, persistChat, proposals, recordMockUse, rememberWriting, writingKey,
} from './agent'

export { chatImageUrl, disposeMockBlobs }

export async function handle(method: string, path: string, raw: unknown, q: URLSearchParams) {
  const seg = path.replace(/^\/?api\//, '').split('/').filter(Boolean)
  const head = seg[0] || ''
  if (method === 'POST' && (head === 'login' || head === 'logout')) return ok({ ok: true })

  if (head === 'config' && method === 'GET') return ok(config())
  if (head === 'status' && method === 'GET') return ok(status(+(q.get('log_since') || 0)))
  if (head === 'storage' && method === 'GET') return ok({ rounds: stats(), trash: { count: S.trash.length, bytes: S.trash.reduce((a, r) => a + r.bytes, 0), retention_days: 7 }, total_bytes: stats().bytes, disk_free_bytes: 248_000_000_000, disk_total_bytes: 500_000_000_000 })

  if (head === 'generate' && method === 'POST') {
    const payload = body<GeneratePayload>(raw)
    if (payload.edit_mask) return err(400, '局部改图生成需要连接真实生图服务')
    return enqueue(payload)
  }
  if (head === 'prompt' && method === 'POST') {
    const b = body<RewriteBody>(raw)
    if (!b.text?.trim()) return err(400, '先写一句想法')
    const pid = b.provider_id || S.llm.active?.provider_id
    const prov = S.llm.providers.find(p => p.id === pid)
    if (!prov) return fail(400, 'model_unconfigured', '还没有配置改写模型，去设置里添加')
    if (!prov.key_set) return fail(400, 'model_unconfigured', `「${prov.name}」没有填 API Key`)
    log(`改写提示词 · ${prov.name} / ${b.model || S.llm.active?.model}`)
    const wf = b.mode === 'video' ? `（${b.workflow} · ${b.num_frames} 帧）` : ''
    const edit = b.editing ? '保持参考图中的人物身份与构图关系，' : ''
    const prompt = `${edit}${b.text.trim()}，电影感光线，细腻质感，主体清晰，背景层次分明${wf ? '，镜头运动自然，环境音真实' : ''}`
    const scope = b.composer_scope || 'cr_' + '0'.repeat(32)
    const key = writingKey(scope, b.conversation_key)
    if (!key) return fail(400, 'invalid_argument')
    rememberWriting(scope, b.mode || 'image', b.text, prompt, [], key)
    return ok({ prompt, model: b.model || S.llm.active?.model, images_used: b.ref_count || 0, format: b.mode === 'video' ? 'h3-3section' : 'image' })
  }
  if (head === 'stop' && method === 'POST') {
    const b = body<{ clear_queue?: boolean }>(raw)
    stopGrab()
    if (S.running[0]) cancelJob(S.running[0])
    if (b.clear_queue) for (const j of [...S.queue]) cancelJob(j)
    pump()
    return ok({ ok: true })
  }
  if (head === 'release' && method === 'POST') {
    const request = body<{ endpoint?: string }>(raw) || {}
    if (Object.keys(request).length) {
      const { endpoint } = request
      if (typeof endpoint !== 'string' || !endpoint.trim() || Object.keys(request).length !== 1) return err(400, '请指定要释放的算力端点')
      if (!S.colab.authed) return fail(400, 'colab_unauthed', '请先在设置中授权 Google Colab')
      if (S.phase === 'stopping' || (S.phase === 'starting' && !S.running.length)) return err(409, '算力正在申请或释放', 'busy')
      const busy = [...S.running, ...S.queue].find(j => j.runtime_endpoint === endpoint)
      if (busy) return err(409, `任务 ${busy.id} 正在使用此卡，请等任务结束后释放`, 'state_conflict', { job_id: busy.id, endpoint })
      const released = S.colab.sessions.some(s => s.endpoint === endpoint)
      S.colab.sessions = S.colab.sessions.filter(s => s.endpoint !== endpoint)
      syncColabMeta()
      S.activeGpu = S.colab.sessions.map(s => s.gpu).join(', ')
      if (!S.colab.any_running) { S.phase = 'idle'; S.idleDeadline = null; S.colab.rate_per_hour = 0 }
      return ok({ ok: true, endpoint, released })
    }
    if (S.phase === 'stopping') return ok({ ok: true })
    S.grab = null
    bumpGrabSequence()
    for (const j of [...S.running, ...S.queue]) cancelJob(j)
    S.phase = 'stopping'; S.colab.sessions = []; syncColabMeta(); S.colab.rate_per_hour = 0; S.activeGpu = ''
    log('正在释放全部 Colab 运行时…')
    setTimeout(() => { S.phase = 'idle'; S.idleDeadline = null; log('已释放，停止计费') }, 1200)
    return ok({ ok: true })
  }
  if (head === 'queue') {
    if (seg[2] === 'cancel' && method === 'POST') {
      const job = [...S.running, ...S.queue].find(j => j.id === seg[1])
      if (!job) return err(404, '没有这个待处理任务')
      cancelJob(job); pump(); return ok({ ok: true })
    }
    if (!seg[1] && method === 'GET') return ok({ current: S.running[0] || null, running: S.running, queue: S.queue, history: S.history.slice(0, 10) })
    if (seg[1] === 'history' && seg[2] && method === 'DELETE') {
      const index = S.history.findIndex(job => job.id === seg[2])
      if (index < 0) return err(404, '找不到这条任务记录')
      const job = S.history[index]
      if (job.status !== 'error' || !job.retryable || job.retried_as) return err(409, '只能删除仍可重试的失败任务')
      S.history.splice(index, 1)
      return ok({ ok: true })
    }
    if (seg[1] === 'clear' && method === 'POST') {
      const queued = [...S.queue]
      for (const job of queued) cancelJob(job)
      return ok({ ok: true, removed: queued.length })
    }
    if (seg[1] && method === 'DELETE') {
      const job = S.queue.find(j => j.id === seg[1])
      if (!job) return err(404, '任务不在队列中')
      cancelJob(job)
      return ok({ ok: true })
    }
  }
  if (head === 'settings' && method === 'POST') {
    const m = +body<{ idle_minutes: number }>(raw).idle_minutes
    if (m !== 0 && !(Number.isInteger(m) && m >= LIMITS.idle_minutes_min && m <= LIMITS.idle_minutes_max)) {
      return err(400, `空闲时间需在 ${LIMITS.idle_minutes_min}–${LIMITS.idle_minutes_max} 分钟，或 0 表示永不超期`)
    }
    S.idleMinutes = m; armIdle(); log(m === 0 ? '已设为永不超期' : `空闲 ${m} 分钟后自动释放`); return ok({ ok: true, idle_minutes: m })
  }

  if (head === 'rounds') {
    if (seg[1] === 'import' && method === 'POST' && raw instanceof Blob) {
      if (q.get('kind') === 'video') return err(400, '视频导入需要连接工作台的 FFmpeg 服务')
      if (!['image/png', 'image/jpeg', 'image/webp'].includes(raw.type)) return err(400, '请选择 PNG、JPEG 或 WebP 图片')
      const maxBytes = LIMITS.upload_max_mb * 1048576
      if (raw.size > maxBytes) return fail(413, 'payload_too_large', `图片不能超过 ${LIMITS.upload_max_mb} MB`, { limit_bytes: maxBytes })
      try {
        const bitmap = await createImageBitmap(raw)
        const id = newId()
        S.urls[id] = blobs.register(raw, `round:${id}`)
        S.rounds.unshift({ id, kind: 'image', prompt: q.get('name') || '导入图片', model: '导入素材', width: bitmap.width, height: bitmap.height,
          bytes: raw.size, media_operation: 'import', starred: false, has_thumb: true, mtime: sec(), created_at: sec() })
        bitmap.close(); bumpRev()
        return ok({ id })
      } catch { return err(400, '图片读取失败', 'media_invalid') }
    }
    if (seg.length === 1 && method === 'GET') return ok({ rounds: S.rounds, total: S.rounds.length, rev: S.rev, stats: stats() })
    if (seg[1] === 'delete' && method === 'POST') {
      const reqBody = body<{ ids?: string[]; permanent?: boolean }>(raw)
      const ids = reqBody.ids || []
      const permanent = !!reqBody.permanent
      const deleted: string[] = []
      const missing: string[] = []
      let bytes = 0
      for (const id of ids) {
        const i = S.rounds.findIndex(r => r.id === id)
        if (i < 0) { missing.push(id); continue }
        const [r] = S.rounds.splice(i, 1)
        deleted.push(id)
        bytes += r.bytes
        if (permanent) {
          blobs.release(`round:${id}`)
          delete S.urls[id]
        } else {
          blobs.transfer(`round:${id}`, `trash:${id}`)
          S.trash.unshift({ ...r, deleted_at: sec(), purge_at: sec() + 7 * 86400 })
        }
      }
      bumpRev()
      return ok({ deleted, missing, bytes, permanent })
    }
    if (seg[1] === 'star' && method === 'POST') {
      const b = body<{ ids: string[]; starred: boolean }>(raw)
      const updated = b.ids.filter(id => { const r = S.rounds.find(x => x.id === id); if (r) { r.starred = b.starred; return true } return false })
      bumpRev(); return ok({ ok: true, updated, starred: b.starred })
    }
    if (seg[1] === 'cleanup' && method === 'POST') {
      const b = body<{ older_than_days?: number | null; keep_latest?: number | null; max_mb?: number | null; kind?: string; include_starred?: boolean; dry_run?: boolean; permanent?: boolean; expected_ids?: string[] }>(raw)
      if (b.older_than_days == null && b.keep_latest == null && b.max_mb == null) return err(400, '至少填写一个条件')
      if (b.max_mb != null && (b.older_than_days != null || b.keep_latest != null)) return err(400, '空间上限不能和时间或保留数量条件同时使用')
      const sorted = S.rounds.filter(r => !b.kind || r.kind === b.kind).sort((a, c) => c.created_at - a.created_at)
      const keep = new Set(sorted.slice(0, b.keep_latest ?? 0).map(r => r.id))
      const cap = b.max_mb == null ? null : b.max_mb * 1048576
      let used = b.include_starred ? 0 : sorted.filter(r => r.starred).reduce((n, r) => n + r.bytes, 0)
      const matched = sorted.filter(r => {
        if (!b.include_starred && r.starred) return false
        if (cap != null) {
          if (used + r.bytes > cap) return true
          used += r.bytes
          return false
        }
        return !keep.has(r.id) && (b.older_than_days == null || sec() - r.created_at > b.older_than_days * 86400)
      }).map(r => r.id)
      const dryRun = !!b.dry_run
      const permanent = !!b.permanent
      if (!dryRun) {
        if (!Array.isArray(b.expected_ids)) return err(400, '请先预览，并提交预览返回的 expected_ids')
        if (JSON.stringify([...b.expected_ids].sort()) !== JSON.stringify([...matched].sort())) return err(409, '作品列表已变化，请重新预览后再清理')
      }
      const bytes = matched.reduce((a, id) => a + (S.rounds.find(r => r.id === id)?.bytes || 0), 0)
      if (!dryRun) {
        for (const id of matched) {
          const i = S.rounds.findIndex(r => r.id === id); if (i < 0) continue
          const [r] = S.rounds.splice(i, 1)
          if (permanent) {
            blobs.release(`round:${id}`)
            delete S.urls[id]
          } else {
            blobs.transfer(`round:${id}`, `trash:${id}`)
            S.trash.unshift({ ...r, deleted_at: sec(), purge_at: sec() + 7 * 86400 })
          }
        }
        bumpRev()
      }
      return ok({ matched, count: matched.length, bytes, dry_run: dryRun, permanent, ...(dryRun ? {} : { deleted: matched }) })
    }
    const id = seg[1]
    if ((seg.length === 2 && method === 'DELETE') || (seg[2] === 'delete' && method === 'POST')) {
      const permanent = !!body<{ permanent?: boolean }>(raw).permanent
      const i = S.rounds.findIndex(r => r.id === id)
      if (i < 0) return err(404, '作品不存在')
      const [r] = S.rounds.splice(i, 1)
      if (permanent) {
        blobs.release(`round:${id}`)
        delete S.urls[id]
      } else {
        blobs.transfer(`round:${id}`, `trash:${id}`)
        S.trash.unshift({ ...r, deleted_at: sec(), purge_at: sec() + 7 * 86400 })
      }
      bumpRev()
      return ok({ deleted: [id], missing: [], bytes: r.bytes, permanent })
    }
    if (seg[2] === 'crop' && method === 'POST') {
      const source = S.rounds.find(r => r.id === id)
      if (!source || source.kind !== 'image') return err(400, '请选择图片作品')
      const { x, y, width, height } = body<CropBox>(raw)
      const image = new Image()
      image.src = S.urls[id]
      try { await image.decode() } catch { return err(400, '原图读取失败', 'media_invalid') }
      if (![x, y, width, height].every(Number.isInteger) || Math.min(x, y) < 0 || Math.min(width, height) < 1
        || x + width > image.naturalWidth || y + height > image.naturalHeight) return err(400, '裁剪范围超出原图')
      const canvas = document.createElement('canvas')
      canvas.width = width; canvas.height = height
      canvas.getContext('2d')!.drawImage(image, x, y, width, height, 0, 0, width, height)
      const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve))
      if (!blob) return err(400, '保存裁图失败')
      const cropId = newId()
      S.urls[cropId] = blobs.register(blob, `round:${cropId}`)
      S.rounds.unshift({ id: cropId, kind: 'image', prompt: `图片 #${id} · 裁图 ${width}×${height}`, model: '图片裁剪',
        width, height, media_operation: 'crop', source_rounds: [id], bytes: blob.size, created_at: sec(), mtime: sec(), has_thumb: true, starred: false })
      bumpRev()
      return ok({ id: cropId })
    }
    if (seg[2] === 'meta' && method === 'GET') { const r = S.rounds.find(x => x.id === id); return r ? ok({ ...r, meta: r }) : err(404, '作品不存在') }
    if (seg[2] === 'star' && (method === 'POST' || method === 'PATCH')) {
      const r = S.rounds.find(x => x.id === id)
      if (!r) return err(404, '作品不存在')
      r.starred = !!body<{ starred?: boolean }>(raw).starred
      bumpRev()
      return ok({ ok: true, id, starred: r.starred })
    }
    if (seg[2] === 'use' && method === 'POST') {
      const r = S.rounds.find(x => x.id === id)
      const b = body<{ slot?: string; append?: boolean; prepend?: boolean }>(raw)
      if (b.append && b.prepend) return fail(400, 'invalid_argument', '不能同时指定 append 和 prepend')
      if (b.slot === 'video' && r?.kind === 'video') {
        return setMockVideo(S.urls[id], `round:${id}`, r.bytes, r.media_duration_s ?? (r.num_frames || 124) / 24)
      }
      if (b.slot === 'video' || r?.kind !== 'image') return err(400, '请选择对应类型的作品')
      const sourceUrl = S.urls[id]
      if (b.slot === 'last') {
        const rec: RefRec = { id: 'last', bytes: r.bytes, source: `round:${id}`, updated_at: sec(), url: sourceUrl }
        S.last = rec
        S.urls.last = sourceUrl
        blobs.replace('ref:last', sourceUrl)
      } else if (b.prepend) {
        const sourceTag = `round:${id}`
        const existingIdx = S.refs.findIndex(item => item.source === sourceTag)
        if (existingIdx >= 0) {
          const [existing] = S.refs.splice(existingIdx, 1)
          existing.updated_at = sec()
          existing.url = sourceUrl
          S.refs.unshift(existing)
          S.urls[existing.id] = sourceUrl
          blobs.replace(`ref:${existing.id}`, sourceUrl)
        } else {
          if (S.refs.length >= LIMITS.refs_max) return err(400, `最多可添加 ${LIMITS.refs_max} 张参考图，请先移除不需要的图片`)
          const rec: RefRec = { id: 'ref_' + requestId(), bytes: r.bytes, source: sourceTag, updated_at: sec(), url: sourceUrl }
          S.refs.unshift(rec)
          S.urls[rec.id] = sourceUrl
          blobs.replace(`ref:${rec.id}`, sourceUrl)
        }
      } else if (b.append) {
        if (S.refs.length >= LIMITS.refs_max) return err(400, `最多 ${LIMITS.refs_max} 张参考图`)
        const rec: RefRec = { id: 'ref_' + requestId(), bytes: r.bytes, source: `round:${id}`, updated_at: sec(), url: sourceUrl }
        S.refs.push(rec)
        S.urls[rec.id] = sourceUrl
        blobs.replace(`ref:${rec.id}`, sourceUrl)
      } else {
        const targetId = S.refs[0]?.id || ('ref_' + requestId())
        const rec: RefRec = { id: targetId, bytes: r.bytes, source: `round:${id}`, updated_at: sec(), url: sourceUrl }
        S.refs.splice(0, 1, rec)
        S.urls[targetId] = sourceUrl
        blobs.replace(`ref:${targetId}`, sourceUrl)
      }
      return ok({ ok: true, references: refsReport() })
    }
  }

  if (head === 'trash') {
    if (seg.length === 1) return ok({ items: S.trash, count: S.trash.length, bytes: S.trash.reduce((a, r) => a + r.bytes, 0), retention_days: 7, now: sec() })
    if (seg[1] === 'restore' && method === 'POST') {
      const ids = body<{ ids: string[] }>(raw).ids || []
      const restored: string[] = [], missing: string[] = []
      for (const id of ids) {
        const i = S.trash.findIndex(r => r.id === id)
        if (i < 0) { missing.push(id); continue }
        const [r] = S.trash.splice(i, 1)
        delete r.deleted_at; delete r.purge_at
        blobs.transfer(`trash:${id}`, `round:${id}`)
        S.rounds.push(r)
        restored.push(id)
      }
      S.rounds.sort((a, c) => c.created_at - a.created_at); bumpRev(); return ok({ restored, missing })
    }
    if (seg[1] === 'purge' && method === 'POST') {
      const b = body<{ ids?: string[]; all?: boolean }>(raw)
      const ids = b.all ? S.trash.map(r => r.id) : (b.ids || [])
      const idSet = new Set(ids)
      const purged: string[] = []
      let bytes = 0
      S.trash = S.trash.filter(r => {
        if (idSet.has(r.id)) {
          bytes += r.bytes
          purged.push(r.id)
          blobs.release(`trash:${r.id}`)
          delete S.urls[r.id]
          return false
        }
        return true
      })
      return ok({ purged, bytes })
    }
  }

  if (head === 'video-reference') {
    if (method === 'DELETE') {
      if (S.video && S.video.id !== q.get('id')) return err(409, '参考视频已更换')
      clearMockVideo()
      return ok({ references: refsReport() })
    }
    if (method === 'POST' && raw instanceof Blob) {
      const tmpOwner = `video:tmp:${requestId()}`
      const url = blobs.register(raw, tmpOwner)
      const duration = await new Promise<number>(resolve => {
        const el = document.createElement('video')
        el.preload = 'metadata'
        el.onloadedmetadata = () => resolve(el.duration)
        el.onerror = () => resolve(0)
        el.src = url
      })
      return setMockVideo(url, 'upload', raw.size, duration, tmpOwner)
    }
  }
  if (head === 'reference') {
    if (method === 'DELETE') {
      const id = q.get('id')
      if (id && q.get('slot') !== 'last') {
        S.refs = S.refs.filter(r => r.id !== id)
        blobs.release(`ref:${id}`)
        delete S.urls[id]
      } else if (q.get('slot') === 'last') {
        S.last = null
        blobs.release('ref:last')
        delete S.urls.last
      } else {
        for (const ref of S.refs) {
          blobs.release(`ref:${ref.id}`)
          delete S.urls[ref.id]
        }
        S.refs = []
      }
      return ok({ ok: true, references: refsReport() })
    }
    if (method === 'POST') {
      const slot = q.get('slot') === 'last' ? 'last' : 'first'
      const appendFlag = q.get('append') === '1' || q.get('append') === 'true'
      const id = slot === 'last' ? 'last' : ('ref_' + requestId())
      const url = raw instanceof Blob
        ? blobs.register(raw, `ref:${id}`)
        : makeArt({ w: 768, h: 1024, seed: Math.floor(Math.random() * 9999), label: '参考图' })
      const rec: RefRec = { id, bytes: raw instanceof Blob ? raw.size : 240_000, source: 'upload', updated_at: sec(), url }
      if (slot === 'last') {
        S.last = rec
        S.urls.last = url
        blobs.replace('ref:last', url)
      } else if (appendFlag) {
        if (S.refs.length >= LIMITS.refs_max) {
          blobs.release(`ref:${id}`)
          return err(400, `最多 ${LIMITS.refs_max} 张参考图，请先移除不需要的图片`)
        }
        S.refs.push(rec)
        S.urls[rec.id] = url
      } else {
        const prev = S.refs[0]
        if (prev && prev.id !== rec.id) {
          blobs.release(`ref:${prev.id}`)
          delete S.urls[prev.id]
        }
        S.refs.splice(0, 1, rec)
        S.urls[rec.id] = url
      }
      return ok({ ok: true, references: refsReport() })
    }
  }

  if (head === 'models' && seg[1] === 'recent') {
    const model = (body<{ model?: string }>(raw).model || q.get('model') || '').trim()
    if (method === 'POST') {
      const parsed = parseModelRepository(model, 'image', { builtinIds: MODELS.map(m => m.id) })
      if (!parsed.ok) return err(400, parsed.message)
      S.recentModels = [parsed.value, ...S.recentModels.filter(m => m !== parsed.value)].slice(0, 16)
    }
    if (method === 'DELETE') S.recentModels = S.recentModels.filter(m => m !== model)
    return ok({ ok: true, recent_models: S.recentModels })
  }
  if (head === 'comfy' && seg[1] === 'parse-link' && method === 'POST') {
    const b = body<{ url?: string; label?: string }>(raw)
    const parsed = parseModelLink(b.url ?? '', b.label || '模型链接')
    if (!parsed.ok) return err(400, parsed.message)
    return ok({ ok: true, spec: parsed.value })
  }
  if (head === 'comfy' && seg[1] === 'presets') {
    if (method === 'POST') {
      const b = body<Record<string, unknown>>(raw)
      const name = String(b.name ?? '').trim()
      if (!name || name.length > 60) return err(400, '组合名称不能为空且不超过 60 字')
      const rawComfy = (b.comfy && typeof b.comfy === 'object' ? b.comfy : b) as Record<string, unknown>
      const tplId = String(rawComfy.template ?? b.template ?? COMFY_TEMPLATES[0]?.id ?? 'qwen_image_gguf').trim()
      const tpl = COMFY_TEMPLATES.find(item => item.id === tplId) ?? COMFY_TEMPLATES[0]
      const tplDef = tpl.defaults
      const snapSizeEven = (rawVal: unknown, fallback: number) => {
        const n = Number(rawVal)
        const base = Number.isFinite(n) && n > 0 ? Math.round(n) : fallback
        const step = LIMITS.size_step || 64
        const clamped = Math.max(LIMITS.size_min, Math.min(LIMITS.size_max, base))
        const qVal = clamped / step
        const floor = Math.floor(qVal)
        const rounded = (qVal - floor) === 0.5 ? (floor % 2 === 0 ? floor : floor + 1) : Math.round(qVal)
        return Math.max(LIMITS.size_min, Math.min(LIMITS.size_max, rounded * step))
      }
      const clampInt = (rawVal: unknown, fallback: number, lo: number, hi: number) => {
        const n = rawVal === undefined || rawVal === null || rawVal === '' ? fallback : Number(rawVal)
        if (!Number.isFinite(n)) return null
        return Math.max(lo, Math.min(hi, Math.round(n)))
      }
      const clampFloat = (rawVal: unknown, fallback: number, lo: number, hi: number) => {
        const n = rawVal === undefined || rawVal === null || rawVal === '' ? fallback : Number(rawVal)
        if (!Number.isFinite(n)) return null
        return Math.round(Math.max(lo, Math.min(hi, n)) * 100) / 100
      }
      const width = snapSizeEven(b.width, tplDef.width)
      const height = snapSizeEven(b.height, tplDef.height)
      const stepsVal = clampInt(b.steps, tplDef.steps, LIMITS.steps_min, LIMITS.steps_max)
      const cfgVal = clampFloat(b.cfg, tplDef.cfg, LIMITS.cfg_min, LIMITS.cfg_max)
      const denoiseVal = clampFloat(rawComfy.denoise ?? b.denoise, 1, 0, 1)
      if (stepsVal === null || cfgVal === null || denoiseVal === null) return err(400, '组合参数格式不对')
      const reqIdRaw = String(b.id ?? '').trim()
      const reqId = reqIdRaw.startsWith('builtin:') ? '' : reqIdRaw
      if (reqId && !/^cp_[A-Za-z0-9_-]{4,40}$/.test(reqId)) return err(400, '无效的组合 ID')
      const presetId = reqId || `cp_${requestId().slice(0, 12)}`
      const samplerRaw = String(rawComfy.sampler ?? tplDef.sampler ?? '').trim()
      const schedulerRaw = String(rawComfy.scheduler ?? tplDef.scheduler ?? '').trim()
      const clipTypeRaw = String(rawComfy.clip_type ?? tpl.clip_type ?? '').trim()
      const linkStr = (val: unknown, fallback: string) => {
        if (typeof val === 'string') return val.trim()
        if (val && typeof val === 'object' && 'raw' in val && typeof (val as { raw?: unknown }).raw === 'string') {
          return String((val as { raw: string }).raw).trim()
        }
        return fallback
      }
      const loras: Lora[] = Array.isArray(b.loras)
        ? b.loras.filter((item): item is Lora => !!item && typeof item === 'object' && typeof (item as Lora).repo_id === 'string')
        : []
      const p: ComfyPreset = {
        id: presetId,
        builtin: false,
        name,
        template: tpl.id,
        clip_type: CLIP_TYPES.includes(clipTypeRaw) ? clipTypeRaw : tpl.clip_type,
        diffusion: linkStr(rawComfy.diffusion, tplDef.diffusion ?? ''),
        text_encoder: linkStr(rawComfy.text_encoder, tplDef.text_encoder ?? ''),
        vae: linkStr(rawComfy.vae, tplDef.vae ?? ''),
        loras,
        sampler: SAMPLERS.includes(samplerRaw) ? samplerRaw : tplDef.sampler,
        scheduler: SCHEDULERS.includes(schedulerRaw) ? schedulerRaw : tplDef.scheduler,
        denoise: denoiseVal,
        steps: stepsVal,
        cfg: cfgVal,
        width,
        height,
        updated_at: sec(),
      }
      S.comfyPresets = S.comfyPresets.filter(item => item.id !== presetId && item.name !== name)
      S.comfyPresets.unshift(p)
      S.comfyPresets = S.comfyPresets.slice(0, 32)
      return ok({ ok: true, preset: p, presets: S.comfyPresets })
    }
    if (method === 'DELETE' && seg[2]) { S.comfyPresets = S.comfyPresets.filter(p => p.id !== seg[2]); return ok({ ok: true, presets: S.comfyPresets }) }
    return ok({ presets: S.comfyPresets, builtin_presets: COMFY_BUILTIN })
  }
  if (head === 'presets') {
    if (method === 'GET') return ok({ builtin: STUDIO_BUILTIN, custom: S.studioPresets })
    if (method === 'POST') {
      const b = body<Record<string, unknown>>(raw)
      const name = String(b.name ?? '').trim()
      if (!name || name.length > 60) return err(400, '预设名称不能为空且不超过 60 字')
      const mode: 'image' | 'video' = b.mode === 'video' ? 'video' : 'image'
      const d = DEFAULTS[mode]
      const validGpus = new Set(GPUS.map(g => g.id))
      const rawGpu = String(b.gpu ?? DEFAULTS.gpu).toUpperCase().trim()
      const gpu = validGpus.has(rawGpu) ? rawGpu : DEFAULTS.gpu
      const snapSizeEven = (rawVal: unknown, fallback: number) => {
        if (rawVal === undefined || rawVal === null || rawVal === '') return fallback
        const n = Number(rawVal)
        if (!Number.isFinite(n)) return null
        const base = Math.round(n) || fallback
        const step = LIMITS.size_step || 64
        const clamped = Math.max(LIMITS.size_min, Math.min(LIMITS.size_max, base))
        const qVal = clamped / step
        const floor = Math.floor(qVal)
        const rounded = (qVal - floor) === 0.5 ? (floor % 2 === 0 ? floor : floor + 1) : Math.round(qVal)
        return Math.max(LIMITS.size_min, Math.min(LIMITS.size_max, rounded * step))
      }
      const clampInt = (rawVal: unknown, fallback: number, lo: number, hi: number) => {
        if (rawVal === undefined || rawVal === null || rawVal === '') return fallback
        const n = Number(rawVal)
        if (!Number.isFinite(n)) return null
        return Math.max(lo, Math.min(hi, Math.round(n)))
      }
      const clampFloat = (rawVal: unknown, fallback: number, lo: number, hi: number) => {
        if (rawVal === undefined || rawVal === null || rawVal === '') return fallback
        const n = Number(rawVal)
        if (!Number.isFinite(n)) return null
        return Math.round(Math.max(lo, Math.min(hi, n)) * 100) / 100
      }
      const width = snapSizeEven(b.width, d.width)
      const height = snapSizeEven(b.height, d.height)
      const stepsVal = clampInt(b.steps, d.steps, LIMITS.steps_min, LIMITS.steps_max)
      const cfgVal = clampFloat(b.cfg, d.cfg, LIMITS.cfg_min, LIMITS.cfg_max)
      if (width === null || height === null || stepsVal === null || cfgVal === null) {
        return err(400, '预设参数格式不对')
      }
      const reqIdRaw = String(b.id ?? '').trim()
      const reqId = reqIdRaw.startsWith('builtin:') ? '' : reqIdRaw
      if (reqId && !/^sp_[A-Za-z0-9_-]{4,40}$/.test(reqId)) return err(400, '无效的预设 ID')
      const presetId = reqId || `sp_${requestId().slice(0, 12)}`
      const loras: Lora[] = Array.isArray(b.loras)
        ? b.loras.filter((item): item is Lora => !!item && typeof item === 'object' && typeof (item as Lora).repo_id === 'string')
        : []
      const entry: StudioPreset = {
        id: presetId,
        builtin: false,
        name,
        mode,
        gpu,
        width,
        height,
        steps: stepsVal,
        cfg: cfgVal,
        negative: String(b.negative ?? '').slice(0, LIMITS.negative_max),
        loras,
        hint: String(b.hint ?? '').trim().slice(0, 120),
        updated_at: sec(),
      }
      if (mode === 'video') {
        const modelRes = normalizeVideoModel(typeof b.model === 'string' && b.model.trim() ? b.model : DEFAULTS.video.model)
        if (!modelRes.ok) return err(400, modelRes.message)
        entry.model = modelRes.value
        const wfRaw = String(b.workflow ?? 't2va')
        const validWf = VIDEO_WF.some(w => w.id === wfRaw)
        entry.workflow = (validWf ? wfRaw : 't2va') as StudioPreset['workflow']
        if (entry.workflow === 'ref2va' && b.video_task) {
          const task = String(b.video_task)
          if (!['edit', 'continue', 'motion'].includes(task)) return err(400, '不支持的视频参考用途')
          entry.video_task = task as StudioPreset['video_task']
        }
        const framesVal = clampInt(b.num_frames, DEFAULTS.video.num_frames, LIMITS.frames_min, LIMITS.frames_max)
        if (framesVal === null) return err(400, '帧数格式不对')
        entry.num_frames = framesVal
        const rawOffload = String(b.offload_mode ?? '').trim()
        const validOffload = VIDEO_OFFLOAD_MODES.some(item => item.id === rawOffload)
        const offloadMode = (validOffload
          ? rawOffload
          : (b.auto_offload === false ? 'none' : 'auto')) as NonNullable<StudioPreset['offload_mode']>
        entry.offload_mode = offloadMode
        const rawPrecision = String(b.h3_precision ?? 'bf16').trim()
        const validPrecisions = ['bf16', 'int8_encoder', 'int8_denoiser', 'int8_both', 'auto_int8'] as const
        entry.h3_precision = (validPrecisions.includes(rawPrecision as (typeof validPrecisions)[number])
          ? rawPrecision
          : 'bf16') as StudioPreset['h3_precision']
        entry.auto_offload = offloadMode !== 'none'
      } else {
        const hasComfyFields = Boolean(b.comfy || b.template || b.diffusion)
        const engine: 'diffusers' | 'comfyui' = b.engine === 'comfyui' || (b.engine !== 'diffusers' && hasComfyFields)
          ? 'comfyui'
          : 'diffusers'
        entry.engine = engine
        if (engine === 'comfyui') {
          const rawComfy = (b.comfy && typeof b.comfy === 'object' ? b.comfy : b) as Record<string, unknown>
          const tplId = String(rawComfy.template ?? COMFY_TEMPLATES[0]?.id ?? 'qwen_image_gguf').trim()
          const tpl = COMFY_TEMPLATES.find(item => item.id === tplId) ?? COMFY_TEMPLATES[0]
          const tplDef = tpl.defaults
          const samplerRaw = String(rawComfy.sampler ?? tplDef.sampler ?? '').trim()
          const schedulerRaw = String(rawComfy.scheduler ?? tplDef.scheduler ?? '').trim()
          const clipTypeRaw = String(rawComfy.clip_type ?? tpl.clip_type ?? '').trim()
          const denoiseVal = clampFloat(rawComfy.denoise, 1, 0, 1) ?? 1
          const linkStr = (val: unknown, fallback: string) => {
            if (typeof val === 'string') return val.trim()
            if (val && typeof val === 'object' && 'raw' in val && typeof (val as { raw?: unknown }).raw === 'string') {
              return String((val as { raw: string }).raw).trim()
            }
            return fallback
          }
          entry.comfy = {
            template: tpl.id,
            clip_type: CLIP_TYPES.includes(clipTypeRaw) ? clipTypeRaw : tpl.clip_type,
            diffusion: linkStr(rawComfy.diffusion, tplDef.diffusion ?? ''),
            text_encoder: linkStr(rawComfy.text_encoder, tplDef.text_encoder ?? ''),
            vae: linkStr(rawComfy.vae, tplDef.vae ?? ''),
            sampler: SAMPLERS.includes(samplerRaw) ? samplerRaw : tplDef.sampler,
            scheduler: SCHEDULERS.includes(schedulerRaw) ? schedulerRaw : tplDef.scheduler,
            denoise: denoiseVal,
          }
        } else {
          const rawModel = typeof b.model === 'string' && b.model.trim() ? b.model.trim() : DEFAULTS.image.model
          const parsedModel = parseModelRepository(rawModel, 'image', { builtinIds: MODELS.map(m => m.id) })
          if (!parsedModel.ok) return err(400, parsedModel.message)
          entry.model = parsedModel.value
        }
      }
      S.studioPresets = S.studioPresets.filter(
        item => item.id !== presetId && !(item.name === name && item.mode === mode),
      )
      S.studioPresets.unshift(entry)
      S.studioPresets = S.studioPresets.slice(0, 32)
      return ok({ ok: true, preset: entry, custom: S.studioPresets })
    }
    if (method === 'DELETE' && seg[1]) { S.studioPresets = S.studioPresets.filter(p => p.id !== seg[1]); return ok({ ok: true, custom: S.studioPresets }) }
  }
  if (head === 'llm') {
    const st = S.llm
    if (seg.length === 1 && method === 'GET') return ok(st)
    if (seg[1] === 'active' && method === 'POST') {
      const b = body<{ provider_id: string; model: string }>(raw)
      const p = st.providers.find(x => x.id === b.provider_id)
      if (!p) return err(404, '服务商不存在')
      if (!p.key_set || !p.models.includes(b.model)) return err(400, '请选择该服务商已保存的模型')
      st.active = { provider_id: p.id, model: b.model.trim() }
      return ok(st)
    }
    if (seg[1] === 'providers') {
      if (seg.length === 2 && method === 'POST') {
        const b = body<LlmProviderBody>(raw)
        if (!['openai', 'anthropic', 'gemini'].includes(b.kind)) return err(400, '类型只能是 OpenAI、Anthropic 或 Gemini')
        if (!b.name?.trim()) return err(400, '请填写名称')
        if (!/^https?:\/\/[^\s]+$/.test(b.base_url?.trim() || '')) return err(400, 'BASE_URL 需要以 http:// 或 https:// 开头')
        const old = b.id ? st.providers.find(x => x.id === b.id) : undefined
        if (b.id && !old) return err(404, '服务商不存在')
        if (!old && !b.api_key?.trim()) return err(400, '新服务商需要填写 API Key')
        const p: LlmProvider = {
          id: old?.id || uid('llm_'), kind: b.kind, name: b.name.trim(), base_url: b.base_url.trim().replace(/\/+$/, ''),
          key_set: !!(b.api_key?.trim() || old?.key_set), key_masked: b.api_key?.trim() ? maskKey(b.api_key.trim()) : old?.key_masked || '',
          enhanced_rewrite: b.enhanced_rewrite ?? old?.enhanced_rewrite ?? false, legacy_template: false,
          models: [...new Set(b.models ?? old?.models ?? [])], models_fetched_at: old?.models_fetched_at ?? null,
        }
        st.providers = old ? st.providers.map(x => x.id === p.id ? p : x) : [...st.providers, p]
        repairSelection(st)
        return ok(st)
      }
      const p = st.providers.find(x => x.id === seg[2])
      if (!p) return err(404, '服务商不存在')
      if (seg.length === 3 && method === 'DELETE') {
        st.providers = st.providers.filter(x => x.id !== p.id)
        repairSelection(st)
        return ok(st)
      }
      if (seg[3] === 'models' && method === 'POST') {
        if (!p.key_set) return err(400, '先填写 API Key')
        p.models = LLM_MODELS[p.kind]; p.models_fetched_at = sec()
        repairSelection(st)
        return ok(st)
      }
      if (seg[3] === 'test' && method === 'POST') {
        const m = body<{ model?: string }>(raw).model || p.models[0] || ''
        return ok({ ok: p.key_set, ms: 300 + Math.floor(Math.random() * 500), model: m, error: p.key_set ? '' : '没有 API Key' })
      }
    }
  }
  if (head === 'loras' && seg[1] === 'recent') {
    if (method === 'POST') rememberMockLora(body<Lora>(raw))
    return ok({ recent_loras: S.recentLoras })
  }
  if (head === 'loras' && seg[1] === 'check') {
    return ok({ checks: (body<{ loras: Lora[] }>(raw).loras || []).map(row => ({
      repo_id: row.repo_id, weight_name: row.weight_name, revision: row.revision || 'main',
      status: 'unknown', reason: '演示模式无法读取远端权重头',
    })) })
  }
  if (head === 'hf' && seg[1] === 'list-loras') {
    const repo = (body<{ repo_id: string }>(raw).repo_id || '').trim()
    if (!isRepositoryId(repo)) return err(400, '仓库 ID 应为 owner/repo')
    return ok({ files: [`${repo.split('/')[1]}.safetensors`, `${repo.split('/')[1]}_v2.safetensors`] })
  }

  if (head === 'colab') {
    if (seg[1] === 'status') return ok(S.colab)
    if (seg[1] === 'resources' && method === 'GET') {
      const instances = S.colab.authed ? S.colab.sessions : []
      const endpoint = q.get('endpoint') || instances[0]?.endpoint || null
      const card = instances.find(i => i.endpoint === endpoint)
      const report: ResourceReport = {
        state: !S.colab.authed ? 'not_connected' : card ? 'held' : endpoint ? 'released' : 'empty',
        instances, endpoint,
      }
      if (card) {
        const stage = S.running.find(j => j.runtime_endpoint === endpoint)?.stage ?? null
        const busy = stage === 'generating'
        const used = stage === 'downloading' || S.history.some(j => j.runtime_endpoint === endpoint)
        report.job_stage = stage
        report.reading = {
          status: 'online', kernel: busy ? 'busy' : used ? 'idle' : 'not_started', sampled_at: sec(),
          gpus: [{ name: card.gpu, utilization_percent: busy ? 82 : 0, used_bytes: (busy ? 28 : 0) * 2 ** 30, total_bytes: 40 * 2 ** 30 }],
          ram_used_bytes: (busy ? 12 : 2) * 2 ** 30, ram_total_bytes: 80 * 2 ** 30,
        }
      }
      return ok(report)
    }
    if (seg[1] === 'auth' && seg[2] === 'start') return ok({ auth_url: 'https://accounts.google.com/o/oauth2/v2/auth?mock=1' })
    if (seg[1] === 'auth' && seg[2] === 'complete') {
      const code = body<{ code: string }>(raw).code || ''
      if (code.length < 4) return err(400, '授权码不正确')
      S.colab = { ...S.colab, authed: true, ok: true, email: 'studio@example.com', balance: 128.4, checked_at: sec(), error: '' }
      log('Google Colab 授权完成'); return ok(S.colab)
    }
    if (seg[1] === 'auth' && seg[2] === 'logout') {
      S.colab = { ...S.colab, authed: false, email: '', balance: null, sessions: [], any_running: false, assignments_count: 0, checked_at: sec() }
      return ok({ ok: true })
    }
    if (seg[1] === 'hf-token') { const t = body<{ token: string }>(raw).token; if (t && !/^hf_/.test(t)) return err(400, 'HF Token 应以 hf_ 开头'); S.colab.hf_token_set = !!t; return ok({ ok: true }) }
    if (seg[1] === 'grab' && method === 'POST') {
      if (seg[2] === 'cancel') { stopGrab(); return ok({ ok: true }) }
      if (S.grab || S.phase === 'stopping' || S.running.length) return err(409, '算力或任务正在处理中', 'busy')
      const b = body<GrabOptions>(raw)
      if (!b.gpu_pool?.length) return err(400, '请先勾选要抢的卡')
      startGrab(b)
      return ok({ ok: true, ...b }, 202)
    }
  }
  if (head === 'proxy') {
    const px = S.proxy
    if (seg[1] === 'profiles' && method === 'POST') {
      const b = body<{ id?: string; label: string; url?: string }>(raw)
      const old = px.profiles.find(p => p.id === b.id)
      if (b.id && !old) return err(404, '代理线路不存在')
      if (!b.label?.trim() || (!old && !b.url)) return err(400, '请填写名称和地址')
      let masked = old?.masked || ''
      if (b.url) {
        try {
          const u = new URL(b.url)
          if (!['http:', 'https:', 'socks5:', 'socks5h:'].includes(u.protocol)) return err(400, '代理协议无效')
          masked = `${u.protocol}//${u.username || u.password ? '***@' : ''}${u.host}`
        } catch { return err(400, '代理地址无效') }
      }
      const p = { id: old?.id || uid('px_'), label: b.label.trim(), masked, hint: '', configured: true }
      if (!px.profiles.length) px.active = p.id
      px.profiles = old ? px.profiles.map(row => row.id === p.id ? p : row) : [...px.profiles, p]
      if (px.last_test?.profile === p.id) px.last_test = null
    } else if (seg[1] === 'profiles' && method === 'DELETE') {
      if (!px.profiles.some(p => p.id === seg[2])) return err(404, '代理线路不存在')
      px.profiles = px.profiles.filter(p => p.id !== seg[2])
      if (px.active === seg[2]) px.active = px.profiles[0]?.id || ''
      if (px.last_test?.profile === seg[2]) px.last_test = null
    } else if (seg[1] === 'test' && method === 'POST') {
      const id = body<{ profile?: string }>(raw).profile || px.active
      if (!px.profiles.some(p => p.id === id)) return err(404, '代理线路不存在')
      const t: ProxyTest = { profile: id, ok: true, loc: 'US', colo: 'EWR', ms: 260, at: sec(), error: '' }
      px.last_test = t
      return ok(t)
    } else if (seg.length === 1 && method === 'POST') {
      const id = body<{ active: string }>(raw).active
      if (id && !px.profiles.some(p => p.id === id)) return err(404, '代理线路不存在')
      px.active = id
    }
    return ok(px)
  }

  if (head === 'workflows') {
    if (seg[1] === 'agent') return agentRoute(method, seg.slice(2), raw, q)
    if (seg.length === 1 && method === 'GET') return ok({ builtin: BUILTIN_WF, custom: S.wfCustom, runs: S.runs.map(runSummary), step_catalog: STEP_CATALOG, ffmpeg_available: true })
    if (seg.length === 1 && method === 'POST') {
      const b = body<Partial<WfDef>>(raw)
      if (!b.name?.trim() || !b.steps?.length) return err(400, '模板需要名称和至少一个步骤')
      const steps = b.steps.map(step => step.config && typeof step.config === 'object' && 'asset_files' in step.config
        ? { ...step, config: { ...step.config, asset_files: [] } } : step)
      const check = validateWorkflowGraph(steps, STEP_CATALOG)
      if (!check.ok) return err(400, check.message)
      const wf: WfDef = { ...b, id: 'wf_' + uid(''), builtin: false, name: b.name, description: b.description || '', steps }
      S.wfCustom.unshift(wf); return ok({ ok: true, workflow: wf, custom: S.wfCustom })
    }
    if (seg[1] === 'runs') {
      if (seg.length === 2 && method === 'GET') return ok({ runs: S.runs.map(runSummary) })
      if (seg.length === 2 && method === 'POST') {
        const b = body<{ request_id?: string; workflow_id?: string; workflow?: Partial<WfDef>; topic?: string }>(raw)
        const existing = b.request_id && S.runs.find(r => r.id === `wr_${b.request_id}`)
        if (existing) return ok({ ok: true, run: existing }, 201)
        let wf: WfDef | undefined
        if (b.workflow?.steps) {
          if (!b.workflow.steps.length) return err(400, '工作流至少需要 1 个步骤')
          const check = validateWorkflowGraph(b.workflow.steps, STEP_CATALOG)
          if (!check.ok) return err(400, check.message)
          wf = { ...b.workflow, id: b.workflow.id || 'wf_' + uid(''), name: b.workflow.name || '自定义工作流', description: b.workflow.description || '', steps: b.workflow.steps }
        } else {
          wf = [...BUILTIN_WF, ...S.wfCustom].find(w => w.id === (b.workflow_id || 'builtin:agent-long-video'))
        }
        if (!wf) return err(400, `未找到工作流：${b.workflow_id}`)
        return ok({ ok: true, run: makeRun(wf, (b.topic ?? wf.default_topic ?? '').slice(0, 2000), b.request_id) }, 201)
      }
      const run = S.runs.find(r => r.id === seg[2])
      if (!run) return fail(404, 'not_found')
      if (seg.length === 3 && method === 'GET') return ok({ run })
      if (seg.length === 3 && method === 'PATCH') {
        const b = body<{ topic?: string; workflow?: WfDef; if_revision?: string }>(raw)
        if (run.status === 'running') return fail(409, 'running_locked')
        if (b.if_revision && b.if_revision !== run.editor_revision) {
          return fail(409, 'revision_conflict', undefined, { current_revision: run.editor_revision })
        }
        if (b.workflow) {
          if (!Array.isArray(b.workflow.steps) || !b.workflow.steps.length) {
            return err(400, '工作流至少需要 1 个步骤')
          }
          const check = validateWorkflowGraph(b.workflow.steps, STEP_CATALOG)
          if (!check.ok) return err(400, check.message)
        }
        if (b.topic != null) run.topic = b.topic
        if (b.workflow) {
          const old = run.step_states
          const prevVars = run.workflow.variables
          const nextWf: WfDef = {
            ...b.workflow,
            ...(b.workflow.variables === undefined && prevVars ? { variables: prevVars } : {}),
          }
          if (nextWf.variables && Object.keys(nextWf.variables).length === 0) {
            delete nextWf.variables
          }
          run.workflow = nextWf
          run.step_states = Object.fromEntries(b.workflow.steps.map(s => [s.id, old[s.id] || freshStates([s])[s.id]]))
        }
        bumpRunRevision(run)
        return ok({ ok: true, run })
      }
      if (seg.length === 3 && method === 'DELETE') {
        if (run.status === 'running') return fail(409, 'running_locked', '运行中不能删除')
        if (hasActiveTurnForScope(run.id)) return fail(409, 'session_busy')
        S.runs = S.runs.filter(item => item.id !== run.id)
        for (const asset of run.assets) {
          delete S.urls[asset.filename]
        }
        blobs.releasePrefix(`asset:${run.id}:`)
        for (const session of [...mockSessions.values()].filter(row => row.scope === run.id)) {
          conversations.delete(session.key)
          conversationRevisions.delete(session.key)
          chatImages.delete(session.key)
          mockSessions.delete(session.key)
          await persistChat(run.id, undefined, { deleted: session.key })
        }
        return ok({ ok: true })
      }
      const action = seg[3]
      if (action === 'shots' && method === 'GET') {
        const stepId = q.get('step_id')
        const steps = run.workflow.steps.filter(step => !stepId || step.id === stepId)
        if (stepId && !steps.length) return fail(404, 'not_found')
        return ok({ shots: steps.flatMap(step => mockShots(run, step)) })
      }
      if ((action === 'start' || action === 'resume') && method === 'POST') {
        const b = body<{ from_step_id?: string; single_step?: boolean; draft_only?: boolean; if_revision?: string }>(raw)
        if (b.if_revision && b.if_revision !== run.editor_revision) {
          return fail(409, 'revision_conflict', undefined, { current_revision: run.editor_revision })
        }
        if (b.draft_only && run.status !== 'draft') return err(409, '草稿已启动', 'state_conflict')
        if (S.runs.some(r => r.status === 'running')) return err(409, '已有工作流在运行', 'busy')
        const check = validateWorkflowGraph(run.workflow.steps, STEP_CATALOG)
        if (!check.ok) return err(400, check.message)
        driveRun(run, b.from_step_id, !!b.single_step); return ok({ ok: true, run }, 202)
      }
      if (action === 'cancel' && method === 'POST') {
        if (run.status === 'running' || run.status === 'paused') {
          run.status = 'canceled'; run.current_step_id = null; run.paused_step_id = ''; bumpRunRevision(run); wfLog(run, '已终止')
        }
        return ok({ ok: true, run })
      }
      if (action === 'steps' && seg[5] === 'retry' && method === 'POST') {
        const b = body<{ single_step?: boolean; if_revision?: string }>(raw)
        if (b.if_revision && b.if_revision !== run.editor_revision) {
          return fail(409, 'revision_conflict', undefined, { current_revision: run.editor_revision })
        }
        const check = validateWorkflowGraph(run.workflow.steps, STEP_CATALOG)
        if (!check.ok) return err(400, check.message)
        driveRun(run, seg[4], !!b.single_step); return ok({ ok: true, run }, 202)
      }
      if (action === 'steps' && seg[5] === 'shots' && seg[6] === 'rewrite' && method === 'POST') {
        const step = run.workflow.steps.find(item => item.id === seg[4])
        if (!step) return fail(404, 'not_found')
        const started = performance.now()
        const input = body<RewriteInput>(raw)
        const key = writingKey(run.id, input.conversation_key)
        if (!key) return fail(400, 'invalid_argument')
        const result = mockRewrite(run, step, input)
        if (typeof result === 'string') {
          recordMockUse('studio_rewrite_prompt', started, result)
          return fail(result === 'not_found' ? 404 : result === 'running_locked' ? 409 : 400, result)
        }
        activeRewrites.set(result.proposal_id, key)
        try {
          await new Promise(resolve => setTimeout(resolve, 450))
          recordMockUse('studio_rewrite_prompt', started, undefined, result.proposal_id)
          result.scope_key = key
          proposals.set(result.proposal_id, result)
          rememberWriting(run.id, 'workflow', result.target.instruction, result.after.map(row => row.text).join('\n'), [result], key)
          return ok(result)
        } finally { activeRewrites.delete(result.proposal_id) }
      }
      if (action === 'steps' && seg[5] === 'output' && (method === 'POST' || method === 'PATCH')) {
        const { shot_edits: edits } = body<{ shot_edits?: ShotEdit[] }>(raw)
        if (edits) {
          if (!Array.isArray(edits) || !edits.length) return fail(400, 'invalid_argument')
          const result = mockWrite(run, seg[4], edits, 'all')
          return 'status' in result ? result : ok(result)
        }
        const patch = body<{ output?: Record<string, unknown> }>(raw).output || body<Record<string, unknown>>(raw)
        const step = run.workflow.steps.find(item => item.id === seg[4])
        if (!step) return fail(404, 'not_found')
        if (run.status === 'running') return fail(409, 'running_locked')
        const state = run.step_states[step.id]
        state.output = { ...state.output, ...stampOutput(run, step, patch, false) }
        if (state.status === 'pending' || state.status === 'error') { state.status = 'done'; state.error = '' }
        bumpRunRevision(run)
        return ok({ ok: true, run })
      }
      if (action === 'assets' && method === 'POST') {
        if (!(raw instanceof Blob)) return err(400, '需要上传图片')
        const sid = q.get('step_id') || ''
        const hash = await crypto.subtle.digest('SHA-256', await raw.arrayBuffer())
        const fn = `upload_${run.id}_${sid}_${Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, '0')).join('')}.jpg`
        if (!S.urls[fn]) S.urls[fn] = blobs.register(raw, `asset:${run.id}:${fn}`)
        const asset = { filename: fn, bytes: raw.size }
        if (!run.assets.some(a => a.filename === fn)) run.assets.push(asset)
        const st = run.workflow.steps.find(s => s.id === sid)
        if (st?.type === 'asset_input') st.config.asset_files = [...new Set([...(st.config.asset_files || []), fn])]
        bumpRunRevision(run)
        return ok({ ok: true, filename: fn, asset, assets: run.assets })
      }
      if (action === 'assets' && seg[4] && method === 'DELETE') {
        const fn = seg[4]
        run.assets = run.assets.filter(a => a.filename !== fn)
        for (const st of run.workflow.steps) {
          if (st.type === 'asset_input') st.config.asset_files = (st.config.asset_files || []).filter((f: string) => f !== fn)
        }
        blobs.release(`asset:${run.id}:${fn}`)
        delete S.urls[fn]
        bumpRunRevision(run)
        return ok({ ok: true, assets: run.assets })
      }
    }
    if (seg.length === 2 && method === 'DELETE') { S.wfCustom = S.wfCustom.filter(w => w.id !== seg[1]); return ok({ ok: true, custom: S.wfCustom }) }
  }
  return err(404, `mock 未实现：${method} ${path}`)
}

export function mediaOf(key: string): string { return key === 'first' ? S.refs[0]?.url || '' : S.urls[key] || '' }

function clearMockVideo() {
  if (!S.video) return
  blobs.release(`video:${S.video.id}`)
  delete S.urls[S.video.id]
  S.video = null
}

function setMockVideo(url: string, source: string, bytes: number, duration: number, tmpOwner?: string) {
  if (!(duration >= 2 && duration <= 15)) {
    if (tmpOwner) blobs.release(tmpOwner)
    return err(400, '请选择 2–15 秒的 MP4 视频')
  }
  clearMockVideo()
  const id = 'v' + crypto.randomUUID().replaceAll('-', '')
  if (tmpOwner) blobs.transfer(tmpOwner, `video:${id}`)
  else blobs.replace(`video:${id}`, url)
  S.urls[id] = url
  S.video = { id, bytes, source, duration_s: duration }
  return ok({ references: refsReport() })
}

export async function boot() {
  const saved = await openChatHistory()
  for (const session of saved.sessions) mockSessions.set(session.key, session)
  for (const chat of saved.history) {
    conversations.set(chat.key, chat.rows)
    bumpConversationRev(chat.key)
    for (const op of chat.operations) mockOperations.set(op.operation_id, op)
    for (const row of chat.rows) for (const p of row.proposals ?? []) proposals.set(p.proposal_id, p)
  }
  for (const s of SEED_ROUNDS) {
    const url = makeArt({ w: s.w, h: s.h, seed: s.seed, label: s.kind === 'video' ? `${s.dur}s` : '', video: s.kind === 'video' })
    S.urls[s.id] = url
    S.rounds.push({
      id: s.id, kind: s.kind, prompt: s.prompt, model: s.model, created_at: sec() - Math.round(s.daysAgo * 86400),
      bytes: 1_100_000 + s.seed % 3_000_000, starred: s.starred, has_thumb: true, mtime: sec(),
      width: s.w, height: s.h, steps: s.kind === 'video' ? 30 : 35, cfg: 5, seed: s.seed, gpu: s.kind === 'video' ? 'H100' : 'A100',
      workflow: s.wf || null, num_frames: s.frames || null, media_duration_s: s.dur, negative: 'blurry, lowres, watermark, text',
    })
  }
  S.urls['seed-ref'] = makeArt({ w: 768, h: 1024, seed: 42, label: '' })
  S.refs = [{ id: 'refseed1', bytes: 310_000, source: 'upload', updated_at: sec() - 3600, url: S.urls['seed-ref'] }]
  S.urls['refseed1'] = S.urls['seed-ref']
  armIdle()
  log('ColabReel mock 后端已就绪（示例数据，不会产生真实费用）')
  log('Colab 已授权（studio@example.com），余额 128.4 CU，当前运行实例 1 台')
  setInterval(() => {
    if (S.idleDeadline && sec() > S.idleDeadline && !S.running.length && !S.queue.length && S.colab.any_running) {
      S.colab.sessions = []; syncColabMeta(); S.colab.rate_per_hour = 0; S.activeGpu = ''; S.phase = 'idle'; S.idleDeadline = null
      log('空闲到期，已自动释放 Colab 运行时')
    }
  }, 2000)
}

export const MOCK_CONFIG_GPUS = GPUS
export type { Lora }
