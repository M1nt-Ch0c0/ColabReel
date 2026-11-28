// Root-level Cordis bridge plugin loaded into `dsh --profile web`.
// Exposes an authenticated loopback HTTP API for ColabReel to drive turns,
// query models/plugins/skills, stream tool calls, and execute multimodal LLM calls.
import { timingSafeEqual } from 'node:crypto'
import { existsSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { createServer } from 'node:http'
import { join } from 'node:path'

export const name = 'colabreel-bridge'

const MAX_BODY_BYTES = 16 * 1024 * 1024

function detectImageMediaType(buf) {
  if (buf.length >= 8 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return 'image/png'
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return 'image/jpeg'
  if (buf.length >= 12 && buf.subarray(0, 4).toString('ascii') === 'RIFF' && buf.subarray(8, 12).toString('ascii') === 'WEBP') return 'image/webp'
  return null
}

function parseFrontmatterSkills(skillsDir) {
  if (!skillsDir || !existsSync(skillsDir)) return []
  const items = []
  for (const entry of readdirSync(skillsDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue
    const file = join(skillsDir, entry.name, 'SKILL.md')
    if (!existsSync(file)) continue
    try {
      const raw = readFileSync(file, 'utf8')
      const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/)
      let skillName = entry.name
      let description = ''
      if (match) {
        for (const line of match[1].split(/\r?\n/)) {
          const kv = line.match(/^([a-zA-Z0-9_-]+):\s*(.+)$/)
          if (!kv) continue
          const val = kv[2].trim().replace(/^['"]|['"]$/g, '')
          if (kv[1] === 'name') skillName = val
          if (kv[1] === 'description') description = val
        }
      }
      items.push({ name: skillName, description, source: 'colabreel' })
    } catch { /* ignore unreadable skill file */ }
  }
  return items
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = []
    let total = 0
    req.on('data', (part) => {
      total += part.length
      if (total > MAX_BODY_BYTES) {
        reject(Object.assign(Error('Body too large'), { status: 413 }))
        req.destroy()
        return
      }
      chunks.push(part)
    })
    req.on('error', reject)
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8')
      if (!raw.trim()) return resolve({})
      try {
        const value = JSON.parse(raw)
        if (!value || typeof value !== 'object' || Array.isArray(value)) {
          return reject(Object.assign(Error('JSON object required'), { status: 400 }))
        }
        resolve(value)
      } catch {
        reject(Object.assign(Error('Invalid JSON'), { status: 400 }))
      }
    })
  })
}

function sendJson(res, status, data) {
  const payload = Buffer.from(JSON.stringify(data), 'utf8')
  res.writeHead(status, {
    'Content-Type': 'application/json',
    'Content-Length': String(payload.length),
    'Cache-Control': 'no-store',
  })
  res.end(payload)
}

function extractTextContent(content) {
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) return ''
  return content.filter((part) => part?.type === 'text').map((part) => String(part.text || '')).join('')
}

function extractCacheUsage(usage) {
  if (!usage || typeof usage !== 'object') return null
  const hit = usage.cacheReadTokens ?? usage.cacheRead ?? usage.promptCacheHitTokens ?? usage.prompt_cache_hit_tokens
    ?? usage.prompt_tokens_details?.cached_tokens ?? usage.input_tokens_details?.cached_tokens
  if (typeof hit !== 'number') return null
  const explicitMiss = usage.promptCacheMissTokens ?? usage.prompt_cache_miss_tokens ?? usage.uncachedInputTokens
  if (typeof explicitMiss === 'number') return { hit, miss: explicitMiss }
  if (typeof usage.cacheReadTokens === 'number' && typeof usage.inputTokens === 'number') {
    return { hit, miss: usage.inputTokens }
  }
  if (typeof usage.cacheRead === 'number' && typeof usage.input === 'number') {
    return { hit, miss: usage.input }
  }
  const prompt = usage.promptTokens ?? usage.prompt_tokens
  if (typeof prompt === 'number') return { hit, miss: Math.max(0, prompt - hit) }
  return { hit, miss: typeof usage.cacheWrite === 'number' ? usage.cacheWrite : 0 }
}

async function notifyStudioReady(port) {
  const base = process.env.STUDIO_TOOL_URL
  const token = process.env.STUDIO_TOOL_TOKEN
  if (!base || !token) return
  for (let attempt = 0; attempt < 10; attempt++) {
    try {
      const res = await fetch(new URL('/ready', base), {
        method: 'POST',
        headers: {
          Authorization: 'Bearer ' + token,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ port, pid: process.pid }),
      })
      if (res.ok) return
    } catch { /* retry briefly while Studio initializes */ }
    await new Promise((r) => setTimeout(r, 250))
  }
}

const TURN_EPOCH_KEY = Symbol.for('colabreel.sessionTurnEpoch')
const sessionTurnEpochs = globalThis[TURN_EPOCH_KEY] ?? (globalThis[TURN_EPOCH_KEY] = new Map())

export async function apply(ctx, config = {}) {
  const expectedAuth = Buffer.from('Bearer ' + (process.env.STUDIO_DSH_BRIDGE_TOKEN || process.env.STUDIO_TOOL_TOKEN || ''))
  const activeTurnAborts = new Set()
  const deferredModelBySession = new Map()
  let activeLlmCount = 0
  const offTurnEpoch = ctx.root.on('session/event', (session, ev) => {
    if (ev?.type === 'turn/end' && session?.id) {
      sessionTurnEpochs.set(session.id, (sessionTurnEpochs.get(session.id) || 0) + 1)
    }
  })

  function isAuthorized(req) {
    const received = Buffer.from(req.headers.authorization ?? '')
    return expectedAuth.length > 7 && received.length === expectedAuth.length && timingSafeEqual(received, expectedAuth)
  }

  async function buildStatus() {
    const sc = ctx.root.get('sessionController')
    const dm = ctx.root.get('agentDefaultModel')
    const ap = ctx.root.get('agentPresets')
    const pm = ctx.root.get('pluginManager')
    const llm = ctx.root.get('llm')

    const catalog = sc ? await sc.modelCatalog() : { default: null, routableProviders: [], groups: [], failures: [] }
    const defaultModel = dm?.currentSelection?.() ?? catalog?.default ?? null
    const routableSet = new Set(Array.isArray(catalog?.routableProviders) ? catalog.routableProviders : [])

    let routable = !!(defaultModel?.provider && defaultModel?.model && routableSet.has(defaultModel.provider))
    if (routable && llm) {
      try {
        await llm.resolveCallConfig({ provider: defaultModel.provider, model: defaultModel.model })
      } catch {
        routable = false
      }
    }

    const presets = ap ? await ap.list() : []
    const rawBundles = pm ? await pm.listBundles().catch(() => []) : []
    const plugins = []
    for (const bundle of Array.isArray(rawBundles) ? rawBundles : []) {
      // Surface installed/optional/third-party bundles and colabreel-dsh-plugin cleanly; omit internal @deepseek-ai/dsh-* core layers.
      const name = String(bundle?.name || '')
      if (!name) continue
      if (name.startsWith('@deepseek-ai/dsh-') && !bundle.installed) continue
      const descObj = bundle.meta?.description ?? bundle.description
      const desc = typeof descObj === 'string' ? descObj : (descObj?.zh || descObj?.en || '')
      const titleObj = bundle.meta?.title
      const title = typeof titleObj === 'string' ? titleObj : (titleObj?.zh || titleObj?.en || name)
      plugins.push({
        name,
        title,
        version: String(bundle.version || ''),
        description: String(desc || ''),
        enabled: bundle.enabled !== false,
        installed: !!bundle.installed,
        official: !!bundle.official,
        removable: !!bundle.removable,
      })
    }

    const skills = parseFrontmatterSkills(config.skillsDir)
    const agents = ctx.root.get('agents')
    const agentList = agents ? agents.list() : []
    const busy = activeTurnAborts.size > 0 || activeLlmCount > 0 || agentList.some((a) => a.status !== 'idle')
    for (const agent of agentList) {
      const listFn = agent?.ctx?.get?.('skills')?.list
      if (!listFn) continue
      try {
        for (const sk of await listFn()) {
          if (!sk?.name || skills.some((item) => item.name === sk.name)) continue
          skills.push({
            name: sk.name,
            description: String(sk.description || ''),
            source: String(sk.source || sk.provider || 'dsh'),
          })
        }
      } catch { /* ignore */ }
    }

    return {
      ready: !!(sc && llm && dm),
      pid: process.pid,
      preset: 'colabreel',
      busy,
      default_model: defaultModel,
      routable,
      groups: catalog?.groups ?? [],
      routable_providers: [...routableSet],
      presets,
      plugins,
      skills,
    }
  }

  async function handleStatus(_req, res) {
    sendJson(res, 200, await buildStatus())
  }

  async function handleSelectModel(req, res) {
    const body = await readJsonBody(req)
    const provider = typeof body.provider === 'string' ? body.provider.trim() : ''
    const model = typeof body.model === 'string' ? body.model.trim() : ''
    if (!provider || !model) {
      return sendJson(res, 400, { code: 'invalid_argument', error: 'provider and model are required' })
    }
    const llm = ctx.root.get('llm')
    const dm = ctx.root.get('agentDefaultModel')
    const agents = ctx.root.get('agents')
    if (!llm || !dm) {
      return sendJson(res, 503, { code: 'internal_error', error: 'dsh model service unavailable' })
    }
    try {
      await llm.resolveCallConfig({ provider, model })
    } catch (err) {
      return sendJson(res, 400, { code: 'model_unconfigured', error: String(err?.message || err) })
    }
    const selection = {
      provider,
      model,
      ...(typeof body.reasoningEffort === 'string' && body.reasoningEffort ? { reasoningEffort: body.reasoningEffort } : {}),
    }
    await dm.saveSelection(selection)
    if (agents) {
      for (const agent of agents.list()) {
        const agentSid = agent.sessionId ?? agent.id ?? agent.session?.id
        if (agent.status === 'idle') {
          if (agentSid) deferredModelBySession.delete(agentSid)
          try { agent.model.select(selection) } catch { /* ignore */ }
        } else if (agentSid) {
          deferredModelBySession.set(agentSid, selection)
          agent.whenIdle?.().then(() => {
            if (deferredModelBySession.get(agentSid) !== selection || agent.status !== 'idle') return
            deferredModelBySession.delete(agentSid)
            try { agent.model.select(selection) } catch { /* ignore */ }
          }).catch(() => {})
        }
      }
    }
    sendJson(res, 200, await buildStatus())
  }

  async function handleStop(req, res) {
    const body = await readJsonBody(req)
    const sessionId = typeof body.session_id === 'string' ? body.session_id : ''
    const agents = ctx.root.get('agents')
    const agent = sessionId && agents ? agents.get(sessionId) : null
    if (!agent) {
      res.writeHead(409).end()
      return
    }
    if (agent.status === 'idle') {
      return sendJson(res, 200, { state: 'idle' })
    }
    if (agent.status === 'running') {
      agent.cancel({ kind: 'user' })
      res.writeHead(204).end()
      return
    }
    res.writeHead(409).end()
  }

  async function handleForget(req, res) {
    const body = await readJsonBody(req)
    const sessionId = typeof body.session_id === 'string' ? body.session_id.trim() : ''
    if (!sessionId || !/^[A-Za-z0-9_-]{1,128}$/.test(sessionId)) {
      return sendJson(res, 200, { ok: true })
    }
    deferredModelBySession.delete(sessionId)
    sessionTurnEpochs.delete(sessionId)
    const agents = ctx.root.get('agents')
    const ss = ctx.root.get('sessions')
    const sp = ctx.root.get('sessionPersistence')
    const sq = ctx.root.get('sessionQuery')
    const wr = ctx.root.get('workspaceRegistry')
    const agent = agents?.get?.(sessionId)
    if (agent?.status === 'running') {
      agent.cancel({ kind: 'user' })
      await Promise.race([agent.whenIdle().catch(() => {}), new Promise((r) => setTimeout(r, 1500))])
    }
    const aEntry = agents?.store?.get?.(sessionId)
    const sEntry = ss?.store?.get?.(sessionId)
    if (aEntry) agents.detachEntered?.(aEntry)
    if (sEntry) ss.detachEntered?.(sEntry)
    const handles = new Set()
    const wh = sp?.tracker?.writers?.get?.(sessionId)
    const ph = sp?.tracker?.pending?.get?.(sessionId)
    if (wh) handles.add(wh)
    if (ph) handles.add(ph)
    for (const h of handles) {
      await sp?.releaseHandle?.(h)?.catch?.(() => {})
    }
    await sp?.tracker?.release?.(sessionId)?.catch?.(() => {})
    sp?.coldLogMemo?.delete?.(sessionId)
    const dshHome = process.env.DSH_HOME
    if (dshHome) {
      const sessionsRoot = join(dshHome, 'sessions')
      if (existsSync(sessionsRoot)) {
        for (const proj of readdirSync(sessionsRoot)) {
          rmSync(join(sessionsRoot, proj, sessionId), { recursive: true, force: true })
        }
      }
      rmSync(join(dshHome, 'storages', 'session_projcache', 'sessions', `${sessionId}.json`), { force: true })
    }
    await sq?._deleteSession?.(sessionId)?.catch?.(() => {})
    wr?.stopSessionActivity?.(sessionId)
    sendJson(res, 200, { ok: true })
  }

  async function handleLlm(req, res) {
    const body = await readJsonBody(req)
    activeLlmCount += 1
    try {
      const llm = ctx.root.get('llm')
      const dm = ctx.root.get('agentDefaultModel')
      const att = ctx.root.get('attachments')
      if (!llm || !dm) {
        return sendJson(res, 503, { code: 'internal_error', error: 'dsh llm service unavailable' })
      }
      const selection = dm.currentSelection()
      const provider = (typeof body.provider === 'string' && body.provider.trim()) || selection?.provider || ''
      const model = (typeof body.model === 'string' && body.model.trim()) || selection?.model || ''
      if (!provider || !model) {
        return sendJson(res, 400, { code: 'model_unconfigured', error: '尚未配置可用模型，请先在 dsh-web 模型设置中完成配置' })
      }
      try {
        await llm.resolveCallConfig({ provider, model })
      } catch (err) {
        return sendJson(res, 400, { code: 'model_unconfigured', error: String(err?.message || err) })
      }

      const inputMessages = Array.isArray(body.messages) ? body.messages : []
      const images = Array.isArray(body.images) ? body.images : []
      let systemPrompt = typeof body.system_prompt === 'string' ? body.system_prompt : ''
      const formatted = []
      for (const msg of inputMessages) {
        if (!msg || typeof msg !== 'object') continue
        if (msg.role === 'system') {
          const text = extractTextContent(msg.content)
          if (text) systemPrompt = systemPrompt ? `${systemPrompt}\n\n${text}` : text
          continue
        }
        if (msg.role !== 'user' && msg.role !== 'assistant') continue
        const parts = []
        if (typeof msg.content === 'string') {
          if (msg.content) parts.push({ type: 'text', text: msg.content })
        } else if (Array.isArray(msg.content)) {
          for (const item of msg.content) {
            if (item?.type === 'text' && item.text) parts.push({ type: 'text', text: String(item.text) })
          }
        }
        formatted.push({ role: msg.role, content: parts })
      }

      if (images.length > 0) {
        if (!att) return sendJson(res, 503, { code: 'internal_error', error: 'attachments service unavailable' })
        let target = [...formatted].reverse().find((m) => m.role === 'user')
        if (!target) {
          target = { role: 'user', content: [] }
          formatted.push(target)
        }
        for (const img of images) {
          const b64 = typeof img?.data_b64 === 'string' ? img.data_b64 : ''
          if (!b64) continue
          const buf = Buffer.from(b64, 'base64')
          const mediaType = detectImageMediaType(buf)
          if (!mediaType) continue
          const saved = await att.saveImage({ data: buf, mediaType })
          if (img.label) target.content.push({ type: 'text', text: `${img.label}:` })
          target.content.push({ type: 'image', attachment: saved })
        }
      }

      if (formatted.length === 0) {
        return sendJson(res, 400, { code: 'invalid_argument', error: 'messages required' })
      }

      const ac = new AbortController()
      const onClose = () => {
        if (!res.writableFinished) ac.abort()
      }
      res.on('close', onClose)
      try {
        let text = ''
        let finishReason = 'stop'
        let failure = null
        const stream = llm.stream({
          provider,
          model,
          maxTokens: Number.isInteger(body.max_tokens) && body.max_tokens > 0 ? body.max_tokens : 8192,
          ...(typeof body.temperature === 'number' ? { temperature: body.temperature } : {}),
          ...(systemPrompt ? { systemPrompt } : {}),
          messages: formatted,
          signal: ac.signal,
        })
        for await (const chunk of stream) {
          if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') {
            text += chunk.text
          } else if (chunk?.type === 'finish') {
            finishReason = chunk.reason?.kind ?? finishReason
            if (chunk.reason?.kind === 'error') {
              failure = chunk.reason.failure ?? { message: 'Model stream error' }
            }
          }
        }
        if (failure) {
          return sendJson(res, 502, {
            code: failure.code === 'MISSING_CREDENTIAL' ? 'model_unconfigured' : 'model_error',
            error: String(failure.message || 'Model call failed'),
          })
        }
        sendJson(res, 200, { text, model, provider, finish_reason: finishReason })
      } finally {
        res.off('close', onClose)
      }
    } finally {
      activeLlmCount = Math.max(0, activeLlmCount - 1)
    }
  }

  async function handleTurn(req, res) {
    const body = await readJsonBody(req)
    const sc = ctx.root.get('sessionController')
    const llm = ctx.root.get('llm')
    if (!sc || !llm) {
      return sendJson(res, 503, { code: 'internal_error', error: 'dsh sessionController unavailable' })
    }
    const sessionId = typeof body.session_id === 'string' ? body.session_id.trim() : ''
    const turnId = typeof body.turn_id === 'string' && body.turn_id.trim() ? body.turn_id.trim() : `turn_${Date.now()}`
    const rawMessage = typeof body.message === 'string' ? body.message : ''
    if (!sessionId || !rawMessage.trim()) {
      return sendJson(res, 400, { code: 'invalid_argument', error: 'session_id and message required' })
    }

    let resolved = await sc.resolveAgent(sessionId)
    let sessionState = 'reused'
    if (resolved?.error) {
      if (resolved.error.code !== 'session/not-found') {
        return sendJson(res, 500, {
          code: 'internal_error',
          error: String(resolved.error.message || resolved.error.code || 'resolveAgent failed'),
        })
      }
      sessionState = 'new'
      const created = await sc.create({
        sessionId,
        agentPreset: typeof body.preset === 'string' && body.preset ? body.preset : 'colabreel',
      })
      if (created?.error) {
        return sendJson(res, 500, {
          code: 'internal_error',
          error: String(created.error.message || created.error.code || 'create session failed'),
        })
      }
      resolved = await sc.resolveAgent(sessionId)
      if (resolved?.error) {
        return sendJson(res, 500, {
          code: 'internal_error',
          error: String(resolved.error.message || resolved.error.code || 'resolveAgent after create failed'),
        })
      }
    }

    const agent = resolved?.agent ?? ctx.root.get('agents')?.get(sessionId)
    if (!agent) {
      return sendJson(res, 500, { code: 'internal_error', error: 'Agent instance unavailable' })
    }
    if (agent.status !== 'idle') {
      return sendJson(res, 409, { code: 'busy', error: 'Session is busy' })
    }

    if (typeof body.provider === 'string' && body.provider && typeof body.model === 'string' && body.model) {
      deferredModelBySession.delete(sessionId)
      try {
        await llm.resolveCallConfig({ provider: body.provider, model: body.model })
        agent.model.select({ provider: body.provider, model: body.model })
      } catch (err) {
        return sendJson(res, 400, { code: 'model_unconfigured', error: String(err?.message || err) })
      }
    } else {
      const pending = deferredModelBySession.get(sessionId)
      deferredModelBySession.delete(sessionId)
      const dmSelection = ctx.root.get('agentDefaultModel')?.currentSelection?.()
      const target = pending ?? (dmSelection?.provider && dmSelection?.model ? dmSelection : null)
      let current = agent.model.current()
      if (target && (
        current?.provider !== target.provider
        || current?.model !== target.model
        || (target.reasoningEffort || '') !== (current?.reasoningEffort || '')
      )) {
        try {
          await llm.resolveCallConfig({ provider: target.provider, model: target.model })
          agent.model.select(target)
          current = agent.model.current()
        } catch (err) {
          return sendJson(res, 400, { code: 'model_unconfigured', error: String(err?.message || err) })
        }
      }
      if (!current?.provider || !current?.model) {
        return sendJson(res, 400, { code: 'model_unconfigured', error: '尚未配置可用模型' })
      }
      try {
        await llm.resolveCallConfig({ provider: current.provider, model: current.model })
      } catch (err) {
        return sendJson(res, 400, { code: 'model_unconfigured', error: String(err?.message || err) })
      }
    }

    let promptText = rawMessage
    if (sessionState === 'new' && Array.isArray(body.history) && body.history.length > 0) {
      promptText = '本编辑器先前的对话记录：\n' + JSON.stringify(body.history) + '\n用户当前请求：\n' + promptText
    }
    if (typeof body.context_note === 'string' && body.context_note.trim()) {
      promptText = `[当前界面上下文] ${body.context_note.trim()}\n\n${promptText}`
    }

    res.writeHead(200, {
      'Content-Type': 'application/x-ndjson',
      'Cache-Control': 'no-store',
      'X-Accel-Buffering': 'no',
    })
    const writeEvent = (ev) => {
      if (!res.writableEnded && !res.destroyed) {
        res.write(JSON.stringify(ev) + '\n')
      }
    }

    const activeModel = agent.model.current()
    writeEvent({ type: 'session', state: sessionState, process_id: process.pid, model: activeModel?.model || '' })

    let answer = ''
    let failed = false
    let errorMessage = ''
    let turnEndReason = ''
    let settled = false
    const pendingCalls = new Map()
    const ac = new AbortController()
    activeTurnAborts.add(ac)
    const timeoutSeconds = typeof body.timeout_seconds === 'number' && Number.isFinite(body.timeout_seconds) && body.timeout_seconds > 0
      ? body.timeout_seconds
      : 180
    let timedOut = false
    const deadlineTimer = setTimeout(() => {
      if (settled) return
      timedOut = true
      ac.abort()
      if (agent.status === 'running') agent.cancel({ kind: 'timeout' })
    }, Math.max(100, Math.round(timeoutSeconds * 1000)))
    deadlineTimer.unref?.()

    const offEvent = ctx.root.on('session/event', (session, ev) => {
      if (settled || session?.id !== sessionId || !ev) return
      const kind = ev.type
      const data = ev.data || {}
      if (kind === 'agent/error' || kind === 'session/error' || kind === 'turn/error') {
        failed = true
        errorMessage = String(data?.message || data?.error?.message || 'model_error')
      } else if (kind === 'turn/end') {
        turnEndReason = String(data?.reason?.kind || '')
        if (turnEndReason === 'error' && !errorMessage) {
          errorMessage = String(data?.reason?.message || data?.reason?.error?.message || 'model_error')
        }
      } else if (kind === 'assistant/message') {
        const message = data.message || {}
        answer = extractTextContent(message.content)
        const usage = extractCacheUsage(message.usage || data.usage)
        if (usage) writeEvent({ type: 'usage', hit: usage.hit, miss: usage.miss })
      } else if (kind === 'tool/call') {
        const callId = data.callId
        const toolName = data.name
        if (typeof toolName === 'string' && typeof callId === 'string') {
          let args = data.args ?? data.arguments
          if (typeof args === 'string') {
            try { args = JSON.parse(args) } catch { args = null }
          }
          pendingCalls.set(callId, { name: toolName, args })
          writeEvent({ type: 'tool_call', name: toolName, call_id: callId, args })
        }
      } else if (kind === 'tool/result') {
        const msg = data.message || {}
        const callId = msg.toolCallId
        const tracked = pendingCalls.get(callId)
        if (tracked) {
          pendingCalls.delete(callId)
          writeEvent({
            type: 'tool_result',
            name: tracked.name,
            args: tracked.args,
            call_id: callId,
            ok: !msg.isError,
          })
        }
      }
    })

    const onClose = () => {
      if (!settled && !res.writableFinished) {
        ac.abort()
        if (agent.status === 'running') agent.cancel({ kind: 'user' })
      }
    }
    res.on('close', onClose)

    try {
      const promptRes = await sc.prompt({
        sessionId,
        requestId: turnId,
        mode: 'queue',
        content: [{ type: 'text', text: promptText }],
      }, ac.signal)
      if (promptRes?.error) {
        failed = true
        errorMessage = String(promptRes.error.message || promptRes.error.code || 'prompt failed')
      } else {
        let graceTimer = null
        await Promise.race([
          agent.whenIdle(),
          new Promise((resolve) => {
            const arm = () => {
              if (timedOut && !graceTimer) {
                graceTimer = setTimeout(resolve, 2500)
                graceTimer.unref?.()
              }
            }
            if (timedOut) arm()
            else ac.signal.addEventListener('abort', arm, { once: true })
          }),
        ])
        if (graceTimer) clearTimeout(graceTimer)
      }
      settled = true
      if (timedOut) {
        writeEvent({ type: 'error', code: 'turn_timeout', message: '本轮对话超时，已自动停止' })
      } else if (ac.signal.aborted || turnEndReason === 'cancelled') {
        writeEvent({ type: 'error', code: 'turn_stopped', message: '已停止生成' })
      } else if (failed || turnEndReason === 'error') {
        writeEvent({ type: 'error', code: 'model_error', message: errorMessage || '助手未完成' })
      } else {
        writeEvent({ type: 'done', message: answer })
      }
    } catch (err) {
      settled = true
      const code = timedOut
        ? 'turn_timeout'
        : ((ac.signal.aborted || turnEndReason === 'cancelled') ? 'turn_stopped' : 'model_error')
      writeEvent({ type: 'error', code, message: String(err?.message || err) })
    } finally {
      clearTimeout(deadlineTimer)
      settled = true
      activeTurnAborts.delete(ac)
      res.off('close', onClose)
      offEvent()
      if (!res.writableEnded) res.end()
    }
  }

  const server = createServer(async (req, res) => {
    if (!isAuthorized(req)) {
      res.writeHead(403).end()
      return
    }
    try {
      const path = new URL(req.url || '/', 'http://127.0.0.1').pathname
      if (req.method === 'GET' && path === '/status') return await handleStatus(req, res)
      if (req.method === 'POST' && path === '/model') return await handleSelectModel(req, res)
      if (req.method === 'POST' && path === '/turn') return await handleTurn(req, res)
      if (req.method === 'POST' && path === '/stop') return await handleStop(req, res)
      if (req.method === 'POST' && path === '/forget') return await handleForget(req, res)
      if (req.method === 'POST' && path === '/llm') return await handleLlm(req, res)
      sendJson(res, 404, { code: 'not_found', error: 'Not found' })
    } catch (err) {
      const status = Number.isInteger(err?.status) ? err.status : 500
      if (!res.headersSent) sendJson(res, status, { code: 'internal_error', error: String(err?.message || err) })
      else if (!res.writableEnded) res.end()
    }
  })

  ctx.on('dispose', () => {
    offTurnEpoch()
    for (const ac of activeTurnAborts) ac.abort()
    activeTurnAborts.clear()
    server.closeAllConnections()
    server.close()
  })

  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  const port = server.address().port
  // Notify Studio once core services are mounted (ready event or short poll).
  let notified = false
  const tryReady = () => {
    if (notified) return true
    if (ctx.root.get('sessionController') && ctx.root.get('llm') && ctx.root.get('agentDefaultModel')) {
      notified = true
      void notifyStudioReady(port)
      return true
    }
    return false
  }
  ctx.on('ready', () => { void notifyStudioReady(port); notified = true })
  if (!tryReady()) {
    const timer = setInterval(() => {
      if (tryReady()) clearInterval(timer)
    }, 50)
    timer.unref()
  }
}
