import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { createServer } from 'vite'

const nativeFetch = globalThis.fetch
const origin = new URL(process.argv[2])
assert.equal(origin.hostname, '127.0.0.1')

function assertErrorEnvelope(error, status, code) {
  assert.equal(error.status, status)
  assert.equal(error.code, code)
  assert.equal(typeof error.message, 'string')
  assert.ok(error.message.length > 0)
  assert.ok(error.details && typeof error.details === 'object' && !Array.isArray(error.details))
  return true
}

function assertRawEnvelope(body, code) {
  assert.deepEqual(Object.keys(body).sort(), ['code', 'details', 'error'])
  assert.equal(typeof body.error, 'string')
  assert.ok(body.error.length > 0)
  assert.equal(body.code, code)
  assert.ok(body.details && typeof body.details === 'object' && !Array.isArray(body.details))
}

async function checkClient() {
  const vite = await createServer({
    configFile: false, appType: 'custom',
    server: { middlewareMode: true, hmr: false, watch: null, ws: false },
  })
  try {
    const { api, media } = await vite.ssrLoadModule('/src/api/client.ts')
    let cookie
    globalThis.fetch = async (path, init = {}) => {
      const url = new URL(path, origin)
      assert.equal(url.origin, origin.origin)
      const headers = new Headers(init.headers)
      if (cookie) headers.set('Cookie', cookie)
      const res = await nativeFetch(url, { ...init, headers })
      if (res.headers.has('Set-Cookie')) cookie = res.headers.get('Set-Cookie').split(';')[0]
      return res
    }
    const unauth = await nativeFetch(new URL('/api/config', origin))
    assert.equal(unauth.status, 401)
    assertRawEnvelope(await unauth.json(), 'unauthorized')
    assert.equal('plugins' in api.wf, false)
    assert.equal((await api.login('contract-fixture')).ok, true)
    for (const retired of ['/legacy', '/login', '/logout']) {
      const res = await fetch(retired, { redirect: 'manual' })
      assert.equal(res.status, 404)
    }
    const pluginsRes = await fetch('/api/workflows/agent/plugins')
    assert.equal(pluginsRes.status, 404)
    assertRawEnvelope(await pluginsRes.json(), 'not_found')
    const badPreset = await fetch('/api/presets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'invalid' }),
    })
    assert.equal(badPreset.status, 400)
    assertRawEnvelope(await badPreset.json(), 'invalid_argument')
    const initialSettings = await api.wf.agentSettings()
    assert.equal(typeof initialSettings.auto_confirm, 'boolean')
    assert.equal(typeof initialSettings.auto_confirm_held_only, 'boolean')
    const updatedSettings = await api.wf.updateAgentSettings({ auto_confirm: true, auto_confirm_held_only: false })
    assert.equal(updatedSettings.auto_confirm, true)
    assert.equal(updatedSettings.auto_confirm_held_only, false)
    await api.wf.updateAgentSettings(initialSettings)
    assert.ok(Array.isArray((await api.rounds()).rounds))
    const catalog = (await api.wf.list()).step_catalog
    const port = (type, field) => catalog.find(node => node.type === type).input_ports[field]
    assert.deepEqual(port('video_gen', 'video_from').active_when, { field: 'workflow', equals: 'ref2va' })
    assert.deepEqual(port('video_stitch', 'clips_from').active_when, { field: 'clip_round_ids', empty: true })
    assert.equal(port('image_gen', 'ref_sources').active_when, null)

    const { workflow: template } = await api.wf.saveTemplate({ name: 'Reusable references', steps: [
      { id: 'refs', type: 'asset_input', config: { asset_files: ['run-local.png'], round_ids: ['007'] } },
      { id: 'image', type: 'image_gen', config: { ref_sources: ['refs'], runtime_endpoint: 'held-fixture' } },
    ] })
    const savedTemplate = (await api.wf.list()).custom.find(item => item.id === template.id)
    const { run: fromTemplate } = await api.wf.createRun({ workflow_id: template.id })
    for (const wf of [template, savedTemplate, fromTemplate.workflow]) {
      assert.deepEqual(wf.steps[0].config.asset_files, [])
      assert.deepEqual(wf.steps[0].config.round_ids, ['007'])
      assert.equal(wf.steps[1].config.runtime_endpoint, 'held-fixture')
    }
    assert.deepEqual(fromTemplate.assets, [])
    await api.wf.deleteRun(fromTemplate.id)
    await api.wf.deleteTemplate(template.id)

    const request_id = randomUUID().replaceAll('-', '')
    const payload = { request_id, topic: 'Harbour at dawn', workflow: {
      name: 'Harbour', steps: [{ id: 'scene', type: 'llm_script', config: { scene_count: 1 } }],
    } }
    const { run } = await api.wf.createRun(payload)
    assert.equal(run.status, 'draft')
    assert.equal(run.id, 'wr_' + request_id)
    assert.equal((await api.wf.createRun(payload)).run.id, run.id)
    assert.equal((await api.wf.run(run.id)).run.topic, payload.topic)
    await assert.rejects(api.wf.update(run.id, { topic: 'conflict', if_revision: 'outdated' }),
      error => assertErrorEnvelope(error, 409, 'revision_conflict') && !!error.details?.current_revision)
    assert.equal((await api.wf.run(run.id)).run.topic, payload.topic)
    async function collectTurnSse(expectedTurnId) {
      const controller = new AbortController()
      const res = await fetch('/api/events?topics=exchange&since=0', { signal: controller.signal })
      assert.equal(res.status, 200)
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
      const frames = []
      let buf = ''
      let dataLines = []
      try {
        while (true) {
          const { value, done } = await reader.read()
          if (!done) buf += value
          const lines = buf.split('\n')
          buf = done ? '' : (lines.pop() ?? '')
          for (const raw of lines) {
            const line = raw.replace(/\r$/, '')
            if (line === '') {
              if (dataLines.length) {
                const frame = JSON.parse(dataLines.join('\n'))
                dataLines = []
                if (frame.topic === 'exchange' && frame.data?.turn_id === expectedTurnId) {
                  frames.push(frame)
                  if (['done', 'error', 'stopped'].includes(frame.data.phase)) {
                    return { frames, terminal: frame.data }
                  }
                }
              }
            } else if (line.startsWith('data:')) {
              dataLines.push(line.slice(5).trim())
            }
          }
          if (done) break
        }
      } finally {
        controller.abort()
        await reader.cancel().catch(() => {})
      }
      throw new Error(`SSE ended before terminal frame for ${expectedTurnId}`)
    }

    async function runAcceptedTurn(body) {
      const accepted = await api.wf.agentTurn(body, new AbortController().signal)
      assert.equal(accepted.ok, true)
      assert.match(accepted.turn_id, /^[a-f0-9]{32}$/)
      assert.equal(accepted.session_key, body.conversation_key ?? body.run_id)
      assert.equal(accepted.scope, body.run_id)
      assert.ok(accepted.model.length > 0)
      const { frames, terminal } = await collectTurnSse(accepted.turn_id)
      return { accepted, frames, terminal, done: terminal.result }
    }

    const turn_id = randomUUID().replaceAll('-', '')
    const { accepted, frames, done } = await runAcceptedTurn({
      message: 'Inspect the current workflow', topic: run.topic,
      workflow: run.workflow, run_id: run.id, turn_id,
    })
    assert.equal(accepted.turn_id, turn_id)
    assert.equal(frames[0].data.phase, 'started')
    assert.equal(frames[0].data.exchange.origin, 'studio')
    assert.equal(frames.at(-1).data.phase, 'done')
    assert.ok(done.message.length > 0)
    assert.ok(frames.some(f => f.data.phase === 'delta' && f.data.event?.type === 'tool' && f.data.event.ok === true))
    assert.equal((await api.wf.stopTurn(run.id, turn_id)).stopped, false)
    const png = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP8zwACTGCSAQANHQEDgslx/wAAAABJRU5ErkJggg=='
    const image = { name: 'frame.png', data_url: 'data:image/png;base64,' + png }
    const imageTurnPost = (images, extra = {}) => api.wf.agentTurn({
      topic: run.topic, workflow: run.workflow, run_id: run.id, message: '', images, ...extra,
    }, new AbortController().signal)
    const imageTurn = async (images, extra = {}) => (await runAcceptedTurn({
      topic: run.topic, workflow: run.workflow, run_id: run.id, message: '', images, ...extra,
    })).done
    const pictured = await imageTurn([image])
    const [ref] = pictured.attachments
    assert.match(ref.id, /^[a-f0-9]{64}$/)
    assert.equal(ref.name, image.name)
    assert.equal(ref.size, Buffer.from(png, 'base64').length)
    const saved = (await api.wf.conversation(run.id)).exchanges.at(-1)
    assert.deepEqual(saved.attachments, [ref])
    assert.ok(!JSON.stringify(saved).includes(png))
    const imageUrl = media.chatImage(run.id, ref.id)
    const fetched = await fetch(imageUrl)
    assert.equal(fetched.headers.get('content-type'), 'image/png')
    assert.deepEqual(Buffer.from(await fetched.arrayBuffer()), Buffer.from(png, 'base64'))
    assert.deepEqual((await imageTurn([ref])).attachments, [ref])
    await assert.rejects(imageTurnPost([ref], { conversation_key: 'as_' + request_id }), e => assertErrorEnvelope(e, 400, 'media_invalid'))
    await assert.rejects(imageTurnPost([{ ...image, data_url: 'data:image/png;base64,AAAA' }]), e => assertErrorEnvelope(e, 400, 'media_invalid'))
    await assert.rejects(imageTurnPost(Array(5).fill(image)), e => assertErrorEnvelope(e, 400, 'invalid_argument'))
    await assert.rejects(api.wf.answerQuestion(run.id, {
      turn_id, request_id: 'expired-question', answers: [{ id: 'style', selected: [] }],
    }), error => assertErrorEnvelope(error, 409, 'revision_conflict') && error.details?.reason === 'question_expired')
    await assert.rejects(api.wf.retryOperation('op_' + request_id.slice(0, 24)), error => assertErrorEnvelope(error, 404, 'not_found'))
    const stageOperation = async idempotency_key => {
      const { done: turn } = await runAcceptedTurn({
        run_id: run.id, topic: run.topic, workflow: run.workflow,
        message: 'USE_CREATIVE_TOOL ' + JSON.stringify(['studio_generation', {
          op: 'submit_image', idempotency_key, spec: { prompt: '生成一张港口的图片' },
        }]),
      })
      assert.equal(turn.operations.length, 1)
      return turn.operations[0].operation_id
    }
    const operationId = await stageOperation(request_id)
    const lastTurn = (await api.wf.conversation(run.id, { sync: false })).exchanges.at(-1)
    assert.deepEqual(lastTurn.operation_ids, [operationId])
    assert.equal(lastTurn.operation_id, operationId)
    const syncRes = await api.wf.syncSession(run.id)
    assert.equal(typeof syncRes.synced, 'boolean')
    assert.ok(['synced', 'up_to_date', 'skipped_busy', 'unsupported', 'disconnected', 'not_found', 'epoch_reset'].includes(syncRes.status))
    const stageRev = randomUUID().replaceAll('-', '')
    const stageComposerRes = await api.wf.syncStageComposer({
      client: randomUUID().replaceAll('-', ''),
      workspace: 'image',
      revision: stageRev,
      claim: true,
      composer: {
        mode: 'image',
        revision: stageRev,
        prompt: 'Harbour stage sync',
        idea: '',
        negative: '',
        width: 768,
        height: 1152,
        steps: 30,
        cfg: 5,
        seed: -1,
        count: 1,
        loras: [],
        has_image: false,
      },
    })
    assert.equal(!!stageComposerRes.needs_snapshot, false)
    assert.equal(!!stageComposerRes.conflict, false)
    assert.equal('activateSession' in api.wf, false)
    assert.equal('syncComposer' in api.wf, false)
    const createdSess = await api.wf.createSession({ target: { kind: 'none' } })
    assert.match(createdSess.key, /^as_[a-f0-9]{32}$/)
    assert.deepEqual(createdSess.target, { kind: 'none', run_id: null, draft_id: null })
    const reboundSess = await api.wf.updateSessionTarget(createdSess.key, { kind: 'workflow_run', run_id: run.id })
    assert.equal(reboundSess.key, createdSess.key)
    assert.equal(reboundSess.target.kind, 'workflow_run')
    assert.equal(reboundSess.target.run_id, run.id)
    const globalList = await api.wf.sessions({ limit: 30 })
    assert.ok(globalList.sessions.some(item => item.key === createdSess.key && item.target.run_id === run.id))
    await api.wf.deleteConversation(createdSess.key)
    assert.equal((await api.wf.cancel(run.id)).run.status, 'draft')
    await api.wf.cancelOperation(operationId)
    await api.wf.deleteRun(run.id)
    await assert.rejects(api.wf.run(run.id), error => assertErrorEnvelope(error, 404, 'not_found'))
    console.log('FastAPI: client contract passed')
  } finally {
    globalThis.fetch = nativeFetch
    await vite.close()
  }
}

await checkClient()
