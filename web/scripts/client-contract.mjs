import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { setTimeout as delay } from 'node:timers/promises'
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

async function checkClient(mock) {
  const vite = await createServer({
    configFile: false, appType: 'custom', define: { __MOCK__: JSON.stringify(mock) },
    server: { middlewareMode: true, hmr: false, watch: null, ws: false },
  })
  try {
    const { api, installMock, media, mockMedia } = await vite.ssrLoadModule('/src/api/client.ts')
    if (mock) {
      const { handle, chatImageUrl } = await vite.ssrLoadModule('/src/mock/server.ts')
      mockMedia.chatImage = chatImageUrl
      installMock(async (...args) => structuredClone(await handle(...args)))
    } else {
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
    }
    assert.equal('plugins' in api.wf, false)
    assert.equal((await api.login('contract-fixture')).ok, true)
    if (!mock) {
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
    }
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
    const events = []
    const turn_id = randomUUID().replaceAll('-', '')
    const done = await api.wf.agentTurn({ message: 'Inspect the current workflow', topic: run.topic,
      workflow: run.workflow, run_id: run.id, turn_id }, new AbortController().signal, event => events.push(event))
    assert.equal(events[0].type, 'started')
    assert.equal(events.at(-1).type, 'done')
    assert.ok(done.message.length > 0)
    assert.ok(events.some(event => event.type === 'tool' && event.ok === true))
    assert.equal((await api.wf.stopTurn(run.id, turn_id)).stopped, false)
    const png = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP8zwACTGCSAQANHQEDgslx/wAAAABJRU5ErkJggg=='
    const image = { name: 'frame.png', data_url: 'data:image/png;base64,' + png }
    const imageTurn = (images, extra = {}) => api.wf.agentTurn({ topic: run.topic, workflow: run.workflow,
      run_id: run.id, message: '', images, ...extra }, new AbortController().signal, () => {})
    const pictured = await imageTurn([image])
    const [ref] = pictured.attachments
    assert.match(ref.id, /^[a-f0-9]{64}$/)
    assert.equal(ref.name, image.name)
    assert.equal(ref.size, Buffer.from(png, 'base64').length)
    const saved = (await api.wf.conversation(run.id)).exchanges.at(-1)
    assert.deepEqual(saved.attachments, [ref])
    assert.ok(!JSON.stringify(saved).includes(png))
    const imageUrl = media.chatImage(run.id, ref.id)
    const fetched = mock ? await nativeFetch(imageUrl) : await fetch(imageUrl)
    assert.equal(fetched.headers.get('content-type'), 'image/png')
    assert.deepEqual(Buffer.from(await fetched.arrayBuffer()), Buffer.from(png, 'base64'))
    assert.deepEqual((await imageTurn([ref])).attachments, [ref])
    await assert.rejects(imageTurn([ref], { conversation_key: 'as_' + request_id }), e => assertErrorEnvelope(e, 400, 'media_invalid'))
    await assert.rejects(imageTurn([{ ...image, data_url: 'data:image/png;base64,AAAA' }]), e => assertErrorEnvelope(e, 400, 'media_invalid'))
    await assert.rejects(imageTurn(Array(5).fill(image)), e => assertErrorEnvelope(e, 400, 'invalid_argument'))
    await assert.rejects(api.wf.answerQuestion(run.id, {
      turn_id, request_id: 'expired-question', answers: [{ id: 'style', selected: [] }],
    }), error => assertErrorEnvelope(error, 409, 'revision_conflict') && error.details?.reason === 'question_expired')
    await assert.rejects(api.wf.retryOperation('op_' + request_id.slice(0, 24)), error => assertErrorEnvelope(error, 404, 'not_found'))
    const stageOperation = async idempotency_key => {
      const turn = await api.wf.agentTurn({ run_id: run.id, topic: run.topic, workflow: run.workflow,
        message: 'USE_CREATIVE_TOOL ' + JSON.stringify(['studio_generation', {
          op: 'submit_image', idempotency_key, spec: { prompt: '生成一张港口的图片' },
        }]) }, new AbortController().signal, () => {})
      assert.equal(turn.operations.length, 1)
      return turn.operations[0].operation_id
    }
    const operationId = await stageOperation(request_id)
    const lastTurn = (await api.wf.conversation(run.id)).exchanges.at(-1)
    assert.deepEqual(lastTurn.operation_ids, [operationId])
    assert.equal(lastTurn.operation_id, operationId)
    assert.equal((await api.wf.cancel(run.id)).run.status, 'draft')
    if (mock) {
      const { colab } = await api.status(0)
      const [a, b] = colab.sessions
      assert.equal(a.name, b.name)
      assert.equal(a.gpu, b.gpu)
      assert.notEqual(a.endpoint, b.endpoint)
      const image = { prompt: 'mock image', mode: 'image', gpu: a.gpu, seed: 0, steps: 10, width: 512, height: 512 }
      const { jobs: [first, next] } = await api.generate({ ...image, count: 2, held_only: true, runtime_endpoint: a.endpoint })
      const { jobs: [video] } = await api.generate({ ...image, mode: 'video', workflow_run_id: 'fixture' })
      const status = await api.status(0)
      assert.deepEqual(status.running.map(j => [j.id, j.runtime_endpoint]), [[first.id, a.endpoint], [video.id, b.endpoint]])
      assert.deepEqual(status.queue.map(j => j.id), [next.id])
      const approved = await api.wf.approveOperation(operationId, { held_only: true })
      const [item] = approved.items
      assert.ok((await api.status(0)).queue.some(job => job.id === item.job_id && job.held_only))
      assert.equal((await api.wf.operation(operationId)).state, 'queued')
      await api.wf.cancelOperation(operationId)
      await assert.rejects(api.releaseEndpoint(a.endpoint), error => error.status === 409)
      await api.cancelJob(first.id)
      assert.deepEqual((await api.status(0)).running.map(j => j.id).sort(), [video.id, next.id].sort())
      await api.cancelJob(next.id)
      assert.equal((await api.releaseEndpoint(a.endpoint)).released, true)
      assert.equal((await api.releaseEndpoint(a.endpoint)).released, false)
      assert.deepEqual((await api.status(0)).running.map(j => j.id), [video.id])
      await api.release()
      assert.equal((await api.status(0)).running.length, 0)
      const releaseDeadline = Date.now() + 3000
      while (Date.now() < releaseDeadline && (await api.status(0)).phase === 'stopping') await delay(50)
      assert.equal((await api.status(0)).phase, 'idle')
      const staleOperation = await stageOperation(randomUUID().replaceAll('-', ''))
      await api.wf.approveOperation(staleOperation, { held_only: true })
      assert.equal((await api.wf.operation(staleOperation)).state, 'failed')
      assert.deepEqual((await api.status(0)).colab.sessions, [])
    } else {
      await api.wf.cancelOperation(operationId)
    }
    await api.wf.deleteRun(run.id)
    await assert.rejects(api.wf.run(run.id), error => assertErrorEnvelope(error, 404, 'not_found'))
    console.log((mock ? 'Vite mock' : 'FastAPI') + ': client contract passed')
  } finally {
    globalThis.fetch = nativeFetch
    await vite.close()
  }
}

await checkClient(false)
await checkClient(true)
