import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { createServer } from 'vite'

const nativeFetch = globalThis.fetch
const origin = new URL(process.argv[2])
assert.equal(origin.hostname, '127.0.0.1')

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
    }
    assert.equal((await api.login('contract-fixture')).ok, true)
    assert.ok(Array.isArray((await api.rounds()).rounds))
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
      error => error.status === 409 && error.code === 'revision_conflict' && !!error.details?.current_revision)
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
    await assert.rejects(imageTurn([ref], { conversation_key: 'as_' + request_id }), e => e.code === 'media_invalid')
    await assert.rejects(imageTurn([{ ...image, data_url: 'data:image/png;base64,AAAA' }]), e => e.code === 'media_invalid')
    await assert.rejects(imageTurn(Array(5).fill(image)), e => e.code === 'invalid_argument')
    await assert.rejects(api.wf.answerQuestion(run.id, {
      turn_id, request_id: 'expired-question', answers: [{ id: 'style', selected: [] }],
    }), error => error.status === 409 && error.code === 'revision_conflict' && error.details?.reason === 'question_expired')
    await assert.rejects(api.wf.retryOperation('op_' + request_id.slice(0, 24)), error => error.status === 404 && error.code === 'not_found')
    assert.equal((await api.wf.cancel(run.id)).run.status, 'draft')
    await api.wf.deleteRun(run.id)
    await assert.rejects(api.wf.run(run.id), error => error.status === 404)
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
      await assert.rejects(api.releaseEndpoint(a.endpoint), error => error.status === 409)
      await api.cancelJob(first.id)
      assert.deepEqual((await api.status(0)).running.map(j => j.id).sort(), [video.id, next.id].sort())
      await api.cancelJob(next.id)
      assert.equal((await api.releaseEndpoint(a.endpoint)).released, true)
      assert.equal((await api.releaseEndpoint(a.endpoint)).released, false)
      assert.deepEqual((await api.status(0)).running.map(j => j.id), [video.id])
      await api.release()
      assert.equal((await api.status(0)).running.length, 0)
    }
    console.log((mock ? 'Vite mock' : 'FastAPI') + ': client contract passed')
  } finally {
    globalThis.fetch = nativeFetch
    await vite.close()
  }
}

await checkClient(false)
await checkClient(true)
