import assert from 'node:assert/strict'
import { after, before, describe, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'
import { createServer } from 'vite'

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')

function createMemoryStorage() {
  const m = new Map()
  return {
    getItem: k => (m.has(k) ? m.get(k) : null), setItem: (k, v) => { m.set(String(k), String(v)) },
    removeItem: k => { m.delete(k) }, clear: () => { m.clear() }, key: i => [...m.keys()][i] ?? null, get length() { return m.size },
  }
}

const makeTarget = () => {
  const m = new Map()
  return {
    addEventListener: (t, fn) => { (m.get(t) ?? m.set(t, new Set()).get(t)).add(fn) },
    removeEventListener: (t, fn) => { m.get(t)?.delete(fn) },
    dispatchEvent: t => { for (const fn of [...(m.get(t) ?? [])]) fn({ type: t }) },
  }
}

const docTarget = makeTarget()
const winTarget = makeTarget()
const timers = new Map()
let timerSeq = 1, mockHidden = false

globalThis.document = {
  documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } },
  get hidden() { return mockHidden }, get visibilityState() { return mockHidden ? 'hidden' : 'visible' },
  ...docTarget, querySelector: () => null,
}
globalThis.window = {
  setTimeout: (fn, delay = 0) => { const id = timerSeq++; timers.set(id, { id, fn, delay }); return id },
  clearTimeout: id => { timers.delete(id) }, ...winTarget,
  matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
}
globalThis.localStorage = createMemoryStorage()
globalThis.sessionStorage = createMemoryStorage()
globalThis.location = { search: '', hash: '', href: 'http://127.0.0.1/' }
globalThis.HTMLInputElement ??= class HTMLInputElement {}

let vite, storeMod, bridgeMod, topbarMod, fieldsMod, composerMod, clientMod, monitorMod, galleryMod
let hfLinksMod, loraCheckMod, modelHintMod, stageMod, agentCopyMod

const SAMPLE_CONFIG = {
  version: 'test',
  gpus: [{ id: 'A100', label: 'A100', hint: '' }, { id: 'H100', label: 'H100', hint: '' }],
  image_models: [
    { id: 'qwen-2.1-bf16', label: 'Qwen 2.1' },
    { id: 'qwen-2.1-q5', label: 'Qwen 2.1 Q5', supports_gguf: true },
  ],
  video_models: [{ id: 'minimax-h3', label: 'MiniMax-H3' }],
  video_workflows: [{ id: 't2va', label: '文生视频', needs: [] }],
  video_offload_modes: [{ id: 'auto', label: '自动', hint: '' }],
  studio_presets: { builtin: [], custom: [] },
  comfy: { templates: [], samplers: [], schedulers: [], clip_types: [], builtin_presets: [], presets: [] },
  workflow_step_catalog: [],
  limits: {
    size_min: 512, size_max: 1536, size_step: 64, steps_min: 2, steps_max: 60, cfg_min: 1, cfg_max: 12,
    count_max: 4, frames_min: 22, frames_max: 345, loras_max: 4, lora_scale_max: 2.5,
    prompt_max: 12000, negative_max: 1200, poll_rounds_min: 1, poll_rounds_max: 5, video_upload_max_mb: 64,
  },
  defaults: {
    image: { width: 768, height: 1152, steps: 35, cfg: 5, model: 'qwen-2.1-bf16' },
    video: { width: 1280, height: 768, steps: 30, cfg: 5, num_frames: 124, workflow: 't2va', offload_mode: 'auto', h3_precision: 'auto_int8', model: 'minimax-h3' },
    gpu: 'A100', gpu_pool: ['A100'], poll_rounds: 2, poll_all_proxies: false, idle_minutes: 10,
  },
}

const makeStatus = (overrides = {}) => ({
  phase: 'idle', error: '', error_id: null, active_gpu: null, idle_minutes: 10, idle_deadline: null,
  current: null, running: [], queue: [], history: [], releasing_endpoints: [],
  colab: { authed: true, ok: true, grabbing: false, any_running: false, sessions: [], balance: 2544.6, rate_per_hour: 0, checked_at: 1000, refreshing: false },
  latest: null, references: { first: { set: false, updated_at: 0 }, last: { set: false, updated_at: 0 }, items: [], video: null },
  logs: [], log_seq: 1, gallery_rev: 0, server_time: 1000, recent_models: [], comfy_presets: [], studio_presets: [], workflow_active: null,
  ...overrides,
})

const flush = async (n = 8) => { for (let i = 0; i < n; i++) await Promise.resolve() }
const fireAllTimers = async () => { const batch = [...timers.values()]; timers.clear(); for (const t of batch) t.fn(); await flush() }
const nextDelay = () => [...timers.values()][0]?.delay

function resetStore() {
  timers.clear(); mockHidden = false; globalThis.localStorage.clear()
  const h = storeMod.hydrateInitialDraftState({})
  storeMod.useStore.setState({
    booted: false, bootError: '', statusError: '', cfg: SAMPLE_CONFIG, status: null, rounds: [], roundsRev: -1,
    logSeq: 0, logs: [], workspace: 'image', draftMode: h.draftMode, draft: h.draft, modeDrafts: h.modeDrafts,
    modeRevisions: h.modeRevisions, draftRevision: h.draftRevision, dsh: null, dshLoaded: false,
    assistantOpen: false, toasts: [],
  })
}

before(async () => {
  vite = await createServer({ root: webRoot, logLevel: 'silent', server: { middlewareMode: true } })
  ;[
    storeMod, bridgeMod, topbarMod, fieldsMod, composerMod, clientMod, monitorMod, galleryMod,
    hfLinksMod, loraCheckMod, modelHintMod, stageMod, agentCopyMod,
  ] = await Promise.all([
    vite.ssrLoadModule('/src/store/store.ts'),
    vite.ssrLoadModule('/src/features/workflow/useComposerBridge.ts'),
    vite.ssrLoadModule('/src/ui/Topbar.tsx'),
    vite.ssrLoadModule('/src/ui/GenerationFields.tsx'),
    vite.ssrLoadModule('/src/features/studio/Composer.tsx'),
    vite.ssrLoadModule('/src/api/client.ts'),
    vite.ssrLoadModule('/src/features/settings/CardMonitor.tsx'),
    vite.ssrLoadModule('/src/features/library/gallery.ts'),
    vite.ssrLoadModule('/src/lib/hfLinks.ts'),
    vite.ssrLoadModule('/src/lib/loraCheck.ts'),
    vite.ssrLoadModule('/src/lib/modelHint.ts'),
    vite.ssrLoadModule('/src/features/studio/Stage.tsx'),
    vite.ssrLoadModule('/src/features/workflow/agentCopy.ts'),
  ])
})
after(async () => { await vite?.close() })

describe('#100 per-mode draft isolation, flat migration, and shared-prompt revision guard', () => {
  test('isolates width/height/steps/cfg/loras across image, video, workflow and applyPreset', () => {
    resetStore()
    const s = storeMod.useStore
    const imgLora = { repo_id: 'org/img', weight_name: 'a.safetensors', scale: 1 }
    s.getState().patchDraft({ width: 1024, height: 1536, steps: 8, cfg: 1, loras: [imgLora] })
    const imgRev = s.getState().draftRevision

    s.getState().setWorkspace('video')
    assert.deepEqual([s.getState().draft.width, s.getState().draft.height, s.getState().draft.steps], [1280, 768, 30])
    assert.deepEqual(s.getState().draft.loras, [])
    assert.notEqual(s.getState().draftRevision, imgRev)

    s.getState().setWorkspace('workflow')
    s.getState().setWorkspace('image')
    assert.equal(s.getState().draft.width, 1024)
    assert.deepEqual(s.getState().draft.loras, [imgLora])

    s.getState().applyPreset({
      id: 'p1', name: 'H3 7s', mode: 'video', width: 768, height: 1280, steps: 24, cfg: 4,
      workflow: 't2va', num_frames: 175, loras: [],
    })
    assert.equal(s.getState().workspace, 'video')
    assert.equal(s.getState().draft.width, 768)
    assert.equal(s.getState().draft.precision, 'auto_int8')
    s.getState().setWorkspace('image')
    assert.equal(s.getState().draft.width, 1024)
    assert.deepEqual(s.getState().draft.loras, [imgLora])
  })

  test('migrates legacy flat localStorage to image only and guards stale shared-prompt patches', async () => {
    const legacy = storeMod.hydrateInitialDraftState({ width: 1024, height: 1024, steps: 20, cfg: 3.5, loras: [{ repo_id: 'a/b', scale: 0.7 }] })
    assert.equal(legacy.modeDrafts.image?.width, 1024)
    assert.equal(legacy.modeDrafts.video, null)
    assert.equal(legacy.explicitFields.has('precision'), false)

    resetStore()
    const s = storeMod.useStore
    s.getState().setWorkspace('video')
    const staleVideoRev = s.getState().draftRevision
    s.getState().setWorkspace('image')
    s.getState().patchDraft({ prompt: 'fresh user prompt' })
    s.getState().setWorkspace('video')
    assert.notEqual(s.getState().draftRevision, staleVideoRev)

    const applied = await storeMod.applyAssistantComposerPatch({
      workspace: 'video', base_revision: staleVideoRev, changes: { prompt: 'stale overwrite' },
    })
    assert.equal(applied, false)
    assert.equal(s.getState().draft.prompt, 'fresh user prompt')
  })
})

describe('#101 topbar Colab pill dedupes grabbing and preserves balance / burn rate', () => {
  test('shows balance or burn rate even when grabbing is true', () => {
    const { colabAccountPill } = topbarMod
    assert.deepEqual(colabAccountPill(undefined), { dot: 'warn', label: '连接 Colab' })
    assert.deepEqual(colabAccountPill({ authed: true, ok: false }), { dot: 'bad', label: 'Colab 异常' })
    assert.deepEqual(
      colabAccountPill({ authed: true, ok: true, grabbing: true, grab_gpu: 'A100', any_running: false, sessions: [], balance: 2544.6, rate_per_hour: 0 }),
      { dot: 'ok', label: '余额 2544.6 CU' },
    )
    assert.deepEqual(
      colabAccountPill({ authed: true, ok: true, grabbing: true, any_running: true, sessions: [{}], balance: 100, rate_per_hour: 11.4 }),
      { dot: 'busy', label: '1 台 · 11.4 CU/h' },
    )
  })
})

describe('#102 useComposerBridge SSE push discipline and hidden-tab safety', () => {
  test('suspends when hidden, keeps zero idle timers, wakes on open/edit, respects retry_after_ms, skips hidden in-flight patches, and filters SSE by stage key', async () => {
    resetStore()
    const eventsMod = await vite.ssrLoadModule('/src/api/events.ts')
    const origSync = clientMod.api.wf.syncStageComposer
    const calls = []
    let nextReply = () => ({ needs_snapshot: false, patch: null, conflict: false })
    clientMod.api.wf.syncStageComposer = async body => { calls.push({ body }); return nextReply(body) }

    try {
      mockHidden = true
      const stop = bridgeMod.startComposerBridge('image')
      await flush()
      assert.equal(calls.length, 0)
      assert.equal(timers.size, 0)

      mockHidden = false
      docTarget.dispatchEvent('visibilitychange')
      assert.equal(nextDelay(), 0)
      await fireAllTimers()
      assert.equal(calls.length, 1)
      assert.equal(calls[0].body.workspace, 'image')
      assert.equal(timers.size, 0, 'idle composer bridge must not schedule periodic polling timers')

      storeMod.useStore.getState().setAssistantOpen(true)
      assert.equal(nextDelay(), 0)
      await fireAllTimers()
      assert.equal(calls.length, 2)
      assert.equal(timers.size, 0)

      storeMod.useStore.getState().patchDraft({ prompt: 'sunset' })
      assert.equal(nextDelay(), bridgeMod.COMPOSER_EDIT_DEBOUNCE_MS)
      await fireAllTimers()
      assert.equal(calls.length, 3)
      assert.equal(calls[2].body.composer?.prompt, 'sunset')
      assert.equal(timers.size, 0)

      const realNow = Date.now
      let fakeNow = realNow()
      Date.now = () => fakeNow
      try {
        nextReply = () => ({ retry_after_ms: 6000, needs_snapshot: false, patch: null, conflict: false })
        storeMod.useStore.getState().patchDraft({ prompt: 'sunset-2' })
        await fireAllTimers()
        assert.equal(calls.length, 4)
        assert.equal(nextDelay(), 6000)
        fakeNow += 1000
        await fireAllTimers()
        assert.equal(calls.length, 4)
        assert.equal(nextDelay(), 5000)
        fakeNow += 5000
        nextReply = () => ({ needs_snapshot: false, patch: null, conflict: false })
        await fireAllTimers()
        assert.equal(calls.length, 5)
        assert.ok(calls[4].body.composer, 'retry after retry_after_ms must resend full snapshot')
        assert.equal(timers.size, 0)
      } finally { Date.now = realNow }

      // Staying hidden while sync is in flight skips applying/persisting patch and leaves zero timers
      const revBefore = storeMod.useStore.getState().draftRevision
      let resolveInFlight
      nextReply = () => new Promise(r => { resolveInFlight = r })
      storeMod.useStore.getState().patchDraft({ prompt: 'sunset-3' })
      await fireAllTimers()
      assert.equal(calls.length, 6)
      mockHidden = true; docTarget.dispatchEvent('visibilitychange')
      resolveInFlight({ needs_snapshot: false, conflict: false, patch: { workspace: 'image', base_revision: revBefore, revision: 'a'.repeat(32), changes: { prompt: 'hidden-drop' } } })
      await flush()
      assert.equal(storeMod.useStore.getState().draft.prompt, 'sunset-3')
      assert.equal(timers.size, 0)

      // Hide + quick return before stale reply settles also discards stale reply and triggers fresh sync
      mockHidden = false; docTarget.dispatchEvent('visibilitychange')
      nextReply = () => new Promise(r => { resolveInFlight = r })
      await fireAllTimers()
      assert.equal(calls.length, 7)
      mockHidden = true; docTarget.dispatchEvent('visibilitychange')
      mockHidden = false; docTarget.dispatchEvent('visibilitychange')
      nextReply = () => ({ needs_snapshot: false, patch: null, conflict: false })
      resolveInFlight({ needs_snapshot: false, conflict: false, patch: { workspace: 'image', base_revision: revBefore, revision: 'b'.repeat(32), changes: { prompt: 'stale-return' } } })
      await flush()
      assert.equal(storeMod.useStore.getState().draft.prompt, 'sunset-3')
      assert.equal(nextDelay(), 0)
      await fireAllTimers()

      // Stage-keyed SSE composer frames: composer:video is ignored on image workspace, composer:image applies!
      const sseListeners = eventsMod.studioEvents.topicListeners?.get('composer')
      assert.ok(sseListeners && sseListeners.size > 0, 'bridge must subscribe to composer SSE topic')
      const curRev = storeMod.useStore.getState().draftRevision
      for (const fn of [...sseListeners]) {
        fn({
          seq: 901, topic: 'composer', key: 'composer:video', ts: 1,
          data: {
            session_key: 'composer:video', workspace: 'video', revision: 'c'.repeat(32),
            patch: { workspace: 'image', base_revision: curRev, revision: 'c'.repeat(32), changes: { prompt: 'wrong-stage' } },
          },
        })
      }
      await flush()
      assert.equal(storeMod.useStore.getState().draft.prompt, 'sunset-3')
      for (const fn of [...sseListeners]) {
        fn({
          seq: 902, topic: 'composer', key: 'composer:image', ts: 2,
          data: {
            session_key: 'composer:image', workspace: 'image', revision: 'd'.repeat(32),
            patch: { workspace: 'image', base_revision: curRev, revision: 'd'.repeat(32), changes: { prompt: 'sse-stage-applied' } },
          },
        })
      }
      await flush()
      assert.equal(storeMod.useStore.getState().draft.prompt, 'sse-stage-applied')
      assert.equal(storeMod.useStore.getState().draftRevision, 'd'.repeat(32))
      stop()
    } finally {
      clientMod.api.wf.syncStageComposer = origSync
    }
  })
})

describe('SSE event bus client and store snapshot/round/run push appliers', () => {
  test('StudioEventStream enforces monotonic seq dedup and emits reset on server reset frames', async () => {
    const eventsMod = await vite.ssrLoadModule('/src/api/events.ts')
    const createdSources = []
    class FakeEventSource {
      constructor(url) {
        this.url = url
        this.readyState = 1
        this.onerror = null
        this.onopen = null
        this.listeners = new Map()
        this.closed = false
        createdSources.push(this)
      }
      addEventListener(type, fn) {
        const list = this.listeners.get(type) ?? []
        list.push(fn)
        this.listeners.set(type, list)
      }
      emit(type, payload, lastEventId = '') {
        for (const fn of this.listeners.get(type) ?? []) {
          fn({ data: JSON.stringify(payload), lastEventId })
        }
      }
      close() { this.closed = true; this.readyState = 2 }
    }
    const bus = new eventsMod.StudioEventStream({
      createEventSource: url => new FakeEventSource(url),
      isHidden: () => false,
    })
    const received = []
    let resets = 0
    const unsub1 = bus.subscribe('studio', frame => received.push(frame.seq))
    const unsub2 = bus.subscribeReset(() => { resets++ })
    assert.equal(createdSources.length, 1, 'multiple subscribers must share one EventSource')
    const es = createdSources[0]
    es.emit('studio', { seq: 5, topic: 'studio', ts: 1, data: { ok: 1 } }, '5')
    es.emit('studio', { seq: 5, topic: 'studio', ts: 1, data: { ok: 1 } }, '5') // duplicate seq ignored
    es.emit('studio', { seq: 4, topic: 'studio', ts: 1, data: { ok: 1 } }, '4') // stale seq ignored
    es.emit('studio', { seq: 6, topic: 'studio', ts: 2, data: { ok: 2 } }, '6')
    assert.deepEqual(received, [5, 6])
    assert.equal(bus.getLastSeq(), 6)

    es.emit('reset', { seq: 10, topic: 'reset', ts: 3, reason: 'queue_overflow' }, '10')
    assert.equal(resets, 1)
    assert.equal(bus.getLastSeq(), 10)

    unsub1()
    assert.equal(es.closed, false, 'source stays open while reset subscriber remains')
    unsub2()
    assert.equal(es.closed, true, 'source closes once all subscribers detach')

    // 401 auth probe failure stops reconnect loop immediately, resets lastSeq, and triggers onUnauthorized
    const unauthSources = []
    let unauthorizedCalls = 0
    let scheduledTimers = 0
    const unauthBus = new eventsMod.StudioEventStream({
      createEventSource: url => {
        const s = new FakeEventSource(url)
        unauthSources.push(s)
        return s
      },
      probeAuth: async () => false,
      onUnauthorized: () => { unauthorizedCalls++ },
      setTimeoutFn: () => { scheduledTimers++; return 1 },
      isHidden: () => false,
    })
    const off = unauthBus.subscribe('studio', () => {})
    assert.equal(unauthSources.length, 1)
    unauthSources[0].emit('studio', { seq: 7, topic: 'studio', ts: 4, data: { ok: 1 } }, '7')
    assert.equal(unauthBus.getLastSeq(), 7)
    unauthSources[0].onerror?.(new Event('error'))
    await flush()
    assert.equal(unauthorizedCalls, 1, '401 probe must invoke onUnauthorized once')
    assert.equal(scheduledTimers, 0, '401 probe must NOT schedule reconnect timers')
    assert.equal(unauthBus.getLastSeq(), null, '401 stop must clear lastSeq')
    off()
  })

  test('store applyRoundEvent handles upsert/delete/restore/purge and applyStudioSnapshot syncs without selectPollInterval', () => {
    resetStore()
    assert.equal('selectPollInterval' in storeMod, false, 'legacy selectPollInterval should be removed')
    storeMod.useStore.setState({ cfg: SAMPLE_CONFIG, rounds: [], roundsRev: 0 })

    const r1 = { id: '001', kind: 'image', prompt: 'first', mtime: 100 }
    const r2 = { id: '002', kind: 'video', prompt: 'second', mtime: 200 }
    storeMod.useStore.getState().applyRoundEvent({ action: 'upsert', rev: 1, round: r1 })
    storeMod.useStore.getState().applyRoundEvent({ action: 'upsert', rev: 2, round: r2 })
    assert.deepEqual(storeMod.useStore.getState().rounds.map(r => r.id), ['002', '001'])
    assert.equal(storeMod.useStore.getState().roundsRev, 2)

    storeMod.useStore.getState().setViewing('002')
    storeMod.useStore.getState().applyRoundEvent({ action: 'delete', rev: 3, round_ids: ['002'] })
    assert.deepEqual(storeMod.useStore.getState().rounds.map(r => r.id), ['001'])
    assert.equal(storeMod.useStore.getState().viewing, null)
    assert.equal(storeMod.useStore.getState().roundsRev, 3)

    storeMod.useStore.getState().applyRoundEvent({ action: 'restore', rev: 4, rounds: [r2] })
    assert.deepEqual(storeMod.useStore.getState().rounds.map(r => r.id), ['002', '001'])
    assert.equal(storeMod.useStore.getState().roundsRev, 4)

    storeMod.useStore.getState().applyStudioSnapshot(makeStatus({ gallery_rev: 4, log_seq: 9 }))
    assert.equal(storeMod.useStore.getState().status?.gallery_rev, 4)
    assert.equal(storeMod.useStore.getState().status?.log_seq, 9)
  })
})

describe('#103 boot hydration, rounds dedup, and ModelPicker dshLoaded guard', () => {
  test('hydrates once without flash, deduplicates concurrent rounds, and does not block boot on slow gallery', async () => {
    resetStore()
    const orig = { config: clientMod.api.config, status: clientMod.api.status, rounds: clientMod.api.rounds, dsh: clientMod.api.wf.dsh }
    let roundsCalls = 0
    let resolveSlowRounds
    const dshPayload = {
      connected: true, routable: true, routable_providers: ['ollma'],
      default_model: { provider: 'ollma', model: 'kimi-k3' },
      groups: [{ id: 'ollma', name: 'ollma', models: [{ id: 'kimi-k3', name: 'kimi-k3' }] }],
    }

    try {
      clientMod.api.config = async () => SAMPLE_CONFIG
      clientMod.api.status = async () => makeStatus({ gallery_rev: 4, log_seq: 10 })
      clientMod.api.rounds = async () => { roundsCalls++; return { rev: 4, rounds: [{ id: '001', kind: 'image', prompt: 'p' }] } }
      clientMod.api.wf.dsh = async () => dshPayload

      await storeMod.useStore.getState().boot()
      assert.equal(roundsCalls, 1)
      assert.equal(storeMod.useStore.getState().booted, true)
      assert.equal(storeMod.useStore.getState().roundsRev, 4)
      assert.equal(storeMod.useStore.getState().dshLoaded, true)

      let resolveNext
      clientMod.api.status = async () => makeStatus({ gallery_rev: 5, log_seq: 11 })
      clientMod.api.rounds = () => { roundsCalls++; return new Promise(r => { resolveNext = r }) }
      await storeMod.useStore.getState().refresh()
      await storeMod.useStore.getState().refresh()
      assert.equal(roundsCalls, 2)
      resolveNext({ rev: 5, rounds: [] })
      await flush()
      assert.equal(storeMod.useStore.getState().roundsRev, 5)

      // R1-09: server restart resets gallery_rev downward even when log_seq >= prevLogSeq
      clientMod.api.status = async () => makeStatus({ gallery_rev: 1, log_seq: 25 })
      clientMod.api.rounds = async () => { roundsCalls++; return { rev: 1, rounds: [{ id: '002', kind: 'image', prompt: 'r' }] } }
      await storeMod.useStore.getState().refresh()
      await flush()
      assert.equal(roundsCalls, 3)
      assert.equal(storeMod.useStore.getState().roundsRev, 1)

      resetStore()
      clientMod.api.status = async () => makeStatus({ gallery_rev: 2 })
      clientMod.api.rounds = () => new Promise(r => { resolveSlowRounds = r })
      const bootPromise = storeMod.useStore.getState().boot()
      await flush()
      assert.equal(storeMod.useStore.getState().booted, false)
      await fireAllTimers()
      await bootPromise
      assert.equal(storeMod.useStore.getState().booted, true)
      resolveSlowRounds({ rev: 2, rounds: [] })
      await flush()
      assert.equal(storeMod.useStore.getState().roundsRev, 2)

      assert.equal(composerMod.resolveModelPickerValue({ dsh: null, dshLoaded: false }).ready, false)
      assert.equal(composerMod.resolveModelPickerValue({ dsh: dshPayload, dshLoaded: true }).value, 'dsh::ollma::kimi-k3')
      assert.equal(composerMod.resolveModelPickerValue({ dsh: null, dshLoaded: true }).value, '')
    } finally {
      Object.assign(clientMod.api, { config: orig.config, status: orig.status, rounds: orig.rounds })
      clientMod.api.wf.dsh = orig.dsh
    }
  })
})

describe('#105 / #114 / #117 assistant drawer, h3_precision hydration, and 1280x768 presets', () => {
  test('shares assistantOpen across workspaces, hydrates h3_precision when unset, and aligns 1280x768', () => {
    resetStore()
    const s = storeMod.useStore
    s.getState().toggleAssistant()
    s.getState().setWorkspace('video')
    s.getState().setWorkspace('workflow')
    assert.equal(s.getState().assistantOpen, true)
    assert.equal(globalThis.localStorage.length, 0)

    const base = { draftMode: 'image', modeDrafts: { image: null, video: null } }
    assert.equal(storeMod.applyConfigDefaultsToDraft({ draft: s.getState().draft, ...base }, SAMPLE_CONFIG, new Set()).draft?.precision, 'auto_int8')
    const kept = storeMod.applyConfigDefaultsToDraft({ draft: { ...s.getState().draft, precision: 'int8_both' }, ...base }, SAMPLE_CONFIG, new Set(['precision']))
    assert.equal(kept.draft?.precision ?? 'int8_both', 'int8_both')

    const { IMAGE_SIZES, VIDEO_SIZES, resolveActiveSizePresetIndex } = fieldsMod
    assert.equal(IMAGE_SIZES[resolveActiveSizePresetIndex(IMAGE_SIZES, 1280, 768)].label, '16:9')
    assert.equal(IMAGE_SIZES[resolveActiveSizePresetIndex(IMAGE_SIZES, 768, 1280)].label, '9:16')
    assert.equal(VIDEO_SIZES[0].width, 1280)
    assert.equal(IMAGE_SIZES[resolveActiveSizePresetIndex(IMAGE_SIZES, 1536, 1024)].label, '3:2 高清')
  })
})

describe('#121 / #122 / #130 telemetry grace, grab-ready flash, and warm kernel transition labels', () => {
  test('CardMonitor retains readings on unreachable without stacking grace and uses liveJobStage as SSOT', () => {
    const { deriveCardMonitorState, nextLastOnline } = monitorMod
    const onlineReading = {
      status: 'online', kernel: 'busy', sampled_at: 1000,
      gpus: [{ name: 'L4', utilization_percent: 60, used_bytes: 10e9, total_bytes: 24e9 }],
      ram_used_bytes: 10e9, ram_total_bytes: 53e9,
    }
    // #121: repeated backend-graced sample with identical sampled_at must NOT extend frontend grace (prevents 55s stack)
    const firstOnline = nextLastOnline(null, onlineReading, 100_000, 1000)
    const repeatedGrace = nextLastOnline(firstOnline, onlineReading, 124_000, 1024)
    assert.equal(repeatedGrace.at, 100_000)
    // First mount receiving an already-20s-old backend-graced sample accounts for its actual age
    const agedMount = nextLastOnline(null, onlineReading, 120_000, 1020)
    assert.equal(agedMount.at, 100_000)

    // #121: dual-endpoint timeout (unreachable + unknown kernel) stays online during grace window
    const graced = deriveCardMonitorState({
      report: { state: 'held', instances: [], endpoint: 'ep-1', job_stage: 'generating', reading: { status: 'unreachable', kernel: 'unknown', sampled_at: 1000, gpus: [], ram_used_bytes: null, ram_total_bytes: null } },
      failed: false, lastOnline: firstOnline, tickNow: 115_000, liveJobStage: 'generating',
    })
    assert.equal(graced.current, onlineReading)
    assert.equal(graced.activity, '正在生成')

    // Without job_stage, unreachable during grace falls back to lastOnline busy kernel (not '内核状态未知')
    const gracedNoStage = deriveCardMonitorState({
      report: { state: 'held', instances: [], endpoint: 'ep-1', job_stage: null, reading: { status: 'unreachable', kernel: 'unknown', sampled_at: 1000, gpus: [], ram_used_bytes: null, ram_total_bytes: null } },
      failed: false, lastOnline: firstOnline, tickNow: 115_000, liveJobStage: null,
    })
    assert.equal(gracedNoStage.current, onlineReading)
    assert.equal(gracedNoStage.activity, '内核运行中')

    // After 30s total age expires (even if backend only returned unreachable at +30s), drops cleanly to 实例失联
    const expired = deriveCardMonitorState({
      report: { state: 'held', instances: [], endpoint: 'ep-1', job_stage: 'generating', reading: { status: 'unreachable', kernel: 'unknown', sampled_at: 1000, gpus: [], ram_used_bytes: null, ram_total_bytes: null } },
      failed: false, lastOnline: repeatedGrace, tickNow: 131_000, liveJobStage: 'generating',
    })
    assert.equal(expired.current, undefined)
    assert.equal(expired.activity, '实例失联')

    // #130: normal status polling is SSOT for job_stage (even if a slower stale report.job_stage='downloading' arrives later)
    const switched = deriveCardMonitorState({
      report: { state: 'held', instances: [], endpoint: 'ep-1', job_stage: 'downloading', reading: onlineReading },
      failed: false, lastOnline: firstOnline, tickNow: 101_300, liveJobStage: 'uploading',
    })
    assert.equal(switched.activity, '正在上传任务')

    const finished = deriveCardMonitorState({
      report: { state: 'held', instances: [], endpoint: 'ep-1', job_stage: 'downloading', reading: { ...onlineReading, kernel: 'idle' } },
      failed: false, lastOnline: firstOnline, tickNow: 101_300, liveJobStage: null,
    })
    assert.equal(finished.activity, '内核空闲')

    // Falls back to report.job_stage only when status has not loaded or statusError is active
    const fallbackErr = deriveCardMonitorState({
      report: { state: 'held', instances: [], endpoint: 'ep-1', job_stage: 'generating', reading: onlineReading },
      failed: false, lastOnline: firstOnline, tickNow: 101_300, liveJobStage: null, statusError: '连接中断',
    })
    assert.equal(fallbackErr.activity, '正在生成')
  })

  test('Topbar avoids cold-boot idle flash (#122), does not regress confirmed empty on TTL refresh, and avoids cold-start label (#130)', () => {
    const { topbarComputeState } = topbarMod
    // Cold boot before first inventory check (checked_at === 0) keeps ready
    const initialReady = makeStatus({
      phase: 'ready', active_gpu: 'A100 (HIGH_RAM)',
      colab: { authed: true, ok: true, grabbing: false, any_running: false, sessions: [], balance: null, rate_per_hour: null, checked_at: 0, refreshing: true },
    })
    assert.equal(topbarComputeState(initialReady, []).phase, 'ready')
    assert.equal(topbarComputeState(initialReady, []).label, '就绪')

    // Confirmed empty inventory (checked_at > 0, sessions: []) during periodic TTL refresh MUST stay 空闲 & needsGpuGrab=true
    const periodicRefreshEmpty = makeStatus({
      phase: 'ready', active_gpu: 'A100 (HIGH_RAM)',
      colab: { authed: true, ok: true, grabbing: false, any_running: false, sessions: [], balance: 100, rate_per_hour: 0, checked_at: 999, refreshing: true },
    })
    assert.equal(topbarComputeState(periodicRefreshEmpty, []).phase, 'idle')
    assert.equal(topbarComputeState(periodicRefreshEmpty, []).label, '空闲')
    assert.equal(storeMod.needsGpuGrab({ status: periodicRefreshEmpty, cfg: SAMPLE_CONFIG }), true)

    const held = [{ name: 'playground', gpu: 'A100', shape: 'High-RAM', endpoint: 'ep-1' }]
    const warmUploading = makeStatus({
      phase: 'starting',
      current: { id: 'j1', status: 'running', stage: 'uploading', held_only: true, runtime_endpoint: 'ep-1' },
      running: [{ id: 'j1', status: 'running', stage: 'uploading', held_only: true, runtime_endpoint: 'ep-1' }],
      colab: { authed: true, ok: true, grabbing: false, any_running: true, sessions: held, balance: 100, rate_per_hour: 5, checked_at: 1000, refreshing: false },
    })
    assert.equal(topbarComputeState(warmUploading, held).label, '上传任务')

    const warmProvisioning = makeStatus({
      ...warmUploading,
      current: { id: 'j1', status: 'running', stage: 'provisioning', held_only: true, runtime_endpoint: 'ep-1' },
      running: [{ id: 'j1', status: 'running', stage: 'provisioning', held_only: true, runtime_endpoint: 'ep-1' }],
    })
    assert.equal(topbarComputeState(warmProvisioning, held).label, '准备任务')

    const coldStarting = makeStatus({
      phase: 'starting',
      current: { id: 'j2', status: 'running', stage: 'provisioning', held_only: false },
      running: [{ id: 'j2', status: 'running', stage: 'provisioning', held_only: false }],
    })
    assert.equal(topbarComputeState(coldStarting, []).label, '正在拉起')
  })
})

describe('#140 / #150 non-modal logs toggle & openWorkflowRun navigation', () => {
  test('toggles logs independently from modal sheets and opens a selected job step', async t => {
    resetStore()
    const s = storeMod.useStore
    assert.equal(s.getState().logsOpen, false)
    s.getState().toggleLogs()
    assert.equal(s.getState().logsOpen, true)
    assert.equal(s.getState().sheet, null)
    s.getState().toggleLogs()
    assert.equal(s.getState().logsOpen, false)

    // Opening logs from Settings closes Settings modal and activates non-modal logsOpen (and closes assistant)
    s.getState().setAssistantOpen(true)
    s.getState().openSheet('settings')
    assert.equal(s.getState().sheet, 'settings')
    s.getState().openSheet('logs')
    assert.equal(s.getState().sheet, null)
    assert.equal(s.getState().logsOpen, true)
    assert.equal(s.getState().assistantOpen, false)

    // Opening assistant closes logs panel cleanly so logs never occlude assistant
    s.getState().toggleAssistant()
    assert.equal(s.getState().assistantOpen, true)
    assert.equal(s.getState().logsOpen, false)

    const { openRun, useWorkflowView } = await vite.ssrLoadModule('/src/features/workflow/workspace/workflowCommands.ts')
    s.setState({ workspace: 'video', wfRun: { id: 'wr_old' } })
    const step = { id: 'clips', type: 'video_stitch', config: { clips_from: [] } }
    t.mock.method(clientMod.api.wf, 'run', async id => ({
      run: { id, status: 'draft', workflow: { name: 'Test', steps: [step] }, step_states: {} },
    }))
    await openRun('wr_target', { stepId: 'clips' })
    assert.equal(s.getState().workspace, 'workflow')
    assert.equal(s.getState().wfRun.id, 'wr_target')
    assert.equal(useWorkflowView.getState().selected, 'clips')
  })
})

describe('#152 / #153 / #154 assistant engine sync, reference toggle sync, and multi-keyword gallery search', () => {
  test('switches engine in applyAssistantComposerPatch across comfyui <-> diffusers and syncs reference flags', async () => {
    resetStore()
    const s = storeMod.useStore
    s.getState().patchDraft({ engine: 'comfyui', model: 'flux2-dev', useRef: false, chain: true })
    const rev1 = s.getState().draftRevision

    // #152: patch with diffusers model (even without explicit engine) switches engine to diffusers.
    const ok1 = await storeMod.applyAssistantComposerPatch({
      workspace: 'image', base_revision: rev1, changes: { model: 'qwen-2.1-bf16' },
    })
    assert.equal(ok1, true)
    assert.equal(s.getState().draft.engine, 'diffusers')
    assert.equal(s.getState().draft.model, 'qwen-2.1-bf16')
    assert.equal(storeMod.assistantComposerContext().engine, 'diffusers')

    // Reverse: switching from diffusers -> comfyui uses clean template defaults rather than stale hidden draft.comfy*.
    s.getState().patchDraft({
      comfySampler: 'heun', comfyScheduler: 'karras', comfyTe: 'stale/te', comfyVae: 'stale/vae',
    })
    s.setState({
      cfg: {
        ...SAMPLE_CONFIG,
        comfy: {
          ...SAMPLE_CONFIG.comfy,
          templates: [{
            id: 'qwen-image-2.1', label: 'Qwen 2.1', clip_type: 'qwen_image',
            defaults: { text_encoder: 'default/te', vae: 'default/vae', sampler: 'euler', scheduler: 'simple' },
          }],
        },
      },
    })
    const rev2 = s.getState().draftRevision
    const ok2 = await storeMod.applyAssistantComposerPatch({
      workspace: 'image', base_revision: rev2, changes: { comfy: { diffusion: 'org/repo :: diff.gguf' } },
    })
    assert.equal(ok2, true)
    assert.equal(s.getState().draft.engine, 'comfyui')
    assert.equal(s.getState().draft.comfyDiff, 'org/repo :: diff.gguf')
    assert.equal(s.getState().draft.comfySampler, 'euler')
    assert.equal(s.getState().draft.comfyScheduler, 'simple')
    assert.equal(s.getState().draft.comfyTe, 'default/te')
    assert.equal(s.getState().draft.comfyVae, 'default/vae')

    // Already in comfyui: partial comfy patch preserves current comfy fields.
    const rev2b = s.getState().draftRevision
    const ok2b = await storeMod.applyAssistantComposerPatch({
      workspace: 'image', base_revision: rev2b, changes: { comfy: { sampler: 'heun' } },
    })
    assert.equal(ok2b, true)
    assert.equal(s.getState().draft.comfyDiff, 'org/repo :: diff.gguf')
    assert.equal(s.getState().draft.comfySampler, 'heun')

    // #153: reused historical local mask (editMask != null, maskId == null) exposes has_local_mask=true,
    // and reference patch clears editMask/maskId and turns on useRef.
    s.getState().patchDraft({ editMask: { source_id: '001', strokes: [] }, maskId: null, chain: false, useRef: false })
    assert.equal(storeMod.assistantComposerContext().has_local_mask, true)
    const rev3 = s.getState().draftRevision
    const ok3 = await storeMod.applyAssistantComposerPatch({
      workspace: 'image', base_revision: rev3, changes: { has_image: true, chain: false, mask_id: null },
    })
    assert.equal(ok3, true)
    assert.equal(s.getState().draft.useRef, true)
    assert.equal(s.getState().draft.chain, false)
    assert.equal(s.getState().draft.maskId, null)
    assert.equal(s.getState().draft.editMask, null)
    assert.equal(storeMod.assistantComposerContext().has_local_mask, undefined)
  })

  test('matches multi-keyword whitespace queries, fullwidth spaces, idea, model, and #id exactly', () => {
    const rounds = [
      { id: '001', kind: 'image', prompt: '一只可爱的橘猫坐在深夜拉面馆吧台前', model: 'qwen-2.1-bf16', starred: false },
      { id: '002', kind: 'image', prompt: 'Orange tabby cat inside a glowing ramen shop', idea: '深夜拉面馆里的橘猫', model: 'flux2-dev', starred: true },
      { id: '010', kind: 'image', prompt: 'mountain sunrise', model: 'flux2-dev', starred: false },
    ]
    const search = q => galleryMod.galleryResults(rounds, { kind: '', starred: false, q }).map(r => r.id)
    assert.deepEqual(search('橘猫 拉面馆'), ['001', '002'])
    assert.deepEqual(search('橘猫\u3000拉面馆'), ['001', '002'])
    assert.deepEqual(search('ORANGE   ramen'), ['002'])
    assert.deepEqual(search('橘猫 ramen'), ['002'])
    assert.deepEqual(search('qwen 橘猫'), ['001'])
    assert.deepEqual(search('#001'), ['001'])
    assert.deepEqual(search('#1'), ['001'])
    assert.deepEqual(search('1'), ['001'])
    assert.deepEqual(search('#002 拉面馆'), ['002'])
    assert.deepEqual(search('橘猫 不存在词'), [])
  })
})

describe('audit non-assistant frontend hardening', () => {
  test('detectWeightFormat prioritizes GGUF quant tags and filename over directory prefix', () => {
    const d = hfLinksMod.detectWeightFormat
    assert.equal(d('unsloth/Qwen-Image-2.1-GGUF/qwen-image-2.1-Q5_K_M.gguf'), 'Q5_K_M')
    assert.equal(d('model-q8_0.gguf'), 'Q8_0')
    assert.equal(d('model-q6_k.gguf'), 'Q6_K')
    assert.equal(d('model-q4_k_m.gguf'), 'Q4_K_M')
    assert.equal(d('model-q4_0.gguf'), 'Q4_0')
    // Preserves .gguf precedence over bf16 when no GGUF quant tag is present.
    assert.equal(d('qwen-image21-bf16.gguf'), 'GGUF')
    // Matches basename before folder name so fp8-and-bf16/model_bf16.safetensors reports BF16.
    assert.equal(d('fp8-and-bf16/model_bf16.safetensors'), 'BF16')
    assert.equal(d('bf16-pack/weights_fp8_e4m3fn.safetensors'), 'FP8')
  })

  test('loraCheckKey preserves custom video model instead of dropping it', () => {
    const rows = [{ repo_id: 'org/video-lora', weight_name: 'a.safetensors', scale: 1 }]
    const keyCustom = loraCheckMod.loraCheckKey({ mode: 'video', model: 'org/custom-h3' }, rows)
    const keyDefault = loraCheckMod.loraCheckKey({ mode: 'video', model: 'minimax-h3' }, rows)
    const keyEmpty = loraCheckMod.loraCheckKey({ mode: 'video', model: '   ' }, rows)
    assert.notEqual(keyCustom, keyDefault)
    assert.equal(JSON.parse(keyCustom)[0].model, 'org/custom-h3')
    assert.equal(JSON.parse(keyEmpty)[0].model, undefined)
  })

  test('switching away from GGUF model clears ggufRepo/ggufFile and omits custom_transformer_* from payload', async () => {
    resetStore()
    const s = storeMod.useStore
    assert.equal(modelHintMod.supportsGgufModel('qwen-2.1-q5', SAMPLE_CONFIG.image_models), true)
    assert.equal(modelHintMod.supportsGgufModel('qwen-2.1-bf16', SAMPLE_CONFIG.image_models), false)

    s.getState().patchDraft({
      model: 'qwen-2.1-q5',
      ggufRepo: 'unsloth/Qwen-Image-2.1-GGUF',
      ggufFile: 'qwen-image-2.1-Q5_K_M.gguf',
    })
    assert.equal(storeMod.assistantComposerContext().custom_transformer_repo, 'unsloth/Qwen-Image-2.1-GGUF')
    assert.equal(storeMod.assistantComposerContext().custom_transformer_file, 'qwen-image-2.1-Q5_K_M.gguf')

    // Switching to BF16 clears GGUF draft fields.
    s.getState().patchDraft({ model: 'qwen-2.1-bf16' })
    assert.equal(s.getState().draft.ggufRepo, '')
    assert.equal(s.getState().draft.ggufFile, '')
    assert.equal(storeMod.assistantComposerContext().custom_transformer_repo, '')
    assert.equal(storeMod.assistantComposerContext().custom_transformer_file, '')

    // Even if stale GGUF values somehow exist on a non-GGUF model, generate() does not submit them.
    s.setState(st => ({
      draft: { ...st.draft, model: 'qwen-2.1-bf16', prompt: 'test prompt', ggufRepo: 'org/stale', ggufFile: 'stale.gguf' },
    }))
    let submitted = null
    const origGen = clientMod.api.generate
    const origStatus = clientMod.api.status
    clientMod.api.generate = async payload => {
      submitted = payload
      // Simulate concurrent promptHist update arriving while generate() is awaiting.
      s.setState({ promptHist: ['concurrent prompt'] })
      return { ok: true, id: 'job_1' }
    }
    clientMod.api.status = async () => makeStatus()
    try {
      await s.getState().generate()
    } finally {
      clientMod.api.generate = origGen
      clientMod.api.status = origStatus
    }
    assert.ok(submitted)
    assert.equal(submitted.custom_transformer_repo, undefined)
    assert.equal(submitted.custom_transformer_file, undefined)
    // Latest promptHist update was preserved rather than overwritten by a stale closure.
    assert.deepEqual(s.getState().promptHist, ['test prompt', 'concurrent prompt'])
  })

  test('alignVideoFrames clamps before aligning onto 17*n+5 grid', () => {
    // <5s clip (e.g. 96 frames) with frames_min=120 must align to 124 (17*7+5), not unaligned 120.
    assert.equal(stageMod.alignVideoFrames(96, 120, 345), 124)
    assert.equal(stageMod.alignVideoFrames(120, 120, 345), 124)
    assert.equal(stageMod.alignVideoFrames(124, 120, 345), 124)
    assert.equal(stageMod.alignVideoFrames(125, 120, 345), 141)
    assert.equal(stageMod.alignVideoFrames(500, 120, 345), 345)
  })

  test('errorCopy resolves reason when code is passed first and reason second', () => {
    const byReason = agentCopyMod.errorCopy('state_conflict', 'mid_turn_disconnect')
    assert.equal(byReason.text, '回复中途连接中断')
    const byCodeFallback = agentCopyMod.errorCopy('invalid_argument', 'unregistered freeform reason')
    assert.equal(byCodeFallback.text, '参数有误')
    assert.notEqual(byCodeFallback.text, agentCopyMod.errorCopy('internal_error').text)
  })
})

describe('per-model video timing', () => {
  test('selecting another video model changes duration, allowed inputs and precision', async () => {
    const { videoProfile, switchVideoModel, videoWindowSeconds } = await vite.ssrLoadModule('/src/lib/videoProfile.ts')
    const preview = {
      id: 'preview-12', label: 'Preview', repo: 'test/preview', default_frames: 13,
      workflows: ['t2va'], precisions: [],
      frame_alignment: { min: 5, max: 29, fps: 12, step: 4, offset: 1, valid_values: [5, 9, 13, 17, 21, 25, 29] },
      frame_presets: [{ frames: 13, label: '1 秒', duration_s: 1.08 }],
    }
    const profile = videoProfile('test/preview', [preview])
    assert.equal(profile.label, 'Preview')
    assert.equal(profile.alignment.fps, 12)
    assert.equal(videoWindowSeconds(14, profile.alignment), 17 / 12)
    assert.deepEqual(profile.presets, preview.frame_presets)
    assert.deepEqual(switchVideoModel(profile, 'ref2va', 124), { workflow: 't2va', frames: 13 })
    assert.deepEqual(switchVideoModel(profile, 't2va', 21), { workflow: 't2va', frames: 21 })
    assert.equal(profile.supportsQuantization, false)
    assert.equal(videoProfile('owner/custom-h3').alignment.fps, 24)

    resetStore()
    const store = storeMod.useStore
    store.setState({ cfg: { ...SAMPLE_CONFIG, video_models: [preview] } })
    store.getState().setWorkspace('video')
    const switched = switchVideoModel(profile, 'ref2va', 124)
    assert.equal(await storeMod.applyAssistantComposerPatch({
      workspace: 'video', base_revision: store.getState().draftRevision,
      changes: { model: preview.id, workflow: switched.workflow, num_frames: switched.frames },
    }), true)
    const context = storeMod.assistantComposerContext()
    assert.equal(context.num_frames, 13)
    assert.equal(context.workflow, 't2va')
    assert.equal(Object.hasOwn(context, 'h3_precision'), false)
  })
})
