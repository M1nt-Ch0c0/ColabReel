import assert from 'node:assert/strict'
import { after, before, describe, test } from 'node:test'
import { workflowTestServer, makeRun, makeStep, makeWf } from './workflow-fixture.mjs'

let vite, useStore
before(async () => {
  vite = await workflowTestServer()
  ;({ useStore } = await vite.ssrLoadModule('/src/store/store.ts'))
})
after(async () => { await vite?.close() })

describe('workflow commands without a mounted canvas', () => {
  async function setup(t, overrides = {}) {
    const { api } = await vite.ssrLoadModule('/src/api/client.ts')
    const apiBefore = { ...api.wf }
    const before = useStore.getState()
    t.after(() => {
      Object.assign(api.wf, apiBefore)
      useStore.setState(before, true)
    })
    const log = []
    useStore.setState({
      workspace: 'workflow', wfData: { runs: [], step_catalog: [], builtin: [] },
      wfRun: null, wfDraft: null, loadWf: async () => {}, toast: (...args) => log.push(args), ...overrides,
    })
    const navigation = await vite.ssrLoadModule('/src/features/workflow/workspace/workflowCommands.ts')
    const { runCommands } = await vite.ssrLoadModule('/src/features/workflow/workspace/runCommands.ts')
    const { draftCommands } = await vite.ssrLoadModule('/src/features/workflow/workspace/draftCommands.ts')
    const { getRunCoordinator } = await vite.ssrLoadModule('/src/features/workflow/workspace/runCoordinator.ts')
    return { ...navigation, runCommands, draftCommands, api: api.wf, log, getRunCoordinator }
  }

  test('apply, refresh and resume all use the latest saved revision', async t => {
    const run = makeRun({ id: 'wr_headless', status: 'paused' })
    const { api, runCommands } = await setup(t, { wfRun: run })
    const calls = []
    api.update = async (id, body) => {
      calls.push(['update', id, body.if_revision])
      return { run: { ...run, topic: body.topic, editor_revision: 'rev2' } }
    }
    api.run = async id => ({ run: { ...run, id, topic: 'remote', editor_revision: 'rev3', updated_at: 3 } })
    api.resume = async (id, rev) => {
      calls.push(['resume', id, rev])
      return { run: { ...run, id, status: 'running', topic: 'remote', editor_revision: 'rev4', updated_at: 4 } }
    }
    const { binding } = runCommands(run)
    await binding.apply({ topic: 'local', workflow: makeWf() }, 'rev1')
    assert.equal(useStore.getState().wfRun.topic, 'local')
    await binding.refresh()
    assert.equal(useStore.getState().wfRun.topic, 'remote')
    await binding.run({})
    assert.deepEqual(calls, [['update', run.id, 'rev1'], ['resume', run.id, 'rev3']])
    assert.equal(useStore.getState().wfRun.status, 'running')
  })

  test('rejects stale and duplicate commands, keeps a later local edit during apply', async t => {
    const run = makeRun({ id: 'wr_local_overlap' })
    const { api, runCommands, getRunCoordinator } = await setup(t, { wfRun: run })
    const { binding } = runCommands(run)
    const saved = Promise.withResolvers()
    let writes = 0
    api.update = () => { ++writes; return saved.promise }
    const editor = { topic: 'assistant', workflow: makeWf() }
    await assert.rejects(binding.apply(editor, 'old'), { code: 'revision_conflict' })
    const first = binding.apply(editor, 'rev1')
    await assert.rejects(binding.apply(editor, 'rev1'), { code: 'busy' })
    const coord = getRunCoordinator(run.id)
    coord.editGeneration++
    coord.retainedDraft = { ...editor, topic: 'new local' }
    useStore.getState().setWfRun({ ...run, topic: 'new local' })
    saved.resolve({ run: { ...run, topic: editor.topic, editor_revision: 'rev2' } })
    await first
    assert.equal(writes, 1)
    assert.equal(useStore.getState().wfRun.topic, 'new local')
    assert.equal(coord.retainedDraft.topic, 'new local')
    assert.equal(coord.acknowledgedRevision, 'rev2')
  })

  test('only the latest navigation wins, the guard also applies across workspace changes', async t => {
    const { api, openRun, openDraft } = await setup(t, { workspace: 'image' })
    const late = Promise.withResolvers()
    api.run = () => late.promise
    const first = openRun('wr_old')
    const draftId = 'd'.repeat(32)
    await openDraft(makeWf(), { draftId, topic: 'new' })
    late.resolve({ run: makeRun({ id: 'wr_old' }) })
    await first
    assert.equal(useStore.getState().wfDraft?.draftId, draftId)
    assert.equal(useStore.getState().wfRun, null)
    await openRun('wr_old', { auto: true, guard: () => false })
    assert.equal(useStore.getState().wfDraft?.draftId, draftId)
    assert.equal(useStore.getState().workspace, 'workflow')
  })

  test('a newer edit blocks a response for a background draft, even with the same draft id', async t => {
    const { openDraft, draftCommands } = await setup(t)
    const draftId = 'b'.repeat(32)
    await openDraft(makeWf(), { draftId })
    const cmd = draftCommands(useStore.getState().wfDraft)
    const token = cmd.binding.getEditorToken()
    cmd.setTopic('later')
    useStore.getState().setWorkspace('image')
    const { applyDraftEditor } = await vite.ssrLoadModule('/src/features/workflow/workspace/draftCommands.ts')
    const next = { topic: 'reply', workflow: makeWf() }
    assert.equal(applyDraftEditor(draftId, next, token), null)
    assert.equal(useStore.getState().wfDraft.topic, 'later')
    const fresh = cmd.binding.getEditorToken()
    assert.equal(applyDraftEditor(draftId, next, fresh).topic, 'reply')
    assert.equal(useStore.getState().workspace, 'image')
    assert.equal(applyDraftEditor(draftId, next, fresh), null)
  })

  test('pending confirmation and file state survive navigation without replaying an old confirmation', async t => {
    const { openDraft, draftCommands } = await setup(t)
    const draftId = 'c'.repeat(32)
    const workflow = makeWf({ steps: [{ ...makeStep('in'), type: 'asset_input' }] })
    await openDraft(workflow, { draftId, pendingAction: { exchangeId: 'one', action: {}, fingerprint: 'first' } })
    const old = draftCommands(useStore.getState().wfDraft)
    const file = new File(['bytes'], 'picked.png')
    old.local('in').change([file])
    useStore.getState().setWorkspace('image')
    await openDraft(workflow, { draftId })
    assert.equal(draftCommands(useStore.getState().wfDraft).local('in').files[0], file)
    useStore.getState().updateWfDraft(prev => ({ ...prev, pendingAction: { ...prev.pendingAction, exchangeId: 'two' } }))
    old.binding.consumePendingAction()
    assert.equal(useStore.getState().wfDraft.pendingAction.exchangeId, 'two')
    draftCommands(useStore.getState().wfDraft).binding.consumePendingAction()
    assert.equal(useStore.getState().wfDraft.pendingAction, null)
  })

  test('lost create response leaves confirmation retryable and reuses the draft request id', async t => {
    const { api, openDraft, draftCommands } = await setup(t)
    const draftId = '4'.repeat(32)
    const pendingAction = { exchangeId: 'x', action: {}, fingerprint: 'first' }
    await openDraft(makeWf(), { draftId, topic: 'pending', pendingAction })
    const { binding } = draftCommands(useStore.getState().wfDraft)
    const creates = []
    const run = makeRun({ id: 'wr_' + draftId, topic: 'pending' })
    api.createRun = async body => {
      creates.push(body.request_id)
      if (creates.length === 1) throw Error('response lost')
      return { run }
    }
    api.start = async () => ({ run: { ...run, status: 'running' } })
    assert.equal(await binding.run({}), false)
    assert.equal(useStore.getState().wfDraft.pendingAction, pendingAction)
    assert.equal(await binding.run({}), true)
    assert.deepEqual(creates, [draftId, draftId])
    assert.equal(useStore.getState().wfRun.status, 'running')
  })

  test('draft apply and double start share one request even without a view', async t => {
    const { api, openDraft, draftCommands } = await setup(t)
    const draftId = 'a'.repeat(32)
    await openDraft(makeWf(), { draftId, topic: 'before' })
    const { binding } = draftCommands(useStore.getState().wfDraft)
    const saved = await binding.apply({ topic: 'after', workflow: makeWf() }, null)
    assert.equal(saved.editor.topic, 'after')
    let creates = 0
    const run = makeRun({ id: 'wr_' + draftId, topic: 'after' })
    api.createRun = async body => {
      assert.equal(body.request_id, draftId)
      assert.equal(body.topic, 'after')
      ++creates
      return { run }
    }
    let starts = 0
    api.start = async (id, _, fresh, revision) => {
      assert.equal(id, run.id)
      assert.equal(revision, 'rev1')
      starts++
      return { run: { ...run, status: 'running' } }
    }
    await Promise.all([binding.run({}), binding.run({})])
    assert.equal(creates, 1)
    assert.equal(starts, 1)
    assert.equal(useStore.getState().wfRun.status, 'running')
    assert.equal(useStore.getState().wfDraft, null)
  })
})
