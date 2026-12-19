import assert from 'node:assert/strict'
import { after, before, describe, test } from 'node:test'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'

const __dirname = dirname(fileURLToPath(import.meta.url))
const webRoot = resolve(__dirname, '..')

function createMemoryStorage() {
  const map = new Map()
  return {
    getItem: k => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(String(k), String(v)) },
    removeItem: k => { map.delete(k) },
    clear: () => { map.clear() },
    key: i => [...map.keys()][i] ?? null,
    get length() { return map.size },
  }
}

Object.defineProperty(globalThis, 'localStorage', { value: createMemoryStorage(), configurable: true, writable: true })
globalThis.location ??= { search: '', pathname: '/', href: 'http://127.0.0.1/', hash: '' }
globalThis.window ??= {
  location: globalThis.location,
  localStorage: globalThis.localStorage,
  addEventListener: () => {},
  removeEventListener: () => {},
  setTimeout: globalThis.setTimeout,
  clearTimeout: globalThis.clearTimeout,
  matchMedia: () => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} }),
}
globalThis.document ??= {
  visibilityState: 'visible',
  hidden: false,
  documentElement: { dataset: {}, style: { setProperty: () => {} } },
  addEventListener: () => {},
  removeEventListener: () => {},
}

let vite
let plainSnippet
let AGENT_COPY, STEP_OUTPUT_COPY, errorCopy, findBannedTerms
let activeStepJob, formatStepLiveProgress
let isStaleStepOutput, partialStepProgress, pausedReviewStepIds
let normalizeWorkflowDef, normalizeWorkflowRun, toWorkflowDraftWire
let isHostRecoveredAfterDisconnect, resolveEditorOutcome, snapshotFingerprint
let getSecondaryEditorSaveError, resolveDisconnectReason
let shouldAdvanceHostHealth
let isPendingRunActionVisible
let mergeHistory
let reconcileDetachedOutcome
let isDescriptionDirty, resolveDescriptionCommit
let tryRebaseRunEdits, canCommitAgentRefresh
let shouldConflictInitialDraftCreate
let useStore, toRunSummary, mergeRunSummary
let resolveNodeGpuLabel
let dedupeImageModelOptions
let sourceAssetCount

const makeStep = (id, name = '分镜') => ({
  id, name, type: 'llm_script', enabled: true, pause_after: false,
  config: { scene_count: 3, style_prompt: '' },
})

const makeWf = (over = {}) => ({
  id: 'wf1', name: '深夜拉面馆', description: '初始简介', steps: [makeStep('s1')], variables: {}, ...over,
})

const makeRun = (over = {}) => ({
  id: 'run_1', status: 'draft', topic: '雨夜拉面', editor_revision: 'rev1',
  workflow: makeWf(), step_states: {}, logs: [], assets: [], created_at: 1, updated_at: 1, ...over,
})

before(async () => {
  vite = await createServer({
    root: webRoot, configFile: false, appType: 'custom',
    server: { middlewareMode: true, hmr: false, watch: null, ws: false },
  })
  ;({ plainSnippet } = await vite.ssrLoadModule('/src/features/workflow/agent/plainSnippet.ts'))
  ;({ AGENT_COPY, STEP_OUTPUT_COPY, errorCopy, findBannedTerms } = await vite.ssrLoadModule('/src/features/workflow/agentCopy.ts'))
  ;({ activeStepJob, formatStepLiveProgress, resolveNodeGpuLabel } = await vite.ssrLoadModule('/src/features/workflow/NodeCanvas.tsx'))
  ;({ isStaleStepOutput, partialStepProgress, pausedReviewStepIds } = await vite.ssrLoadModule('/src/features/workflow/workspace/workflowTypes.ts'))
  ;({ normalizeWorkflowDef, normalizeWorkflowRun, toWorkflowDraftWire } = await vite.ssrLoadModule('/src/api/types.ts'))
  ;({ isHostRecoveredAfterDisconnect, resolveEditorOutcome, snapshotFingerprint } = await vite.ssrLoadModule('/src/features/workflow/agent/agentTypes.ts'))
  ;({ getSecondaryEditorSaveError, resolveDisconnectReason } = await vite.ssrLoadModule('/src/features/workflow/agent/AgentErrorRow.tsx'))
  ;({ shouldAdvanceHostHealth } = await vite.ssrLoadModule('/src/features/workflow/agent/useAgentHost.ts'))
  ;({ isPendingRunActionVisible } = await vite.ssrLoadModule('/src/features/workflow/agent/agentSelectors.ts'))
  ;({ mergeHistory } = await vite.ssrLoadModule('/src/features/workflow/agent/agentHistory.ts'))
  ;({ reconcileDetachedOutcome } = await vite.ssrLoadModule('/src/features/workflow/agent/useAgentTimeline.ts'))
  ;({ isDescriptionDirty, resolveDescriptionCommit } = await vite.ssrLoadModule('/src/features/workflow/workspace/WorkflowDescription.tsx'))
  ;({ tryRebaseRunEdits, canCommitAgentRefresh } = await vite.ssrLoadModule('/src/features/workflow/workspace/useRunEditor.ts'))
  ;({ shouldConflictInitialDraftCreate } = await vite.ssrLoadModule('/src/features/workflow/workspace/useDraftWorkflow.ts'))
  ;({ useStore, toRunSummary, mergeRunSummary } = await vite.ssrLoadModule('/src/store/store.ts'))
  ;({ dedupeImageModelOptions } = await vite.ssrLoadModule('/src/lib/modelHint.ts'))
  ;({ sourceAssetCount } = await vite.ssrLoadModule('/src/features/workflow/NodeFields.tsx'))
})

after(async () => { await vite?.close() })

describe('#99-fe plainSnippet', () => {
  test('strips headings, emphasis, code, fences, links, tables and stays idempotent', () => {
    const samples = [
      '### 方案 **6 × 10s** 与 `image_gen` [文档](https://example.com) **截断',
      '```ts\nconst x = 1\n```\n| 镜头 | 画面 |\n| --- | --- |\n| 1 | 雨夜<br/>霓虹 |',
      '> - ***重点*** 与 ~~旧方案~~ 和 ![图](https://a.test/i.png)',
      '保留 snake_case_var 和 2 * 3 = 6 与 \\# 标题',
      '---\n普通正文',
    ]
    assert.equal(plainSnippet(samples[0]), '方案 6 × 10s 与 image_gen 文档 截断')
    assert.equal(plainSnippet(samples[1]), 'const x = 1 镜头 画面 1 雨夜 霓虹')
    assert.equal(plainSnippet(samples[2]), '重点 与 旧方案 和 图')
    assert.equal(plainSnippet(samples[3]), '保留 snake_case_var 和 2 * 3 = 6 与 标题')
    assert.equal(plainSnippet(samples[4]), '普通正文')
    for (const s of samples) {
      const once = plainSnippet(s)
      assert.equal(plainSnippet(once), once, `not idempotent: ${once}`)
    }
  })

  test('slices to 320 chars first (O(1)) without splitting surrogate pairs', () => {
    const huge = `${'a'.repeat(319)}😀${'**'.repeat(25000)}`
    const t0 = performance.now()
    const out = plainSnippet(huge)
    assert.ok(performance.now() - t0 < 100)
    assert.equal(out.length, 319)
    assert.ok(!/[\ud800-\udfff]/.test(out))
  })
})

describe('#110-fe host disconnect copy & health watermark', () => {
  test('never shows offline copy when genuinely connected, and blocks stale cached recovery', () => {
    const liveRecovered = isHostRecoveredAfterDisconnect({
      connected: true, hostHealthySeq: 2, hostDisconnectWatermark: 2, disconnectedAtSeq: 2,
    })
    assert.equal(liveRecovered, true)
    const reasonOk = resolveDisconnectReason({
      code: 'host_disconnected', rawReason: 'mid_turn_disconnect', hasToolsOrAnswer: true, recovered: liveRecovered,
    })
    assert.equal(reasonOk, 'mid_turn_reconnected')
    assert.equal(errorCopy('host_disconnected', reasonOk).text, '回复中途连接中断，助手端已恢复')

    const staleCached = isHostRecoveredAfterDisconnect({
      connected: true, hostHealthySeq: 1, hostDisconnectWatermark: 2, disconnectedAtSeq: 2,
    })
    assert.equal(staleCached, false)
    const reasonStillDown = resolveDisconnectReason({
      code: 'host_disconnected', rawReason: 'mid_turn_disconnect', hasToolsOrAnswer: true, recovered: staleCached,
    })
    assert.equal(reasonStillDown, 'mid_turn_disconnect')
    assert.equal(errorCopy('host_disconnected', reasonStillDown).text, '回复中途连接中断')

    const nonMidTurnRecovered = resolveDisconnectReason({
      code: 'host_disconnected', rawReason: 'host_offline', hasToolsOrAnswer: false, recovered: true,
    })
    assert.equal(nonMidTurnRecovered, 'host_reconnected')
    assert.ok(!errorCopy('host_disconnected', nonMidTurnRecovered).text.includes('没连上'))

    assert.equal(shouldAdvanceHostHealth(true, 1, 2), false)
    assert.equal(shouldAdvanceHostHealth(true, 2, 2), true)
    assert.equal(shouldAdvanceHostHealth(false, 2, 2), false)
  })
})

describe('#111-fe recoverable editor snapshot & base_revision', () => {
  test('detached stopped draft auto-applies when clean, blocks clobbering when user edited', async () => {
    const baseWf = makeWf()
    const nextWf = makeWf({ name: '更新后拉面馆' })
    const baseEditor = { topic: '雨夜拉面', workflow: baseWf }
    const nextEditor = { topic: '雨夜拉面', workflow: nextWf }
    const baseToken = { localEditSequence: 1, fingerprint: snapshotFingerprint(baseEditor) }

    // Clean draft: applies staged snapshot cleanly
    let appliedArg = null
    const patchesClean = []
    await reconcileDetachedOutcome({
      row: { id: 't1', user: '改名', answer: '', tools: [], state: 'stopped', editor: nextEditor, base_revision: null },
      handoff: { id: 't1', key: 'wr_1', baseToken, baseEditor },
      activeKeyRef: { current: 'wr_1' },
      latestBinding: {
        current: {
          editor: baseEditor, localEditSequence: 1,
          getEditorToken: () => baseToken,
          apply: async ed => { appliedArg = ed; return { editor: ed, token: { localEditSequence: 2, fingerprint: snapshotFingerprint(ed) } } },
          openRun: () => {}, run: () => {},
        },
      },
      dispatch: a => patchesClean.push(a),
      handledRemoteEditors: { current: new Set() },
    })
    assert.equal(appliedArg?.workflow.name, '更新后拉面馆')
    assert.equal(patchesClean[0]?.patch?.editor_saved, true)

    // Dirty human edit during turn: never clobbers!
    let dirtyApplied = false
    const patchesDirty = []
    await reconcileDetachedOutcome({
      row: { id: 't2', user: '改名', answer: '', tools: [], state: 'error', editor: nextEditor, base_revision: null },
      handoff: { id: 't2', key: 'wr_1', baseToken, baseEditor },
      activeKeyRef: { current: 'wr_1' },
      latestBinding: {
        current: {
          editor: { topic: '人类改了主题', workflow: baseWf }, localEditSequence: 2,
          getEditorToken: () => ({ localEditSequence: 2, fingerprint: 'changed' }),
          apply: async ed => { dirtyApplied = true; return ed },
          openRun: () => {}, run: () => {},
        },
      },
      dispatch: a => patchesDirty.push(a),
      handledRemoteEditors: { current: new Set() },
    })
    assert.equal(dirtyApplied, false)
    assert.equal(patchesDirty[0]?.patch?.editor_conflict, true)
  })

  test('secondary save failure surfaces recovery action & mergeHistory retains snapshot fields', () => {
    const editor = { topic: 't', workflow: makeWf() }
    const sec = getSecondaryEditorSaveError({
      state: 'stopped', editor_saved: false, editor_error_code: 'internal_error', editor,
    })
    assert.deepEqual(sec, { code: 'internal_error', hasSnapshot: true, duplicatePrimaryText: false })
    assert.equal(getSecondaryEditorSaveError({ state: 'stopped', editor_conflict: true, editor_saved: false, editor }), null)
    assert.equal(resolveEditorOutcome({ runId: 'r1', attached: true, outcome: { editor_saved: false, editor_error_code: 'internal_error' }, editor }).kind, 'error')

    const merged = mergeHistory(
      [{ id: 'e1', user: 'u', answer: '', tools: [], state: 'error', error_code: 'host_disconnected', error_reason: 'mid_turn_disconnect', base_revision: 'rev1', editor }],
      [{ id: 'e1', user: 'u', answer: '', tools: [], state: 'error', error: { code: 'host_disconnected', disconnectedAtSeq: 3 } }],
    )
    assert.equal(merged[0].error_reason, 'mid_turn_disconnect')
    assert.equal(merged[0].base_revision, 'rev1')
    assert.equal(merged[0].error?.disconnectedAtSeq, 3)
    assert.ok(merged[0].editor)

    // R1-11: timeline poll must not resurrect already-recovered save failure
    const afterRecover = mergeHistory(
      [{ id: 'e2', user: 'u', answer: '', tools: [], state: 'stopped', editor_saved: false, editor_error_code: 'internal_error', editor }],
      [{ id: 'e2', user: 'u', answer: '', tools: [], state: 'stopped', applied: '已更新工作流', editor_saved: true, editor_conflict: false, editor_error_code: null, editor: null }],
    )
    assert.equal(afterRecover[0].editor_saved, true)
    assert.equal(afterRecover[0].editor, null)
    assert.equal(afterRecover[0].editor_error_code, null)
    assert.equal(afterRecover[0].applied, '已更新工作流')
  })
})

describe('#107-fe promoted auto-open guards & pendingAction validation', () => {
  test('R1-04/R1-05: detached promotion respects nav/files guards & validates pendingAction by editorRevision', async () => {
    useStore.setState({ workspace: 'workflow', loadWf: async () => {} })
    const baseEditor = { topic: '雨夜', workflow: makeWf() }
    const baseToken = { localEditSequence: 1, fingerprint: snapshotFingerprint(baseEditor) }
    const row = {
      id: 'p1', user: '创建', answer: '好了', tools: [], state: 'done',
      created_run_id: 'run_new', base_revision: 'rev_promoted', run_request: { step_id: '', single_step: false },
    }

    // 1. Explicit navigation or unuploaded local files block auto-open
    let opened = null
    for (const overrides of [{ getNavIntentSeq: () => 2 }, { getNavIntentSeq: () => 1, hasPendingFiles: () => true }]) {
      await reconcileDetachedOutcome({
        row,
        handoff: { id: 'p1', key: 'as_1', baseToken, baseEditor, navIntentSeq: 1 },
        activeKeyRef: { current: 'as_1' },
        latestBinding: {
          current: {
            editor: baseEditor, localEditSequence: 1, ...overrides,
            apply: async e => e, openRun: (id, opts) => { opened = { id, opts } }, run: () => {},
          },
        },
        dispatch: () => {},
        handledRemoteEditors: { current: new Set() },
      })
      assert.equal(opened, null)
    }

    // 2. Clean untouched draft auto-opens directly without carriedChat handoff
    await reconcileDetachedOutcome({
      row,
      handoff: { id: 'p1', key: 'as_1', baseToken, baseEditor, navIntentSeq: 2 },
      activeKeyRef: { current: 'as_1' },
      latestBinding: {
        current: {
          editor: baseEditor, localEditSequence: 1,
          getNavIntentSeq: () => 2, hasDirtyInlineEdit: () => false, hasPendingFiles: () => false,
          apply: async e => e, openRun: (id, opts) => { opened = { id, opts } }, run: () => {},
        },
      },
      dispatch: () => {},
      handledRemoteEditors: { current: new Set() },
    })
    assert.equal(opened?.id, 'run_new')
    assert.equal(opened?.opts?.auto, true)

    // R1-04: saved run matches promoted editorRevision even when workflow differs from blank fingerprint
    const pa = {
      exchangeId: 'p1',
      action: row.run_request,
      fingerprint: snapshotFingerprint(baseEditor),
      editorRevision: 'rev_promoted',
    }
    const promotedEditor = { topic: '新主题', workflow: makeWf({ name: '已创建工作流' }) }
    assert.equal(isPendingRunActionVisible({
      pendingAction: pa,
      binding: { runId: 'run_new', editor: promotedEditor, getRevision: () => 'rev_promoted', localEditSequence: 0 },
    }), true)
    assert.equal(isPendingRunActionVisible({
      pendingAction: pa,
      binding: { runId: 'run_new', editor: promotedEditor, getRevision: () => 'rev_promoted', localEditSequence: 1 },
    }), false)
    assert.equal(isPendingRunActionVisible({
      pendingAction: pa,
      binding: { runId: 'run_new', editor: promotedEditor, getRevision: () => 'rev_other', localEditSequence: 0 },
    }), false)
  })
})

describe('#116-fe description blur guard & legacy tolerance', () => {
  test('blur without editing never undoes a newly persisted assistant edit', () => {
    assert.equal(isDescriptionDirty(true, '旧简介', '旧简介'), false)
    assert.equal(isDescriptionDirty(true, '新简介', '旧简介'), true)
    assert.deepEqual(
      resolveDescriptionCommit({ draft: '旧简介', baseDescription: '旧简介', currentValue: '助手新简介' }),
      { kind: 'noop' },
    )
    const upd = resolveDescriptionCommit({ draft: '  用户新简介  ', baseDescription: '旧简介', currentValue: '旧简介' })
    assert.equal(upd.kind, 'update')
    assert.equal(upd.value, '用户新简介')
  })

  test('normalizes legacy workflows missing description or id', () => {
    const legacyWf = { name: '旧模板', steps: [makeStep('s1')] }
    const norm = normalizeWorkflowDef(legacyWf)
    assert.equal(norm.id, '')
    assert.equal(norm.description, '')
    const wire = toWorkflowDraftWire(legacyWf)
    assert.equal(wire.description, '')
    const normRun = normalizeWorkflowRun(makeRun({ workflow: legacyWf }))
    assert.equal(normRun.workflow.description, '')
  })
})

describe('#135 rebase & copy contracts (#98/#101/#108)', () => {
  test('tryRebaseRunEdits merges disjoint edits and fails closed on conflicting fields or missing base', () => {
    const base = { topic: '旧主题', workflow: makeWf({ description: '旧简介' }) }
    const local = { topic: '新主题', workflow: makeWf({ description: '旧简介' }) }
    const remote = makeRun({ topic: '旧主题', workflow: makeWf({ description: '助手简介' }) })
    const ok = tryRebaseRunEdits(base, local, remote, [])
    assert.equal(ok.ok, true)
    assert.equal(ok.draft.topic, '新主题')
    assert.equal(ok.draft.workflow.description, '助手简介')

    const conflict = tryRebaseRunEdits(base, { topic: '旧主题', workflow: makeWf({ description: '我的简介' }) }, remote, [])
    assert.equal(conflict.ok, false)
    assert.equal(conflict.message, AGENT_COPY.conflict.rebaseFieldConflict)

    const noBase = tryRebaseRunEdits(undefined, local, remote, [])
    assert.equal(noBase.ok, false)
    assert.equal(noBase.message, AGENT_COPY.conflict.rebaseNoBase)
  })

  test('AGENT_COPY.agent.topbar & session copy satisfy contract with zero banned terms', () => {
    assert.deepEqual(Object.keys(AGENT_COPY.agent.topbar).sort(), ['close', 'connect', 'connectTitle', 'connected', 'open'])
    for (const val of Object.values(AGENT_COPY.agent.topbar)) {
      assert.deepEqual(findBannedTerms(val, 'ui'), [])
    }
    assert.ok(AGENT_COPY.agent.session.backToSettings)
    assert.ok(AGENT_COPY.agent.session.untitledWorkflow)
  })

  test('R1-01 & R1-07: initial draft create detects promoted mismatch & refreshAgent rejects stale ackRev', () => {
    const localDraft = { topic: '用户修改后的主题', workflow: makeWf() }
    const promotedRemote = makeRun({ topic: '助手创建的旧主题', workflow: makeWf() })
    assert.equal(shouldConflictInitialDraftCreate(localDraft, promotedRemote, [], new Set()), true)
    assert.equal(shouldConflictInitialDraftCreate({ topic: promotedRemote.topic, workflow: makeWf() }, promotedRemote, [], new Set()), false)
    const withForeignAsset = makeRun({ topic: promotedRemote.topic, workflow: makeWf(), assets: [{ filename: 'a.png' }] })
    assert.equal(shouldConflictInitialDraftCreate({ topic: promotedRemote.topic, workflow: makeWf() }, withForeignAsset, [], new Set()), true)

    // R2-1: canonicalizable video_gen model repo ID matches canonical short ID without false 409
    const vStep = model => ({ id: 'v1', name: '视频', type: 'video_gen', enabled: true, pause_after: false, config: { model } })
    const repoDraft = { topic: '雨夜拉面', workflow: makeWf({ steps: [vStep('MiniMaxAI/MiniMax-H3')] }) }
    const canonRun = makeRun({ topic: '雨夜拉面', workflow: makeWf({ steps: [vStep('minimax-h3')] }) })
    assert.equal(shouldConflictInitialDraftCreate(repoDraft, canonRun, [], new Set()), false)
    const diffDraft = { topic: '雨夜拉面', workflow: makeWf({ steps: [vStep('wan-2.1')] }) }
    assert.equal(shouldConflictInitialDraftCreate(diffDraft, canonRun, [], new Set()), true)

    assert.equal(canCommitAgentRefresh({ startEditGen: 1, liveEditGen: 1, startAckRev: 'rev1', liveAckRev: 'rev2', hasPending: false, hasRetainedDraft: false }), false)
    assert.equal(canCommitAgentRefresh({ startEditGen: 1, liveEditGen: 1, startAckRev: 'rev1', liveAckRev: 'rev1', hasPending: false, hasRetainedDraft: false }), true)
    assert.equal(canCommitAgentRefresh({ startEditGen: 1, liveEditGen: 1, startAckRev: 'rev1', liveAckRev: 'rev1', hasPending: true, hasRetainedDraft: false }), false)
  })
})

describe('#126/#132/#147/#151/#155 workflow progress, stale outputs, checkpoints, and copy', () => {
  test('#126 formatStepLiveProgress & activeStepJob bind scene progress structurally without localized checks', () => {
    const denoise = { label: '图像去噪', pct: 3, detail: '1/35', rate: '82.1s/step' }
    assert.equal(
      formatStepLiveProgress('正在生成关键帧 1/6：雨夜进店', denoise),
      '正在生成关键帧 1/6：雨夜进店 · 图像去噪 3% · 1/35 · 82.1s/step',
    )
    assert.equal(formatStepLiveProgress('准备中…', denoise, { preparing: true }), '图像去噪 3% · 1/35 · 82.1s/step')
    assert.equal(formatStepLiveProgress('正在生成关键帧 1/6：雨夜进店', null), '正在生成关键帧 1/6：雨夜进店')
    assert.equal(formatStepLiveProgress('', denoise), '图像去噪 3% · 1/35 · 82.1s/step')
    assert.equal(formatStepLiveProgress('图像去噪 3%', '图像去噪 3%'), '图像去噪 3%')

    const imgStep = { id: 'keyframes', name: '关键帧', type: 'image_gen', enabled: true, pause_after: false, config: {} }
    const status = {
      running: [
        { id: 'j_old', mode: 'image', workflow_run_id: 'wr_1', workflow_step_id: 'keyframes', progress: { label: '图像去噪', pct: 99 } },
        { id: 'j_cur', mode: 'image', workflow_run_id: 'wr_1', workflow_step_id: 'keyframes', progress: { label: '图像去噪', pct: 5 } },
      ],
    }
    assert.equal(activeStepJob(imgStep, status, 'wr_1', 'j_cur')?.id, 'j_cur')
    assert.equal(activeStepJob(imgStep, status, 'wr_1', 'j_next'), null)
  })

  test('#132 & #151 partialStepProgress, isStaleStepOutput, and pausedReviewStepIds guard', () => {
    const partialErr = { status: 'error', progress: '执行失败', error: 'lost', output: { partial: true, completed: 2, total: 6, round_ids: ['001', '002'] } }
    assert.deepEqual(partialStepProgress(partialErr), { completed: 2, total: 6 })
    assert.equal(isStaleStepOutput(partialErr), false)

    const stalePartial = { ...partialErr, status: 'pending', stale: true }
    assert.equal(partialStepProgress(stalePartial), null)
    assert.equal(isStaleStepOutput(stalePartial), true)

    const stalePending = { status: 'pending', progress: '', error: '', stale: true, output: { scenes: [{ index: 1 }] } }
    assert.equal(isStaleStepOutput(stalePending), true)
    assert.equal(partialStepProgress(stalePending), null)

    // Legacy pending-with-output (without explicit stale flag) is still detected as stale, unless partial
    assert.equal(isStaleStepOutput({ status: 'pending', progress: '', error: '', output: { images: [{ filename: 'a.png' }] } }), true)
    assert.equal(isStaleStepOutput({ status: 'pending', progress: '', error: '', output: { partial: true, completed: 1, total: 3 } }), false)

    const run = makeRun({
      status: 'paused',
      paused_step_id: '',
      paused_step_ids: [],
      pause_reason: '步骤配置已更新，继续将重新执行「分镜」（旧产出将被覆盖）',
      workflow: makeWf({ steps: [makeStep('assets', '人设'), makeStep('script', '分镜')] }),
      step_states: {
        assets: { status: 'done', output: { count: 1 }, error: '', progress: '已完成' },
        script: stalePending,
      },
    })
    assert.deepEqual(pausedReviewStepIds(run), [])
  })

  test('all nodeFields, graph, workspace, rich stream block, and STEP_OUTPUT_COPY strings have zero banned chrome terms', () => {
    const collectStrings = (obj) => {
      const out = []
      for (const value of Object.values(obj)) {
        if (typeof value === 'string') out.push(value)
        else if (typeof value === 'function') {
          try { out.push(String(value(35, 5, 8, false))) } catch { /* skip typed callback */ }
        } else if (value && typeof value === 'object') {
          out.push(...collectStrings(value))
        }
      }
      return out
    }
    const samples = [
      ...collectStrings(AGENT_COPY.nodeFields),
      ...collectStrings(AGENT_COPY.graph),
      ...collectStrings(AGENT_COPY.workspace),
      ...collectStrings(AGENT_COPY.agent.thinking),
      ...collectStrings(AGENT_COPY.agent.plan),
      ...collectStrings(AGENT_COPY.agent.hostApproval),
      ...collectStrings(AGENT_COPY.agent.markdown),
      ...collectStrings(AGENT_COPY.runStatus),
      AGENT_COPY.board.inspectStaleResult,
      AGENT_COPY.board.resumeRun,
      AGENT_COPY.board.resumeStep,
      AGENT_COPY.board.resumeFromHere,
      AGENT_COPY.board.restartStep,
      STEP_OUTPUT_COPY.staleTag,
      STEP_OUTPUT_COPY.staleWarning,
      STEP_OUTPUT_COPY.partialRunning(2, 6),
      STEP_OUTPUT_COPY.partialPaused(2, 6),
      STEP_OUTPUT_COPY.webQueryDirect,
      STEP_OUTPUT_COPY.webQueryScenes('harbor'),
      STEP_OUTPUT_COPY.webQueryFallback('lighthouse'),
      STEP_OUTPUT_COPY.webQueryCustom('cliff'),
    ]
    for (const text of samples) {
      assert.deepEqual(findBannedTerms(text, 'chrome'), [], `banned term in: ${text}`)
    }
  })

  test('ordered process blocks (thinking, plan, host_approval, assistant_segment, pendingQuestion) and coordinator conflict invariants', async () => {
    const reducerMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentReducer.ts')
    const queueMod = await vite.ssrLoadModule('/src/features/workflow/workspace/useRunSaveQueue.ts')
    const capsuleMod = await vite.ssrLoadModule('/src/features/workflow/AgentStatusCapsule.tsx')

    let st = reducerMod.INITIAL_AGENT_STATE
    st = reducerMod.agentReducer(st, {
      type: 'APPEND_EXCHANGE',
      exchange: { id: 't1', user: 'hi', answer: '', state: 'working', tools: [], blocks: [], fresh: true },
    })
    st = reducerMod.agentReducer(st, { type: 'APPEND_THINKING', id: 't1', text: 'first ', blockId: 'th-1' })
    st = reducerMod.agentReducer(st, { type: 'APPEND_THINKING', id: 't1', text: 'step', blockId: 'th-1' })
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_PLAN',
      id: 't1',
      items: [{ id: 'p1', content: 'analyze', status: 'in_progress' }],
    })
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_HOST_APPROVAL',
      id: 't1',
      state: 'waiting',
      summary: 'Confirm tool action',
    })
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_HOST_APPROVAL',
      id: 't1',
      state: 'resolved',
      summary: 'Confirm tool action',
    })
    st = reducerMod.agentReducer(st, { type: 'APPEND_DELTA', id: 't1', text: 'Answer ', blockId: 'txt-1' })
    st = reducerMod.agentReducer(st, { type: 'UPSERT_TEXT_SEGMENT', id: 't1', text: 'Final answer', blockId: 'txt-1' })

    const blocks = st.exchanges[0].blocks
    assert.deepEqual(blocks.map(b => b.type), ['thinking', 'plan', 'host_approval', 'text'])
    assert.equal(blocks[0].text, 'first step')
    assert.equal(blocks[2].state, 'resolved')
    assert.equal(blocks[3].text, 'Final answer')

    // pending_question hydration attaches unanswered question onto working exchange
    st = reducerMod.agentReducer(st, {
      type: 'MERGE_TIMELINE',
      key: 'k1',
      writing: true,
      saved: [{ id: 't1', user: 'hi', answer: 'Final answer', state: 'working', tools: [], blocks }],
      pendingQuestion: {
        request_id: 'q1',
        turn_id: 't1',
        questions: [{ id: 'f1', question: 'Pick?', options: [{ label: 'A' }] }],
        outcome: null,
        answers: null,
      },
    })
    assert.equal(st.exchanges[0].questions?.length, 1)
    assert.equal(st.exchanges[0].questions[0].request_id, 'q1')

    // Terminal exchange rejects late incremental SSE deltas/thinking/questions and working regression
    st = reducerMod.agentReducer(st, { type: 'AMEND_EXCHANGE', id: 't1', patch: { state: 'stale', answer: 'Final answer' } })
    const beforeLate = st.exchanges[0]
    st = reducerMod.agentReducer(st, { type: 'APPEND_DELTA', id: 't1', text: 'DUPLICATE' })
    st = reducerMod.agentReducer(st, { type: 'APPEND_THINKING', id: 't1', text: 'LATE' })
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_QUESTION',
      id: 't1',
      batch: { request_id: 'q-late', turn_id: 't1', questions: [{ id: 'f', question: 'Late?', options: [] }], outcome: null, answers: null },
    })
    assert.equal(st.exchanges[0], beforeLate, 'late incremental deltas/questions must be ignored once terminal')
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_SSE_EXCHANGE',
      key: 'k1',
      exchange: { id: 't1', user: 'hi', answer: 'working...', state: 'working', tools: [] },
    })
    assert.equal(st.exchanges[0].state, 'stale', 'working SSE frame must never regress terminal exchange')
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_SSE_EXCHANGE',
      key: 'k1',
      exchange: { id: 't1', user: 'hi', answer: 'Final answer', state: 'done', tools: [], blocks: [{ type: 'proposal', proposal_id: 'pr_1' }] },
      terminal: true,
    })
    assert.equal(st.exchanges[0].state, 'stale', 'terminal done SSE must preserve undismissed stale conflict state')
    st = reducerMod.agentReducer(st, {
      type: 'UPDATE_PROPOSAL',
      proposal: {
        proposal_id: 'pr_1', kind: 'shot', status: 'pending', expires_at: 9999999999,
        before: [], after: [], readset: [], target: { instruction: 'x' },
      },
    })
    assert.equal(st.exchanges[0].proposals?.some(p => p.proposal_id === 'pr_1'), true, 'UPDATE_PROPOSAL must hydrate proposals referenced in blocks[]')

    // Host approval waiting state maps to 'approval' in AgentStatusCapsule
    assert.equal(
      capsuleMod.hostState({ connected: true, routable: true, host_approval: { state: 'waiting' } }),
      'approval',
    )

    // recordShotConflict ALWAYS enforces status === 'conflict' and applyRunCoordinatorOverlays preserves edits
    queueMod.discardRunSaves('wr_coord')
    queueMod.recordShotConflict('wr_coord', 'output:script:s1:keyframe_prompt', {
      key: 'output:script:s1:keyframe_prompt',
      shortKey: 's1:keyframe_prompt',
      stepId: 'script',
      shotId: 's1',
      field: 'keyframe_prompt',
      localValue: 'local draft',
      remoteValue: 'remote draft',
      remoteVersion: 2,
      remoteGeneration: 1,
    }, {
      shot_id: 's1',
      field: 'keyframe_prompt',
      generation: 1,
      expected_version: 1,
      value: 'local draft',
    })
    const coord = queueMod.getRunCoordinator('wr_coord')
    assert.equal(coord.status, 'conflict')
    const remoteRun = makeRun({
      id: 'wr_coord',
      workflow: makeWf({ steps: [makeStep('script', '分镜')] }),
      step_states: {
        script: {
          status: 'done',
          progress: '',
          error: '',
          output: { scenes: [{ shot_id: 's1', generation: 1, field_versions: { keyframe_prompt: 2 }, keyframe_prompt: 'remote draft' }] },
        },
      },
    })
    const overlaid = queueMod.applyRunCoordinatorOverlays(remoteRun)
    assert.equal(overlaid.step_states.script.output.scenes[0].keyframe_prompt, 'local draft')
    queueMod.discardRunSaves('wr_coord')

    // safeStudioMediaUrl allows only same-origin studio media paths and blocks external/encoded/fragment traversal URLs
    const mdMod = await vite.ssrLoadModule('/src/features/workflow/ChatMarkdown.tsx')
    assert.equal(mdMod.safeStudioMediaUrl('/api/rounds/0042/thumb?v=1'), '/api/rounds/0042/thumb?v=1')
    assert.equal(mdMod.safeStudioMediaUrl('/api/workflows/runs/wr_1/assets/a.png'), '/api/workflows/runs/wr_1/assets/a.png')
    assert.equal(mdMod.safeStudioMediaUrl('/api/reference/first'), '/api/reference/first')
    assert.equal(mdMod.safeStudioMediaUrl('https://evil.example/a.png'), undefined)
    assert.equal(mdMod.safeStudioMediaUrl('//evil.example/a.png'), undefined)
    assert.equal(mdMod.safeStudioMediaUrl('/api/rounds/../secrets'), undefined)
    assert.equal(mdMod.safeStudioMediaUrl('/api/rounds/..#x'), undefined)
    assert.equal(mdMod.safeStudioMediaUrl('/api/rounds/%2e%2e/config'), undefined)
    assert.equal(mdMod.safeStudioMediaUrl('/api/rounds/..%2fconfig'), undefined)
    assert.equal(mdMod.safeStudioMediaUrl('/api/rounds/001\x00.png'), undefined)
    assert.equal(mdMod.safeStudioMediaUrl('javascript:alert(1)'), undefined)

    // UPDATE_PROPOSAL also attaches late proposals matched via proposal_ids[]
    let stPid = {
      ...reducerMod.INITIAL_AGENT_STATE,
      exchanges: [{
        id: 'turn-pid', user: 'rewrite', answer: 'camera tracks', tools: [], state: 'done',
        proposal_ids: ['pr_late'], proposals: [],
      }],
    }
    stPid = reducerMod.agentReducer(stPid, {
      type: 'UPDATE_PROPOSAL',
      proposal: {
        proposal_id: 'pr_late', scope_key: 'wr_1', kind: 'shots', run_id: 'wr_1', step_id: 'script',
        target: { shot_ids: ['sh_1'], field: 'keyframe_prompt', instruction: 'i', reference_round_ids: [], conflicts: [] },
        readset: [], writeset: [], before: [], after: [], references_used: [], model: 'm',
        status: 'pending', undo_id: null, created_at: 1, expires_at: 9999999999,
      },
    })
    assert.equal(stPid.exchanges[0].proposals?.some(p => p.proposal_id === 'pr_late'), true, 'UPDATE_PROPOSAL must attach proposals referenced by proposal_ids[]')

    // isStaleWorkflowRun / pickFresherWorkflowRun never regress strictly monotonic log_count across start/pause handoffs
    queueMod.forgetSseWorkflowRun()
    const startedRun = makeRun({ id: 'wr_race', status: 'running', log_count: 1, updated_at: 100, editor_revision: 'rev_a' })
    const pausedRun = makeRun({ id: 'wr_race', status: 'paused', log_count: 4, updated_at: 100, editor_revision: 'rev_b' })
    assert.equal(queueMod.isStaleWorkflowRun(startedRun, pausedRun), true)
    assert.equal(queueMod.isStaleWorkflowRun(pausedRun, startedRun), false)
    queueMod.rememberSseWorkflowRun(pausedRun)
    assert.equal(queueMod.pickFresherWorkflowRun(startedRun).status, 'paused')
    queueMod.forgetSseWorkflowRun('wr_race')

    // preprocessMarkdownTables normalizes spaced separators, escapes pipes in code spans, and leaves fences intact
    const preprocessed = mdMod.preprocessMarkdownTables([
      '使用 ```inline``` 不影响：',
      '| 段 | `mode | opt` |',
      '| : --- : | ---: |',
      '| seg1 | `fast | quality` |',
      '',
      '```md',
      '| raw | `a | b` |',
      '| : --- : | --- |',
      '```',
    ].join('\n'))
    assert.match(preprocessed, /\| :---: \| ---: \|/)
    assert.match(preprocessed, /`mode \\\| opt`/)
    assert.match(preprocessed, /`fast \\\| quality`/)
    assert.match(preprocessed, /\| raw \| `a \| b` \|/)

    // mergeHistory preserves fresher SSE deltas when an older in-flight GET /timeline snapshot resolves after stream drop
    const histMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentHistory.ts')
    const mergedWorking = histMod.mergeHistory(
      [{ id: 't_drop', user: '先做 seg6', answer: '', tools: [], blocks: [], state: 'working' }],
      [{ id: 't_drop', user: '先做 seg6', answer: '正在提交 seg6', tools: [], blocks: [{ type: 'text', text: '正在提交 seg6' }], state: 'working', fresh: false }],
      true,
    )
    assert.equal(mergedWorking[0].answer, '正在提交 seg6')
    assert.equal(mergedWorking[0].blocks?.[0]?.text, '正在提交 seg6')

    // Structured commandBubbleParts never misclassifies leading-slash file paths like /workspace/a.png
    assert.equal(histMod.commandBubbleParts('/workspace/a.png', undefined), null)
    assert.equal(histMod.commandBubbleParts('/api/rounds/001', null), null)
    assert.deepEqual(
      histMod.commandBubbleParts('/model kimi-k3', { name: 'model', args: 'kimi-k3', source: 'app' }),
      { cmd: '/model', rest: ' kimi-k3' },
    )
  })
})

describe('#118 / #119 / #125 / #156 workflow UI pure helpers & copy hygiene', () => {
  test('#118 resolveNodeGpuLabel ignores legacy step.config.gpu and tracks runtime GPU', () => {
    const gpus = [{ id: 'A100' }, { id: 'L4' }, { id: 'G4' }]
    const imgStep = { id: 'kf', name: '关键帧', type: 'image_gen', enabled: true, pause_after: false, config: { gpu: 'A100', runtime_endpoint: '' } }
    const l4Status = { colab: { authed: true, ok: true, refreshing: false, checked_at: 100, sessions: [{ endpoint: 'ep-l4', gpu: 'L4', name: 'L4' }] } }

    assert.equal(resolveNodeGpuLabel(imgStep, { gpu: 'L4' }, l4Status, gpus), 'L4')
    assert.equal(resolveNodeGpuLabel(imgStep, null, l4Status, gpus), 'L4')
    assert.equal(resolveNodeGpuLabel(imgStep, null, { colab: { authed: true, ok: true, refreshing: false, checked_at: 100, sessions: [] } }, gpus), '')

    const boundStep = { ...imgStep, config: { gpu: 'A100', runtime_endpoint: 'ep-l4' } }
    assert.equal(resolveNodeGpuLabel(boundStep, null, l4Status, gpus), 'L4')
    const staleBound = { ...imgStep, config: { gpu: 'A100', runtime_endpoint: 'ep-gone' } }
    assert.equal(resolveNodeGpuLabel(staleBound, null, l4Status, gpus), AGENT_COPY.board.gpuUnavailable)

    const multiStatus = { colab: { authed: true, ok: true, refreshing: false, checked_at: 100, sessions: [{ endpoint: 'e1', gpu: 'L4' }, { endpoint: 'e2', gpu: 'G4' }] } }
    assert.equal(resolveNodeGpuLabel(imgStep, null, multiStatus, gpus), '')
    assert.equal(resolveNodeGpuLabel(makeStep('s1'), null, l4Status, gpus), '')
  })

  test('#119 setWfRun and mergeRunSummary keep wfData.runs synced without regressing', () => {
    const run = makeRun({
      id: 'wr_sync', status: 'running', topic: '雨夜猫', updated_at: 200,
      workflow: makeWf({ name: '拉面馆', steps: [makeStep('s1'), makeStep('s2'), makeStep('s3')] }),
      step_states: { s1: { status: 'done', output: {} }, s2: { status: 'running', output: {} } },
    })
    useStore.setState({
      wfData: {
        builtin: [], custom: [], step_catalog: [], ffmpeg_available: true,
        runs: [{ ...toRunSummary(run), done_steps: 0, updated_at: 100 }],
      },
      wfRun: null,
    })
    useStore.getState().setWfRun(run)
    assert.equal(useStore.getState().wfData.runs[0].done_steps, 1)
    assert.equal(useStore.getState().wfData.runs[0].total_steps, 3)

    // Stale workflow_active must not roll back fresher progress or overwrite terminal status on timestamp tie
    const stale = { ...toRunSummary(run), done_steps: 0, updated_at: 200 }
    assert.equal(mergeRunSummary(useStore.getState().wfData, stale, { requireNewer: true }), useStore.getState().wfData)
    const terminalRun = { ...run, status: 'done', updated_at: 200, step_states: { s1: { status: 'done', output: {} }, s2: { status: 'done', output: {} }, s3: { status: 'done', output: {} } } }
    useStore.getState().setWfRun(terminalRun)
    assert.equal(useStore.getState().wfData.runs[0].status, 'done')
    const staleRunningTie = { ...toRunSummary(run), status: 'running', updated_at: 200 }
    assert.equal(mergeRunSummary(useStore.getState().wfData, staleRunningTie, { requireNewer: true }), useStore.getState().wfData)
    // Newer workflow_active updates background progress
    const newer = { ...toRunSummary(run), done_steps: 2, updated_at: 205 }
    const merged = mergeRunSummary(useStore.getState().wfData, newer, { requireNewer: true })
    assert.equal(merged.runs[0].done_steps, 2)
    assert.equal(merged.runs[0].updated_at, 205)
  })

  test('#125 dedupeImageModelOptions removes builtin duplicates while preserving labels and custom repos', () => {
    const builtins = [
      { id: 'qwen-2.1-bf16', label: 'Qwen-Image-2.1 · BF16' },
      { id: 'qwen-2.1-q5', label: 'Qwen-Image-2.1 · Q5 GGUF' },
    ]
    const recent = ['qwen-2.1-q5', 'org/custom-model', 'qwen-2.1-bf16', 'org/custom-model', '  ']
    assert.deepEqual(dedupeImageModelOptions(builtins, recent), [
      { id: 'qwen-2.1-bf16', label: 'Qwen-Image-2.1 · BF16' },
      { id: 'qwen-2.1-q5', label: 'Qwen-Image-2.1 · Q5 GGUF' },
      { id: 'org/custom-model' },
    ])
  })

  test('#156 sourceAssetCount and new board/output copy stay accurate with zero banned terms', () => {
    const assetStep = { id: 'a1', name: '角色图', type: 'asset_input', enabled: true, pause_after: false, config: { asset_files: [], round_ids: [] } }
    const webStep = { id: 'w1', name: '找图', type: 'web_asset_fetch', enabled: true, pause_after: false, config: {} }
    const vidStep = { id: 'v1', name: '视频', type: 'video_gen', enabled: true, pause_after: false, config: {} }
    const run = makeRun({
      step_states: {
        a1: { status: 'done', output: { asset_files: [], round_ids: [], count: 0 } },
        w1: { status: 'done', output: { images: [{ filename: '1.png' }, { filename: '2.png' }, { filename: '3.png' }], count: 3 } },
        v1: { status: 'done', output: { round_ids: ['001', '002'] } },
      },
    })
    assert.equal(sourceAssetCount(assetStep, undefined), null)
    assert.equal(sourceAssetCount(assetStep, run), 0)
    assert.equal(sourceAssetCount(webStep, run), 3)
    assert.equal(sourceAssetCount(vidStep, run), 2)

    const samples = [
      AGENT_COPY.board.gpuUnavailable,
      AGENT_COPY.board.sourceOrderHint.refs,
      AGENT_COPY.board.sourceOrderHint.clips,
      AGENT_COPY.board.sourceOrder(1),
      AGENT_COPY.board.sourceCount(3, 'image'),
      AGENT_COPY.board.sourceCount(2, 'video'),
      AGENT_COPY.board.sourceSelectedAria('角色图', 1, '3 张'),
      AGENT_COPY.board.sourceUnselectedAria('角色图', 2, '0 张'),
      AGENT_COPY.agent.origin.goal,
      AGENT_COPY.agent.origin.host,
      STEP_OUTPUT_COPY.previewRound('image', '#127'),
      STEP_OUTPUT_COPY.previewRound('video', '#128'),
      STEP_OUTPUT_COPY.previewAsset(1),
    ]
    for (const s of samples) assert.deepEqual(findBannedTerms(s, 'chrome'), [])
  })

  test('single-stream CQRS: fast-turn microtask guard, selectBusy on goal/host rounds, reset reconciliation, and reconcileLiveSseTerminal', async () => {
    const reducerMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentReducer.ts')
    const selectorsMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentSelectors.ts')
    const reconcileMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentReconcile.ts')

    // 1. Fast-turn microtask race: SSE done arrives BEFORE 202 response dispatches TURN_STREAMING
    let st = reducerMod.INITIAL_AGENT_STATE
    st = reducerMod.agentReducer(st, { type: 'TURN_START_PREPARING', scopeKey: 'wr_1', conversationKey: 'wr_1', turnId: 'fast_1' })
    st = reducerMod.agentReducer(st, {
      type: 'APPEND_EXCHANGE',
      exchange: {
        id: 'fast_1', user: '/goal build workflow', answer: '', state: 'working',
        origin: 'studio', tools: [], blocks: [], fresh: true,
        attachments: [{ name: 'local.png', data_url: 'data:image/png;base64,AA', size: 12 }],
      },
    })
    assert.equal(selectorsMod.selectBusy(st), true)
    // SSE terminal frame arrives before 202 HTTP promise resolves
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_SSE_EXCHANGE',
      key: 'wr_1',
      terminal: true,
      exchange: { id: 'fast_1', user: '/goal build workflow', answer: 'Goal created.', state: 'done', origin: 'studio', tools: [] },
    })
    assert.equal(st.turn.phase, 'idle')
    assert.equal(st.exchanges[0].state, 'done')
    assert.equal(st.exchanges[0].attachments?.length, 1, 'optimistic attachment preserved when incoming omits attachments')
    // Late TURN_STREAMING from 202 microtask must be a strict no-op (never reopen turn.phase)
    st = reducerMod.agentReducer(st, { type: 'TURN_STREAMING', turnId: 'fast_1' })
    assert.equal(st.turn.phase, 'idle')
    assert.equal(selectorsMod.selectBusy(st), false)

    // 2. Goal Round 1 & Desktop host turn set selectBusy(st) === true so Stop button is active
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_SSE_EXCHANGE',
      key: 'wr_1',
      exchange: { id: 'goal_r1', user: '继续执行目标（第 1 轮）', answer: '', state: 'working', origin: 'goal', tools: [] },
    })
    assert.equal(st.exchanges[1].origin, 'goal')
    assert.equal(selectorsMod.selectBusy(st), true)
    st = reducerMod.agentReducer(st, {
      type: 'UPSERT_SSE_EXCHANGE',
      key: 'wr_1',
      terminal: true,
      exchange: { id: 'goal_r1', user: '继续执行目标（第 1 轮）', answer: 'Round 1 complete', state: 'done', origin: 'goal', tools: [] },
    })
    assert.equal(selectorsMod.selectBusy(st), false)

    // 3. MERGE_TIMELINE settles streaming turn when completed on server, and cleans orphaned streaming turn on SSE reset
    let streamSt = reducerMod.agentReducer(reducerMod.INITIAL_AGENT_STATE, {
      type: 'TURN_START_PREPARING', scopeKey: 'wr_1', conversationKey: 'wr_1', turnId: 't_sse',
    })
    streamSt = reducerMod.agentReducer(streamSt, {
      type: 'APPEND_EXCHANGE',
      exchange: { id: 't_sse', user: 'hello', answer: '', state: 'working', origin: 'studio', tools: [], fresh: true },
    })
    streamSt = reducerMod.agentReducer(streamSt, { type: 'TURN_STREAMING', turnId: 't_sse' })
    // Stale pre-send /timeline response (writing=false, saved=[]) must NOT kill an active streaming turn
    const afterStaleTl = reducerMod.agentReducer(streamSt, {
      type: 'MERGE_TIMELINE', key: 'wr_1', saved: [], writing: false,
    })
    assert.equal(afterStaleTl.exchanges[0].state, 'working')
    assert.equal(afterStaleTl.turn.phase, 'streaming')
    // Post-reset /timeline response (fromReset=true, writing=false, saved=[]) marks orphaned lost turn as error & settles turn
    const afterResetTl = reducerMod.agentReducer(streamSt, {
      type: 'MERGE_TIMELINE', key: 'wr_1', saved: [], writing: false, fromReset: true,
    })
    assert.equal(afterResetTl.exchanges[0].state, 'error')
    assert.equal(afterResetTl.turn.phase, 'idle')

    // 4. reconcileLiveSseTerminal applies unsaved draft edits on host/goal rounds and updates applied badge
    const baseWf = makeWf()
    const nextWf = makeWf({ steps: [{ ...makeStep('s1'), config: { scene_count: 5, style_prompt: '' } }] })
    const baseEditor = { topic: '深海列车', workflow: baseWf }
    const nextEditor = { topic: '深海列车', workflow: nextWf }
    const baseToken = { localEditSequence: 0, fingerprint: snapshotFingerprint(baseEditor) }
    const dispatched = []
    let appliedDraft = null
    await reconcileMod.reconcileLiveSseTerminal({
      key: 'wr_draft',
      turnId: 'goal_r1',
      row: { id: 'goal_r1', user: '继续', answer: '已改成 5 镜', state: 'done', origin: 'goal', tools: [] },
      result: { type: 'done', message: '已改成 5 镜', editor: nextEditor, base_revision: null, run_request: { step_id: 's1', single_step: true } },
      proposals: [],
      touchedOpIds: [],
      handoff: { id: 'goal_r1', key: 'wr_draft', baseToken, baseEditor },
      activeKeyRef: { current: 'wr_draft' },
      latestBinding: {
        current: {
          editor: baseEditor,
          localEditSequence: 0,
          getEditorToken: () => baseToken,
          apply: async ed => {
            appliedDraft = ed
            return { editor: ed, token: { localEditSequence: 1, fingerprint: snapshotFingerprint(ed) } }
          },
          openRun: () => {},
          run: () => {},
        },
      },
      stateRef: { current: st },
      dispatch: action => dispatched.push(action),
      handledRemoteEditors: { current: new Set() },
      toast: () => {},
    })
    assert.equal(appliedDraft?.workflow.steps[0].config.scene_count, 5)
    const donePatch = dispatched.find(a => a.type === 'AMEND_EXCHANGE')?.patch
    assert.equal(donePatch?.state, 'done')
    assert.equal(donePatch?.applied, AGENT_COPY.agent.applied.sceneCount(3, 5))
    assert.deepEqual(donePatch?.action, { step_id: 's1', single_step: true })

    // 5. Monotonic terminal guard: SSE done/stopped/error followed by late stale in-flight /timeline working snapshot
    // (reproduces & prevents the 202 drop-hook -> GET /timeline working vs EventSource done interleaving)
    let dropSt = reducerMod.agentReducer(reducerMod.INITIAL_AGENT_STATE, {
      type: 'TURN_START_PREPARING', scopeKey: 'wr_draft', conversationKey: 'wr_draft', turnId: 'drop_1',
    })
    dropSt = reducerMod.agentReducer(dropSt, {
      type: 'APPEND_EXCHANGE',
      exchange: { id: 'drop_1', user: '先改草稿', answer: '', state: 'working', origin: 'studio', tools: [], blocks: [], fresh: true },
    })
    // EventSource delivers delta ("正在编辑未保存草稿") then terminal done ("草稿修改完成。") + applied badge
    dropSt = reducerMod.agentReducer(dropSt, {
      type: 'UPSERT_SSE_EXCHANGE',
      key: 'wr_draft',
      exchange: {
        id: 'drop_1', user: '先改草稿', answer: '正在编辑未保存草稿', state: 'working', origin: 'studio',
        tools: [{ name: 'studio_edit_workflow', ok: true, call_id: 'c1' }],
        blocks: [
          { type: 'tool', name: 'studio_edit_workflow', ok: true, call_id: 'c1' },
          { type: 'text', text: '正在编辑未保存草稿' },
        ],
      },
    })
    dropSt = reducerMod.agentReducer(dropSt, {
      type: 'UPSERT_SSE_EXCHANGE',
      key: 'wr_draft',
      terminal: true,
      exchange: {
        id: 'drop_1', user: '先改草稿', answer: '草稿修改完成。', state: 'done', origin: 'studio',
        tools: [{ name: 'studio_edit_workflow', ok: true, call_id: 'c1' }],
        blocks: [
          { type: 'tool', name: 'studio_edit_workflow', ok: true, call_id: 'c1' },
          { type: 'text', text: '草稿修改完成。' },
        ],
      },
    })
    dropSt = reducerMod.agentReducer(dropSt, {
      type: 'AMEND_EXCHANGE',
      id: 'drop_1',
      patch: { state: 'done', applied: AGENT_COPY.agent.applied.workflow, editor_saved: true, editor: null },
    })
    const settledRef = dropSt.exchanges[0]
    assert.equal(settledRef.state, 'done')
    assert.equal(settledRef.blocks?.[1]?.text, '草稿修改完成。')

    // Late in-flight GET /timeline response arrives AFTER SSE done, carrying the mid-turn working snapshot & stale pendingQuestion
    const staleWorkingSnapshot = {
      id: 'drop_1',
      user: '先改草稿',
      answer: '正在编辑未保存草稿',
      state: 'working',
      origin: 'studio',
      tools: [{ name: 'studio_edit_workflow', ok: true, call_id: 'c1' }],
      blocks: [
        { type: 'tool', name: 'studio_edit_workflow', ok: true, call_id: 'c1' },
        { type: 'text', text: '正在编辑未保存草稿' },
      ],
    }
    const staleQuestion = {
      request_id: 'q_stale',
      turn_id: 'drop_1',
      questions: [{ id: 'q1', question: 'Stale?', options: [] }],
      outcome: null,
      answers: null,
    }
    const afterLateMerge = reducerMod.agentReducer(dropSt, {
      type: 'MERGE_TIMELINE',
      key: 'wr_draft',
      saved: [staleWorkingSnapshot],
      writing: true,
      pendingQuestion: staleQuestion,
    })
    assert.equal(afterLateMerge.exchanges[0], settledRef, 'late working /timeline must preserve settled done exchange & blocks identically')
    assert.equal(afterLateMerge.exchanges[0].state, 'done')
    assert.equal(afterLateMerge.exchanges[0].answer, '草稿修改完成。')
    assert.equal(afterLateMerge.exchanges[0].blocks?.[1]?.text, '草稿修改完成。')
    assert.equal(afterLateMerge.exchanges[0].applied, AGENT_COPY.agent.applied.workflow)
    assert.equal(afterLateMerge.exchanges[0].questions, undefined, 'stale pendingQuestion must not attach onto settled exchange')

    // Same non-regression holds for RECONCILE_TURN_TERMINAL and stopped/error terminal states
    for (const termState of ['stopped', 'error']) {
      const termRow = { ...settledRef, state: termState }
      const mergedTerm = mergeHistory([staleWorkingSnapshot], [termRow], true, {
        reconcileTurnIds: new Set(['drop_1']),
        pendingQuestion: staleQuestion,
      })
      assert.equal(mergedTerm[0], termRow, `late working /timeline must never regress settled ${termState} exchange`)
    }
  })
})

describe('v0.14 PR 1: phase:synced, Case-2 lossless recovery, 60-row cap, StageBridge, and wfDraft', () => {
  test('planSyncedExchangeReaction handles open/chat, closed, settings, and drawer states without re-trigger loop', async () => {
    const timelineMod = await vite.ssrLoadModule('/src/features/workflow/agent/useAgentTimeline.ts')
    const { planSyncedExchangeReaction } = timelineMod

    // Open on live chat: reload via GET /timeline?sync=false (skipSyncKick=true)
    assert.deepEqual(
      planSyncedExchangeReaction(
        { session_key: 'as_1', phase: 'synced', added_count: 2, upgraded_ids: [], in_progress: false },
        { open: true, tab: 'chat', drawerOpen: false },
      ),
      {
        reloadTimeline: true,
        skipSyncKick: true,
        invalidateInitialized: false,
        markUnread: false,
        refreshWorkspace: false,
        reloadSessions: false,
      },
    )

    // Closed drawer with newly added turns: invalidate cursor, set unread, refresh workspace
    assert.deepEqual(
      planSyncedExchangeReaction(
        { session_key: 'as_1', phase: 'synced', added_count: 1, upgraded_ids: [], in_progress: false },
        { open: false, tab: 'chat', drawerOpen: false },
      ),
      {
        reloadTimeline: false,
        skipSyncKick: false,
        invalidateInitialized: true,
        markUnread: true,
        refreshWorkspace: true,
        reloadSessions: false,
      },
    )

    // Closed drawer with Case-2 upgraded row only (added_count: 0, upgraded_ids: ['t1']): still marks unread & refreshes
    assert.deepEqual(
      planSyncedExchangeReaction(
        { session_key: 'as_1', phase: 'synced', added_count: 0, upgraded_ids: ['t1'], in_progress: false },
        { open: false, tab: 'chat', drawerOpen: false },
      ),
      {
        reloadTimeline: false,
        skipSyncKick: false,
        invalidateInitialized: true,
        markUnread: true,
        refreshWorkspace: true,
        reloadSessions: false,
      },
    )

    // Closed drawer with zero changes: invalidate cursor without false unread or workspace refresh
    assert.deepEqual(
      planSyncedExchangeReaction(
        { session_key: 'as_1', phase: 'synced', added_count: 0, upgraded_ids: [], in_progress: false },
        { open: false, tab: 'chat', drawerOpen: false },
      ),
      {
        reloadTimeline: false,
        skipSyncKick: false,
        invalidateInitialized: true,
        markUnread: false,
        refreshWorkspace: false,
        reloadSessions: false,
      },
    )

    // Open on settings tab with history drawer open: mark unread, refresh, reload sessions
    assert.deepEqual(
      planSyncedExchangeReaction(
        { session_key: 'as_1', phase: 'synced', added_count: 1, upgraded_ids: [], in_progress: false },
        { open: true, tab: 'settings', drawerOpen: true },
      ),
      {
        reloadTimeline: false,
        skipSyncKick: false,
        invalidateInitialized: true,
        markUnread: true,
        refreshWorkspace: true,
        reloadSessions: true,
      },
    )
  })

  test('MERGE_TIMELINE with preserveActiveTurn keeps active streaming turn intact when synced reload arrives', async () => {
    const reducerMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentReducer.ts')
    let st = reducerMod.agentReducer(reducerMod.INITIAL_AGENT_STATE, {
      type: 'TURN_START_PREPARING', conversationKey: 'as_1', turnId: 'live_t1',
    })
    st = reducerMod.agentReducer(st, {
      type: 'APPEND_EXCHANGE',
      exchange: { id: 'live_t1', user: 'live prompt', answer: 'partial...', state: 'working', origin: 'studio', tools: [], fresh: true },
    })
    st = reducerMod.agentReducer(st, { type: 'TURN_STREAMING', turnId: 'live_t1' })

    // Simulate phase:'synced' reload returning older offline turns with writing=false
    const syncedRows = [
      { id: 'sync_1', user: 'offline goal', answer: 'done offline', state: 'done', origin: 'goal', tools: [] },
    ]
    const merged = reducerMod.agentReducer(st, {
      type: 'MERGE_TIMELINE',
      key: 'as_1',
      saved: syncedRows,
      writing: false,
      preserveActiveTurn: true,
    })
    assert.equal(merged.turn.phase, 'streaming', 'synced reload must never reset active streaming turn to idle')
    assert.equal(merged.turn.turnId, 'live_t1')
    assert.equal(merged.exchanges.length, 2)
    assert.equal(merged.exchanges[0].id, 'sync_1')
    assert.equal(merged.exchanges[1].id, 'live_t1')
    assert.equal(merged.exchanges[1].state, 'working')
    assert.equal(merged.exchanges[1].answer, 'partial...')
  })

  test('Case-2 host_disconnected stub upgrades cleanly to done/real-error/partial while blocking stale working regression', async () => {
    const reducerMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentReducer.ts')
    const localAttachment = { id: 'a'.repeat(64), name: 'ref.png', size: 123 }
    const disconnectStub = {
      id: 't_drop',
      user: '帮我改分镜',
      answer: '',
      tools: [],
      state: 'error',
      origin: 'studio',
      error_code: 'host_disconnected',
      error_reason: 'mid_turn_disconnect',
      attachments: [localAttachment],
      error: { code: 'host_disconnected', reason: 'mid_turn_disconnect', disconnectedAtSeq: 7 },
    }

    // 1. Upgrade host_disconnected stub -> done (clears error, preserves attachments, adopts recovered answer/tools/blocks)
    const recoveredDone = {
      id: 't_drop',
      user: '帮我改分镜',
      answer: '已把分镜改成 5 镜。',
      tools: [{ name: 'studio_edit_workflow', ok: true, call_id: 'c1' }],
      blocks: [
        { type: 'tool', name: 'studio_edit_workflow', ok: true, call_id: 'c1' },
        { type: 'text', text: '已把分镜改成 5 镜。' },
      ],
      state: 'done',
      origin: 'studio',
      error_code: null,
      error_reason: null,
    }
    const mergedDone = mergeHistory([recoveredDone], [disconnectStub])
    assert.equal(mergedDone[0].state, 'done')
    assert.equal(mergedDone[0].answer, '已把分镜改成 5 镜。')
    assert.equal(mergedDone[0].error, undefined)
    assert.equal(mergedDone[0].error_code, null)
    assert.equal(mergedDone[0].tools.length, 1)
    assert.deepEqual(mergedDone[0].attachments, [localAttachment])

    // 2. Upgrade host_disconnected stub -> real model_error (replaces generic disconnect stub & clears disconnectedAtSeq)
    const realError = {
      id: 't_drop',
      user: '帮我改分镜',
      answer: '部分生成内容',
      tools: [],
      state: 'error',
      origin: 'studio',
      error_code: 'model_error',
      error_reason: 'context_overflow',
    }
    const mergedErr = mergeHistory([realError], [disconnectStub])
    assert.equal(mergedErr[0].state, 'error')
    assert.equal(mergedErr[0].error_code, 'model_error')
    assert.equal(mergedErr[0].error_reason, 'context_overflow')
    assert.equal(mergedErr[0].answer, '部分生成内容')
    assert.equal(mergedErr[0].error, undefined, 'stale host_disconnected error wrapper must be cleared on real model_error')

    // 3. Upgrade host_disconnected stub -> richer partial interrupted output still coded host_disconnected (keeps disconnectedAtSeq)
    const partialInterrupted = {
      id: 't_drop',
      user: '帮我改分镜',
      answer: '断线前已输出一半',
      tools: [{ name: 'studio_read_workflow', ok: true, call_id: 'c2' }],
      state: 'error',
      origin: 'studio',
      error_code: 'host_disconnected',
      error_reason: 'mid_turn_disconnect',
    }
    const mergedPartial = mergeHistory([partialInterrupted], [disconnectStub])
    assert.equal(mergedPartial[0].answer, '断线前已输出一半')
    assert.equal(mergedPartial[0].tools.length, 1)
    assert.equal(mergedPartial[0].error?.disconnectedAtSeq, 7)

    // 4. Upgrade host_disconnected stub -> done with editor_saved: false (must NOT freeze on host_disconnected stub!)
    const recoveredWithEditorFail = {
      id: 't_drop',
      user: '帮我改分镜',
      answer: '回复完成但保存失败',
      tools: [],
      state: 'done',
      editor_saved: false,
      editor_error_code: 'internal_error',
      editor: { topic: 't', workflow: makeWf() },
    }
    const mergedEditorFail = mergeHistory([recoveredWithEditorFail], [disconnectStub])
    assert.equal(mergedEditorFail[0].state, 'error')
    assert.equal(mergedEditorFail[0].answer, '回复完成但保存失败')
    assert.equal(mergedEditorFail[0].error_code, 'internal_error')
    assert.equal(mergedEditorFail[0].error?.code, 'internal_error')

    // 5. UPSERT_SSE_EXCHANGE also allows upgrading host_disconnected stub to done or real error
    const stubState = { ...reducerMod.INITIAL_AGENT_STATE, exchanges: [disconnectStub] }
    const upsertedDone = reducerMod.agentReducer(stubState, {
      type: 'UPSERT_SSE_EXCHANGE', key: 'as_1', exchange: recoveredDone, terminal: true,
    })
    assert.equal(upsertedDone.exchanges[0].state, 'done')
    assert.equal(upsertedDone.exchanges[0].error, undefined)

    const upsertedRealErr = reducerMod.agentReducer(stubState, {
      type: 'UPSERT_SSE_EXCHANGE', key: 'as_1', exchange: realError, terminal: true,
    })
    assert.equal(upsertedRealErr.exchanges[0].error_code, 'model_error')
    assert.equal(upsertedRealErr.exchanges[0].error, undefined)

    // 6. Monotonic guard: stale working snapshot NEVER regresses host_disconnected OR done rows
    const staleWorking = { id: 't_drop', user: '帮我改分镜', answer: 'working...', tools: [], state: 'working' }
    const guardedStub = mergeHistory([staleWorking], [disconnectStub], true)
    assert.equal(guardedStub[0], disconnectStub)
    const guardedDone = mergeHistory([staleWorking], [mergedDone[0]], true)
    assert.equal(guardedDone[0], mergedDone[0])
  })

  test('exchange retention cap raised to 60 in mergeHistory', async () => {
    const historyMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentHistory.ts')
    assert.equal(historyMod.RECENT_EXCHANGES_CAP, 60)

    const makeSaved = n => Array.from({ length: n }, (_, i) => ({
      id: `s_${i}`, user: `u${i}`, answer: `a${i}`, tools: [], state: 'done',
    }))
    const oldLocal = { id: 'local_old', user: 'old', answer: 'old_a', tools: [], state: 'done' }

    // 59 saved rows: oldLocal before firstSaved is still retained
    const saved59 = makeSaved(59)
    const merged59 = historyMod.mergeHistory(saved59, [oldLocal, saved59[0]])
    assert.equal(merged59.some(r => r.id === 'local_old'), true)
    assert.equal(merged59.length, 60)

    // 60 saved rows: oldLocal before firstSaved is evicted once cap 60 is reached
    const saved60 = makeSaved(60)
    const merged60 = historyMod.mergeHistory(saved60, [oldLocal, saved60[0]])
    assert.equal(merged60.some(r => r.id === 'local_old'), false)
    assert.equal(merged60.length, 60)
  })

  test('StageBridge tolerates ~120ms AnimatePresence unmount/remount gap, coalesces same-commit swaps, and isolates unregister tokens', async () => {
    const bridgeMod = await vite.ssrLoadModule('/src/features/workflow/stageBridge.ts')
    const { StageBridge, buildStageSnapshot } = bridgeMod

    const microtasks = []
    const timers = new Map()
    let tSeq = 1
    const bridge = new StageBridge({
      setTimeoutFn: (fn, ms) => { const id = tSeq++; timers.set(id, { fn, ms }); return id },
      clearTimeoutFn: id => { timers.delete(id) },
      scheduleMicrotask: fn => { microtasks.push(fn) },
    })

    const makeAdapter = (kind, stageKey, name = '工作流', selected = '') => {
      let currentName = name
      let currentSelected = selected
      const binding = () => ({
        editor: { topic: '', workflow: makeWf({ name: currentName }) },
        runId: kind === 'workflow_run' ? stageKey : undefined,
        draftId: kind !== 'workflow_run' ? stageKey : undefined,
        apply: async next => next,
        openRun: () => {},
        run: () => {},
      })
      return {
        setName: next => { currentName = next },
        setSelected: next => { currentSelected = next },
        adapter: {
          kind,
          stageKey,
          getBinding: binding,
          getSelection: () => ({ selected: currentSelected, clearSelection: () => {} }),
          getSnapshot: () => buildStageSnapshot({ kind, stageKey, binding: binding(), selected: currentSelected }),
        },
      }
    }

    let notifications = 0
    const unsub = bridge.subscribe(() => { notifications += 1 })

    // 1. Register + non-reactive read + snapshot dedup
    const a = makeAdapter('workflow_run', 'wr_a', '流程 A')
    const unregA = bridge.register(a.adapter)
    assert.equal(bridge.get(), a.adapter)
    assert.equal(bridge.get('wr_a'), a.adapter)
    assert.equal(bridge.get('wr_b'), null)
    assert.equal(notifications, 1)

    // Unchanged snapshot notification is a strict no-op
    bridge.notifySnapshotChange('workflow_run', 'wr_a')
    assert.equal(notifications, 1)
    // UI-visible change (selected step) notifies once
    a.setSelected('s1')
    bridge.notifySnapshotChange('workflow_run', 'wr_a')
    assert.equal(notifications, 2)

    // 2. Same-commit swap (unregister A then register B before microtask): zero transient null notification
    const b = makeAdapter('workflow_run', 'wr_b', '流程 B')
    unregA()
    assert.equal(bridge.get(), null, 'get() never returns unmounted stage')
    const unregB = bridge.register(b.adapter)
    assert.equal(notifications, 3)
    // Flush stale microtask queued by unregA: must be a no-op since B is active
    while (microtasks.length) microtasks.shift()()
    assert.equal(notifications, 3)
    assert.equal(bridge.get('wr_b'), b.adapter)

    // Re-invoking old unregA is isolated and cannot clear B
    unregA()
    assert.equal(bridge.get('wr_b'), b.adapter)

    // 3. 120ms AnimatePresence unmount/remount gap: waitFor resolves as soon as target registers
    unregB()
    while (microtasks.length) microtasks.shift()()
    assert.equal(bridge.get(), null)
    assert.equal(notifications, 4)

    const waitPromise = bridge.waitFor(item => item.kind === 'workflow_draft' && item.stageKey === 'draft_1', 350)
    assert.equal(timers.size, 1)
    const draft = makeAdapter('workflow_draft', 'draft_1', '草稿 1')
    const unregDraft = bridge.register(draft.adapter)
    const resolved = await waitPromise
    assert.equal(resolved, draft.adapter)
    assert.equal(timers.size, 0, 'waiter timer cleared immediately on match')

    // 4. Timeout resolves cleanly to null without throwing
    const missPromise = bridge.waitFor(item => item.stageKey === 'never_mounts', 200)
    assert.equal(timers.size, 1)
    for (const entry of [...timers.values()]) entry.fn()
    assert.equal(await missPromise, null)

    unregDraft()
    unsub()
    bridge.reset()
  })

  test('useStore.wfDraft persists serializable draft across workspace switches and clears on openWorkflowRun', () => {
    const wf = makeWf({ name: '草稿持久验证' })
    useStore.getState().setWorkspace('workflow')
    useStore.getState().setWfDraft({
      draftId: 'a'.repeat(32),
      workflow: wf,
      topic: '深海列车',
      pendingAction: null,
    })
    useStore.getState().setWorkspace('image')
    assert.equal(useStore.getState().wfDraft?.draftId, 'a'.repeat(32))
    assert.equal(useStore.getState().wfDraft?.topic, '深海列车')
    useStore.getState().setWorkspace('workflow')
    assert.equal(useStore.getState().wfDraft?.workflow.name, '草稿持久验证')

    useStore.getState().openWorkflowRun('wr_target_1')
    assert.equal(useStore.getState().wfDraft, null)
    assert.equal(useStore.getState().wfRun, null)
  })

  test('#63-1 TimelineLoadCoordinator avoids singleton deadlock and cross-key queued flag leak across scope switches', async () => {
    const { TimelineLoadCoordinator } = await vite.ssrLoadModule('/src/features/workflow/agent/useAgentTimeline.ts')
    const coord = new TimelineLoadCoordinator()

    // keyA starts a fromReset load
    const reqA = coord.begin('keyA', { fromReset: true })
    assert.ok(reqA)
    assert.equal(coord.isCurrent(reqA.seq, 'keyA'), true)

    // Switch to keyB while keyA is still in flight: keyB MUST start immediately (no deadlock!)
    const reqB = coord.begin('keyB', {})
    assert.ok(reqB && reqB.seq > reqA.seq)
    assert.equal(coord.isCurrent(reqA.seq, 'keyA'), false)
    assert.equal(coord.isCurrent(reqB.seq, 'keyB'), true)

    // While keyB is in flight, phase:'synced' queues on keyB
    assert.equal(coord.begin('keyB', { skipSyncKick: true, fromSynced: true }), null)

    // Late keyA settlement MUST NOT release keyB or drain/corrupt keyB's queued synced reload
    assert.equal(coord.finish(reqA.seq, 'keyA', 'keyB'), null)
    assert.equal(coord.isCurrent(reqB.seq, 'keyB'), true)

    // keyB finishes and drains ONLY keyB's clean synced options (zero fromReset leak from keyA!)
    const drained = coord.finish(reqB.seq, 'keyB', 'keyB')
    assert.deepEqual(drained, { fromReset: false, skipSyncKick: true, fromSynced: true })

    // Coalescing same-key: synced + full sync => skipSyncKick becomes false
    const reqB2 = coord.begin('keyB', { skipSyncKick: true, fromSynced: true })
    assert.equal(coord.begin('keyB', { skipSyncKick: true, fromSynced: true }), null)
    assert.equal(coord.begin('keyB', { fromReset: true }), null)
    assert.deepEqual(coord.finish(reqB2.seq, 'keyB', 'keyB'), {
      fromReset: true, skipSyncKick: false, fromSynced: true,
    })

    // reset() invalidates in-flight request & clears queued flags
    const reqC = coord.begin('keyC', {})
    assert.equal(coord.begin('keyC', { fromReset: true }), null)
    coord.reset()
    assert.equal(coord.isCurrent(reqC.seq, 'keyC'), false)
    assert.equal(coord.finish(reqC.seq, 'keyC', 'keyC'), null)
  })

  test('#63-2 resolveHostReconnectAction tracks disconnect during sseEnabled=false and syncs live chat', async () => {
    const { resolveHostReconnectAction } = await vite.ssrLoadModule('/src/features/workflow/agent/useAgentTimeline.ts')

    // Host reconnect while open on live chat triggers sync
    assert.equal(resolveHostReconnectAction({
      wasConnected: false, nowConnected: true, sseEnabled: true,
      shown: { open: true, tab: 'chat' },
    }), 'sync')

    // Host reconnect while closed or on settings invalidates
    assert.equal(resolveHostReconnectAction({
      wasConnected: false, nowConnected: true, sseEnabled: true,
      shown: { open: false, tab: 'chat' },
    }), 'invalidate')
    assert.equal(resolveHostReconnectAction({
      wasConnected: false, nowConnected: true, sseEnabled: true,
      shown: { open: true, tab: 'settings' },
    }), 'invalidate')

    // No-op when sseEnabled is false or already connected or disconnecting
    assert.equal(resolveHostReconnectAction({
      wasConnected: false, nowConnected: true, sseEnabled: false,
      shown: { open: true, tab: 'chat' },
    }), 'none')
    assert.equal(resolveHostReconnectAction({
      wasConnected: true, nowConnected: true, sseEnabled: true,
      shown: { open: true, tab: 'chat' },
    }), 'none')
    assert.equal(resolveHostReconnectAction({
      wasConnected: true, nowConnected: false, sseEnabled: true,
      shown: { open: true, tab: 'chat' },
    }), 'none')
  })

  test('#63-3 StageBridge snapshot tracks pendingAction consumption on DraftCanvas', async () => {
    const { StageBridge, buildStageSnapshot } = await vite.ssrLoadModule('/src/features/workflow/stageBridge.ts')
    const bridge = new StageBridge()
    let pendingAction = { exchangeId: 'ex_42', action: { step_id: 's1', single_step: true }, fingerprint: 'fp' }
    const binding = () => ({
      editor: { topic: 't', workflow: makeWf() },
      draftId: 'd'.repeat(32),
      pendingAction,
      apply: async next => next,
      openRun: () => {},
      run: () => {},
    })
    const adapter = {
      kind: 'workflow_draft',
      stageKey: 'd'.repeat(32),
      getBinding: binding,
      getSelection: () => ({ selected: '', clearSelection: () => {} }),
      getSnapshot: () => buildStageSnapshot({ kind: 'workflow_draft', stageKey: 'd'.repeat(32), binding: binding(), selected: '' }),
    }
    let notifies = 0
    const unsub = bridge.subscribe(() => { notifies += 1 })
    const unreg = bridge.register(adapter)
    assert.equal(adapter.getSnapshot().pendingActionId, 'ex_42')
    assert.equal(notifies, 1)

    // Consuming pendingAction MUST change pendingActionId and trigger a subscriber notification
    pendingAction = null
    bridge.notifySnapshotChange('workflow_draft', 'd'.repeat(32))
    assert.equal(adapter.getSnapshot().pendingActionId, '')
    assert.equal(notifies, 2)

    unreg()
    unsub()
    bridge.reset()
  })

  test('#63-4 provisional apply() fails closed with ApiError(409, busy) and openRunFromRoot awaits StageBridge + honors guard', async () => {
    const { StageBridge, buildStageSnapshot } = await vite.ssrLoadModule('/src/features/workflow/stageBridge.ts')
    const { ApiError, api } = await vite.ssrLoadModule('/src/api/client.ts')
    const rootMod = await vite.ssrLoadModule('/src/features/workflow/RootWorkflowAgent.tsx')

    const timers = new Map()
    let tSeq = 1
    const bridge = new StageBridge({
      setTimeoutFn: (fn, ms) => { const id = tSeq++; timers.set(id, { fn, ms }); return id },
      clearTimeoutFn: id => { timers.delete(id) },
    })

    // 1. provisionalRunBinding.apply rejects with ApiError(409, 'busy') on waitFor timeout (never fakes save success)
    const run = makeRun({ id: 'wr_timeout' })
    const provRun = rootMod.createProvisionalRunBinding(run, () => {}, bridge, 100)
    const runApplyPromise = provRun.apply({ topic: 'updated', workflow: makeWf() }, 'rev1')
    for (const t of [...timers.values()]) t.fn()
    timers.clear()
    await assert.rejects(runApplyPromise, err => err instanceof ApiError && err.status === 409 && err.code === 'busy')

    // 2. provisionalDraftBinding.apply rejects with ApiError(409, 'busy') when wfDraft was cleared or switched
    const draft = { draftId: 'd'.repeat(32), workflow: makeWf(), topic: 'orig', pendingAction: null }
    useStore.getState().setWfDraft(null)
    const provDraft = rootMod.createProvisionalDraftBinding(draft, () => {}, bridge, 100)
    const draftApplyMiss = provDraft.apply({ topic: 'new', workflow: makeWf() }, null)
    for (const t of [...timers.values()]) t.fn()
    timers.clear()
    await assert.rejects(draftApplyMiss, err => err instanceof ApiError && err.status === 409 && err.code === 'busy')

    // When wfDraft matches draftId, provisionalDraftBinding.apply updates useStore.wfDraft cleanly
    useStore.getState().setWfDraft(draft)
    const draftApplyHit = provDraft.apply({ topic: 'updated-draft', workflow: makeWf({ name: '新草稿' }) }, null)
    for (const t of [...timers.values()]) t.fn()
    timers.clear()
    const applied = await draftApplyHit
    assert.equal(applied.editor.topic, 'updated-draft')
    assert.equal(useStore.getState().wfDraft?.topic, 'updated-draft')
    useStore.getState().setWfDraft(null)

    // 3. openRunFromRoot awaits StageBridge in workflow workspace during 120ms gap, preserving opts
    useStore.getState().setWorkspace('workflow')
    let forwarded = null
    const openRunFromRoot = rootMod.createOpenRunFromRoot(bridge, 350)
    const openPromise = openRunFromRoot('wr_new', { auto: true, guard: () => true })
    const stageBinding = {
      editor: { topic: '', workflow: makeWf() },
      runId: 'wr_cur',
      apply: async next => next,
      openRun: (id, opts) => { forwarded = { id, opts } },
      run: () => {},
    }
    const unreg = bridge.register({
      kind: 'workflow_run',
      stageKey: 'wr_cur',
      getBinding: () => stageBinding,
      getSelection: () => ({ selected: '', clearSelection: () => {} }),
      getSnapshot: () => buildStageSnapshot({ kind: 'workflow_run', stageKey: 'wr_cur', binding: stageBinding, selected: '' }),
    })
    await openPromise
    assert.equal(forwarded?.id, 'wr_new')
    assert.equal(forwarded?.opts?.auto, true)
    unreg()

    // 4. openRunFromRoot fallback honors opts.guard() so stale auto-open never fetches or commits
    const origGetRun = api.wf.run
    let fetchedRunCalls = 0
    api.wf.run = async () => { fetchedRunCalls += 1; return { run: makeRun({ id: 'wr_guarded' }) } }
    try {
      useStore.getState().setWorkspace('image')
      await openRunFromRoot('wr_guarded', { auto: true, guard: () => false })
      assert.equal(fetchedRunCalls, 0)
    } finally {
      api.wf.run = origGetRun
    }
    bridge.reset()
  })

  test('#63-5 Case-2 host_disconnected upgrade drops stale pre-disconnect blocks and preserves images symmetrically', async () => {
    const reducerMod = await vite.ssrLoadModule('/src/features/workflow/agent/agentReducer.ts')
    const stubWithStaleBlocks = {
      id: 't_blocks',
      user: '看图改词',
      answer: '正在分析...',
      tools: [],
      blocks: [
        { type: 'text', text: '正在分析...' },
        { type: 'host_approval', state: 'waiting', summary: 'pending' },
      ],
      images: ['round_001.png'],
      attachments: [{ id: 'b'.repeat(64), name: 'pic.png', size: 42 }],
      state: 'error',
      origin: 'studio',
      error_code: 'host_disconnected',
      error_reason: 'mid_turn_disconnect',
      error: { code: 'host_disconnected', reason: 'mid_turn_disconnect', disconnectedAtSeq: 5 },
    }
    const upgradedEmptyBlocks = {
      id: 't_blocks',
      user: '看图改词',
      answer: '已完成 2 项工具调用。',
      tools: [{ name: 'studio_edit_workflow', ok: true, call_id: 'c1' }],
      blocks: [],
      state: 'done',
      origin: 'studio',
      error_code: null,
      error_reason: null,
    }

    // mergeHistory drops stale pre-disconnect blocks when upgrading stub -> done (so answer renders) and keeps images + attachments
    const merged = mergeHistory([upgradedEmptyBlocks], [stubWithStaleBlocks])
    assert.equal(merged[0].state, 'done')
    assert.equal(merged[0].answer, '已完成 2 项工具调用。')
    assert.equal(merged[0].blocks, undefined, 'stale pre-disconnect text block must not mask upgraded answer')
    assert.deepEqual(merged[0].images, ['round_001.png'])
    assert.deepEqual(merged[0].attachments, [{ id: 'b'.repeat(64), name: 'pic.png', size: 42 }])

    // UPSERT_SSE_EXCHANGE behaves identically
    const st = { ...reducerMod.INITIAL_AGENT_STATE, exchanges: [stubWithStaleBlocks] }
    const upserted = reducerMod.agentReducer(st, {
      type: 'UPSERT_SSE_EXCHANGE', key: 'as_1', exchange: upgradedEmptyBlocks, terminal: true,
    })
    assert.equal(upserted.exchanges[0].state, 'done')
    assert.equal(upserted.exchanges[0].blocks, undefined)
    assert.deepEqual(upserted.exchanges[0].images, ['round_001.png'])
    assert.deepEqual(upserted.exchanges[0].attachments, [{ id: 'b'.repeat(64), name: 'pic.png', size: 42 }])

    // If incoming is STILL host_disconnected with empty blocks, existing streamed blocks are still preserved
    const stillDisconnected = {
      id: 't_blocks',
      user: '看图改词',
      answer: '正在分析...',
      tools: [],
      blocks: [],
      state: 'error',
      origin: 'studio',
      error_code: 'host_disconnected',
      error_reason: 'mid_turn_disconnect',
    }
    const kept = mergeHistory([stillDisconnected], [stubWithStaleBlocks])
    assert.equal(kept[0].blocks?.length, 2)
    assert.deepEqual(kept[0].images, ['round_001.png'])
  })

  test('#67 createTimelineLoadGuards: post-finish reconcile microtask runs for active key and aborts if activeKey changed', async () => {
    const { TimelineLoadCoordinator, createTimelineLoadGuards } = await vite.ssrLoadModule('/src/features/workflow/agent/useAgentTimeline.ts')
    const coord = new TimelineLoadCoordinator()

    // 1. Active key stays mounted across coord.finish(): microtask runs!
    let mountedKey = 'keyA'
    const reqA = coord.begin('keyA', { skipSyncKick: true, fromSynced: true })
    const guardsA = createTimelineLoadGuards(coord, reqA.seq, 'keyA', () => mountedKey)
    assert.equal(guardsA.isLoadCurrent(), true)
    assert.equal(guardsA.isKeyMounted(), true)

    let reconciledForActiveKey = false
    const microtaskA = Promise.resolve().then(() => {
      if (!guardsA.isKeyMounted()) return
      reconciledForActiveKey = true
    })
    // finally runs synchronously BEFORE the queued microtask executes
    coord.finish(reqA.seq, 'keyA', mountedKey)
    assert.equal(guardsA.isLoadCurrent(), false, 'in-flight guard drops after finish')
    assert.equal(guardsA.isKeyMounted(), true, 'mounted-key guard stays true after finish for active key')
    await microtaskA
    assert.equal(reconciledForActiveKey, true, 'post-finish reconcile microtask MUST run for active key')

    // 2. Active key switches before microtask runs: microtask aborts cleanly!
    const reqA2 = coord.begin('keyA', {})
    const guardsA2 = createTimelineLoadGuards(coord, reqA2.seq, 'keyA', () => mountedKey)
    let reconciledAfterSwitch = false
    const microtaskA2 = Promise.resolve().then(() => {
      if (!guardsA2.isKeyMounted()) return
      reconciledAfterSwitch = true
    })
    coord.finish(reqA2.seq, 'keyA', mountedKey)
    mountedKey = 'keyB'
    await microtaskA2
    assert.equal(reconciledAfterSwitch, false, 'post-finish reconcile microtask MUST abort if activeKey changed')
  })
})

describe('v0.14 PR 2: Global Sessions, SessionTarget, Working Target Pill, and Target-Checked Reconciliation', () => {
  test('resolveTargetBarState covers following, matched, mismatch, reloaded draft restore, and detached states', async () => {
    const st = await vite.ssrLoadModule('/src/features/workflow/agent/sessionTarget.ts')
    const draftHex = 'a'.repeat(32)
    const draftId = `wr_${draftHex}`

    // 1. 0-message unpinned session follows current stage
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'none' },
        stageTarget: { kind: 'image' },
        hasMessages: false,
        wfDraft: null,
        hasDraftSnapshot: false,
      }),
      { kind: 'following', stageTarget: { kind: 'image' } },
    )

    // 2. Pinned session on matching stage
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'workflow_run', run_id: 'wr_run_a' },
        stageTarget: { kind: 'workflow_run', run_id: 'wr_run_a' },
        hasMessages: true,
        wfDraft: null,
        hasDraftSnapshot: false,
      }),
      { kind: 'matched', target: { kind: 'workflow_run', run_id: 'wr_run_a' } },
    )

    // 3. Pinned session on different stage -> mismatch with [前往] + [改绑当前页]
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'workflow_run', run_id: 'wr_run_a' },
        stageTarget: { kind: 'video' },
        hasMessages: true,
        wfDraft: null,
        hasDraftSnapshot: false,
      }),
      {
        kind: 'mismatch',
        target: { kind: 'workflow_run', run_id: 'wr_run_a' },
        draftNeedsRestore: false,
        canRestoreDraft: false,
        canRebind: true,
      },
    )

    // 4a. workflow_draft in store while viewing image -> mismatch with [前往] (no restore needed)
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'workflow_draft', draft_id: draftId },
        stageTarget: { kind: 'image' },
        hasMessages: true,
        wfDraft: { draftId: draftHex },
        hasDraftSnapshot: true,
      }),
      {
        kind: 'mismatch',
        target: { kind: 'workflow_draft', draft_id: draftId },
        draftNeedsRestore: false,
        canRestoreDraft: false,
        canRebind: true,
      },
    )

    // 4b. Reloaded / out-of-view workflow_draft not in store -> draftNeedsRestore=true
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'workflow_draft', draft_id: draftId },
        stageTarget: { kind: 'image' },
        hasMessages: true,
        wfDraft: null,
        hasDraftSnapshot: true,
      }),
      {
        kind: 'mismatch',
        target: { kind: 'workflow_draft', draft_id: draftId },
        draftNeedsRestore: true,
        canRestoreDraft: true,
        canRebind: true,
      },
    )

    // 5. Detached session (target=none with existing messages, e.g. after DELETE /runs/{id})
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'none' },
        stageTarget: { kind: 'video' },
        hasMessages: true,
        wasDetached: true,
        wfDraft: null,
        hasDraftSnapshot: false,
      }),
      { kind: 'detached', reason: 'removed', canBind: true },
    )
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'none' },
        stageTarget: { kind: 'none' },
        hasMessages: true,
        wasDetached: true,
        wfDraft: null,
        hasDraftSnapshot: false,
      }),
      { kind: 'detached', reason: 'removed', canBind: false },
    )
    // 5b. Unbound WorkflowStart chat with messages: stays calm 'following' on WorkflowStart and shows 'unbound' (not 'removed') elsewhere
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'none' },
        stageTarget: { kind: 'none' },
        hasMessages: true,
        wasDetached: false,
        wfDraft: null,
        hasDraftSnapshot: false,
      }),
      { kind: 'following', stageTarget: { kind: 'none' } },
    )
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'none' },
        stageTarget: { kind: 'video' },
        hasMessages: true,
        wasDetached: false,
        wfDraft: null,
        hasDraftSnapshot: false,
      }),
      { kind: 'detached', reason: 'unbound', canBind: true },
    )
    // 5c. Pinned mismatch on WorkflowStart (stageTarget=none) disables [改绑当前页]
    assert.deepEqual(
      st.resolveTargetBarState({
        sessionTarget: { kind: 'image' },
        stageTarget: { kind: 'none' },
        hasMessages: true,
        wfDraft: null,
        hasDraftSnapshot: false,
      }),
      {
        kind: 'mismatch',
        target: { kind: 'image' },
        draftNeedsRestore: false,
        canRestoreDraft: false,
        canRebind: false,
      },
    )
  })

  test('Finding #1: unbound/detached none exchanges and handoff-less none turns never mutate unrelated Run B canvas', async () => {
    const st = await vite.ssrLoadModule('/src/features/workflow/agent/sessionTarget.ts')
    const rec = await vite.ssrLoadModule('/src/features/workflow/agent/agentReconcile.ts')
    useStore.setState({ workspace: 'workflow', loadWf: async () => {}, loadRounds: async () => {}, refresh: async () => {} })

    // 1b: doesExchangeTargetMatchStage returns false for none target when mounted stage is Run B or Draft D
    assert.equal(
      st.doesExchangeTargetMatchStage({
        exchangeTarget: { kind: 'none' },
        sessionTarget: { kind: 'none' },
        stageTarget: { kind: 'workflow_run', run_id: 'wr_run_b' },
      }),
      false,
    )
    assert.equal(
      st.doesExchangeTargetMatchStage({
        exchangeTarget: null,
        sessionTarget: { kind: 'none' },
        stageTarget: { kind: 'workflow_draft', draft_id: 'wr_' + 'c'.repeat(32) },
      }),
      false,
    )
    assert.equal(
      st.doesExchangeTargetMatchStage({
        exchangeTarget: { kind: 'none' },
        sessionTarget: { kind: 'none' },
        stageTarget: { kind: 'none' },
      }),
      true,
    )

    // 1a: reconcileLiveSseTerminal with NO handoff and target=none while viewing Run B MUST NOT apply or refresh Run B
    let runBApplied = false
    let runBRefreshed = false
    const runBEditor = { topic: 'Run B', workflow: makeWf({ name: 'Run B 工作流' }) }
    const detachedEditor = { topic: 'Detached', workflow: makeWf({ name: '孤立编辑' }) }
    await rec.reconcileLiveSseTerminal({
      key: 'as_' + '9'.repeat(32),
      turnId: 'turn_unbound',
      row: {
        id: 'turn_unbound',
        user: '离线修改',
        answer: '已生成修改',
        tools: [],
        state: 'done',
        target: { kind: 'none' },
        editor: detachedEditor,
      },
      result: {
        type: 'done',
        message: '已生成修改',
        editor: detachedEditor,
        refresh_run: true,
      },
      activeKeyRef: { current: 'as_' + '9'.repeat(32) },
      activeSessionTargetRef: { current: { kind: 'none' } },
      latestBinding: {
        current: {
          runId: 'wr_run_b',
          editor: runBEditor,
          editorRevision: 'rev_b1',
          apply: async next => { runBApplied = true; return next },
          refresh: async () => { runBRefreshed = true; return runBEditor },
          openRun: () => {},
          run: () => {},
        },
      },
      dispatch: () => {},
      handledRemoteEditors: { current: new Set() },
      toast: () => {},
    })
    assert.equal(runBApplied, false, 'handoff-less none turn must NEVER call apply() on unrelated Run B')
    assert.equal(runBRefreshed, false, 'handoff-less none turn must NEVER call refresh() on unrelated Run B')
  })

  test('Finding #2b: findLatestDraftSnapshot rejects workflow_run and mismatched draft snapshots without cross-target fallback', async () => {
    const st = await vite.ssrLoadModule('/src/features/workflow/agent/sessionTarget.ts')
    const d1 = 'wr_' + '1'.repeat(32)
    const d2 = 'wr_' + '2'.repeat(32)
    const runSnap = { topic: 'Run A', workflow: makeWf({ name: 'Run A' }) }
    const d1Snap = { topic: 'Draft 1', workflow: makeWf({ name: 'Draft 1' }) }
    const d2Snap = { topic: 'Draft 2', workflow: makeWf({ name: 'Draft 2' }) }

    // Only Run A and Draft 1 snapshots exist -> searching for Draft 2 MUST return null (never fall back!)
    assert.equal(
      st.findLatestDraftSnapshot(
        [
          { target: { kind: 'workflow_run', run_id: 'wr_run_a' }, editor: runSnap },
          { target: { kind: 'workflow_draft', draft_id: d1 }, editor: d1Snap },
        ],
        d2,
      ),
      null,
    )
    // Matching Draft 2 snapshot is returned even when newer Run A snapshot follows it
    assert.equal(
      st.findLatestDraftSnapshot(
        [
          { target: { kind: 'workflow_draft', draft_id: d2 }, editor: d2Snap },
          { target: { kind: 'workflow_run', run_id: 'wr_run_a' }, editor: runSnap },
        ],
        d2,
      ),
      d2Snap,
    )
  })

  test('Finding #4a & #5b: reloadSeq supersedes stale override regardless of updated_at & prompt-chat never hijacks non-empty detached sessions', async () => {
    const ctrl = await vite.ssrLoadModule('/src/features/workflow/agent/useAgentSessionController.ts')
    const timelineMod = await vite.ssrLoadModule('/src/features/workflow/agent/useAgentTimeline.ts')

    // 4a: Same updated_at timestamp (as after DELETE /runs/{id} detach), higher reloadSeq wins over stale override
    const stalePinned = { key: 'as_1', updated_at: '2026-12-19T00:00:00Z', target: { kind: 'workflow_run', run_id: 'wr_a' } }
    const freshDetached = { key: 'as_1', updated_at: '2026-12-19T00:00:00Z', target: { kind: 'none' } }
    assert.deepEqual(
      ctrl.resolveActiveSessionRecord({
        activeKey: 'as_1',
        sessions: [freshDetached],
        reloadSeq: 1,
        override: { session: stalePinned, afterReloadSeq: 1 },
      })?.target,
      stalePinned.target,
    )
    assert.deepEqual(
      ctrl.resolveActiveSessionRecord({
        activeKey: 'as_1',
        sessions: [freshDetached],
        reloadSeq: 2,
        override: { session: stalePinned, afterReloadSeq: 1 },
      })?.target,
      freshDetached.target,
    )

    // 5b: registerPromptChatHandler helper only reuses none session when empty (0 exchanges AND 0 message_count)
    assert.equal(
      timelineMod.shouldReuseSessionForPromptChat({
        sessionReady: true, activeKey: 'as_1', busy: false,
        sessionTarget: { kind: 'none' }, requestedTarget: { kind: 'image' },
        exchangeCount: 0, messageCount: 0,
      }),
      true,
    )
    assert.equal(
      timelineMod.shouldReuseSessionForPromptChat({
        sessionReady: true, activeKey: 'as_1', busy: false,
        sessionTarget: { kind: 'none' }, requestedTarget: { kind: 'image' },
        exchangeCount: 1, messageCount: 0,
      }),
      false,
    )
    assert.equal(
      timelineMod.shouldReuseSessionForPromptChat({
        sessionReady: true, activeKey: 'as_1', busy: false,
        sessionTarget: { kind: 'none' }, requestedTarget: { kind: 'image' },
        exchangeCount: 0, messageCount: 2,
      }),
      false,
    )
    assert.equal(
      timelineMod.shouldReuseSessionForPromptChat({
        sessionReady: true, activeKey: 'as_1', busy: false,
        sessionTarget: { kind: 'image' }, requestedTarget: { kind: 'image' },
        exchangeCount: 2, messageCount: 2,
      }),
      true,
    )
    assert.equal(
      timelineMod.shouldReuseSessionForPromptChat({
        sessionReady: false, activeKey: 'as_1', busy: false,
        sessionTarget: { kind: 'none' }, requestedTarget: { kind: 'image' },
        exchangeCount: 0, messageCount: 0,
      }),
      false,
    )
  })

  test('resolveEffectiveTurnTarget & doesProposalMatchStage prevent cross-page silent drift', async () => {
    const st = await vite.ssrLoadModule('/src/features/workflow/agent/sessionTarget.ts')

    // Unpinned follows current stage
    assert.deepEqual(
      st.resolveEffectiveTurnTarget({ sessionTarget: { kind: 'none' }, stageTarget: { kind: 'video' } }),
      { target: { kind: 'video' }, stageMatches: true },
    )
    // Pinned to Run A while viewing Run B keeps Run A and marks stageMatches=false
    assert.deepEqual(
      st.resolveEffectiveTurnTarget({
        sessionTarget: { kind: 'workflow_run', run_id: 'wr_run_a' },
        stageTarget: { kind: 'workflow_run', run_id: 'wr_run_b' },
      }),
      { target: { kind: 'workflow_run', run_id: 'wr_run_a' }, stageMatches: false },
    )
    // Draft promoted to matching run_id treats stage as matched
    const hex = 'b'.repeat(32)
    assert.deepEqual(
      st.resolveEffectiveTurnTarget({
        sessionTarget: { kind: 'workflow_draft', draft_id: `wr_${hex}` },
        stageTarget: { kind: 'workflow_run', run_id: `wr_${hex}` },
      }),
      { target: { kind: 'workflow_run', run_id: `wr_${hex}` }, stageMatches: true },
    )

    // Shot proposal for Run A only matches Run A, never Run B or Image
    const shotProp = { kind: 'shots', run_id: 'wr_run_a', target: { field: 'keyframe_prompt', instruction: 'x' } }
    assert.equal(st.doesProposalMatchStage(shotProp, { kind: 'workflow_run', run_id: 'wr_run_a' }), true)
    assert.equal(st.doesProposalMatchStage(shotProp, { kind: 'workflow_run', run_id: 'wr_run_b' }), false)
    assert.equal(st.doesProposalMatchStage(shotProp, { kind: 'image' }), false)

    // Composer proposal for image only matches image, never video
    const compProp = { kind: 'composer', target: { workspace: 'image', field: 'prompt', instruction: 'x' } }
    assert.equal(st.doesProposalMatchStage(compProp, { kind: 'image' }), true)
    assert.equal(st.doesProposalMatchStage(compProp, { kind: 'video' }), false)
  })

  test('reconcileLiveSseTerminal never mutates Run B canvas when Run A turn settles', async () => {
    const rec = await vite.ssrLoadModule('/src/features/workflow/agent/agentReconcile.ts')
    useStore.setState({ workspace: 'workflow', loadWf: async () => {}, loadRounds: async () => {}, refresh: async () => {} })

    let runBApplied = false
    let runBRefreshed = false
    const runBEditor = { topic: 'Run B', workflow: makeWf({ name: 'Run B 工作流' }) }
    const runAEditor = { topic: 'Run A', workflow: makeWf({ name: 'Run A 更新' }) }
    const dispatched = []

    await rec.reconcileLiveSseTerminal({
      key: 'as_' + '1'.repeat(32),
      turnId: 'turn_run_a',
      row: {
        id: 'turn_run_a',
        user: '修改 Run A',
        answer: '已修改',
        tools: [],
        state: 'done',
        target: { kind: 'workflow_run', run_id: 'wr_run_a' },
        editor: runAEditor,
        editor_saved: true,
        editor_revision: 'rev_a2',
      },
      result: {
        type: 'done',
        message: '已修改',
        editor_saved: true,
        editor_revision: 'rev_a2',
        refresh_run: true,
      },
      activeKeyRef: { current: 'as_' + '1'.repeat(32) },
      activeSessionTargetRef: { current: { kind: 'workflow_run', run_id: 'wr_run_a' } },
      latestBinding: {
        current: {
          runId: 'wr_run_b',
          editor: runBEditor,
          editorRevision: 'rev_b1',
          apply: async next => { runBApplied = true; return next },
          refresh: async () => { runBRefreshed = true; return runBEditor },
          openRun: () => {},
          run: () => {},
        },
      },
      dispatch: a => dispatched.push(a),
      handledRemoteEditors: { current: new Set() },
      toast: () => {},
    })

    assert.equal(runBApplied, false, 'Run A terminal event must NEVER call apply() on Run B canvas')
    assert.equal(runBRefreshed, false, 'Run A terminal event must NEVER call refresh() on Run B canvas')
    assert.ok(dispatched.some(a => a.type === 'AMEND_EXCHANGE' && a.id === 'turn_run_a'))
  })

  test('reconcileLiveSseTerminal auto-opens promoted run from DraftCanvas even when row.target is already workflow_run', async () => {
    const rec = await vite.ssrLoadModule('/src/features/workflow/agent/agentReconcile.ts')
    useStore.setState({ workspace: 'workflow', loadWf: async () => {}, loadRounds: async () => {}, refresh: async () => {} })

    const draftHex = 'd'.repeat(32)
    const draftEditor = { topic: '', workflow: makeWf({ name: '草稿' }) }
    let openedRun = null
    await rec.reconcileLiveSseTerminal({
      key: 'as_' + '2'.repeat(32),
      turnId: 'turn_promote',
      row: {
        id: 'turn_promote',
        user: '创建工作流',
        answer: '已创建',
        tools: [],
        state: 'done',
        target: { kind: 'workflow_run', run_id: 'wr_promoted_1' },
        created_run_id: 'wr_promoted_1',
      },
      result: {
        type: 'done',
        message: '已创建',
        created_run_id: 'wr_promoted_1',
        open_run_id: 'wr_promoted_1',
        refresh_library: true,
      },
      handoff: {
        id: 'turn_promote',
        key: 'as_' + '2'.repeat(32),
        baseToken: { localEditSequence: 0, fingerprint: snapshotFingerprint(draftEditor) },
        baseEditor: draftEditor,
        target: { kind: 'workflow_draft', draft_id: `wr_${draftHex}` },
        matchedStageAtStart: true,
        navIntentSeq: 1,
      },
      activeKeyRef: { current: 'as_' + '2'.repeat(32) },
      activeSessionTargetRef: { current: { kind: 'workflow_run', run_id: 'wr_promoted_1' } },
      latestBinding: {
        current: {
          draftId: draftHex,
          editor: draftEditor,
          localEditSequence: 0,
          getNavIntentSeq: () => 1,
          hasDirtyInlineEdit: () => false,
          hasPendingFiles: () => false,
          apply: async next => next,
          openRun: (id, opts) => { openedRun = { id, opts } },
          run: () => {},
        },
      },
      dispatch: () => {},
      handledRemoteEditors: { current: new Set() },
      toast: () => {},
    })
    assert.equal(openedRun?.id, 'wr_promoted_1')
    assert.equal(openedRun?.opts?.auto, true)
  })

  test('Finding #2a & #5a: createOpenDraftFromRoot delegates to StageBridge openDraft on workflow workspace and WorkflowStart materialization triggers auto-pin', async () => {
    const { StageBridge, buildStageSnapshot } = await vite.ssrLoadModule('/src/features/workflow/stageBridge.ts')
    const rootMod = await vite.ssrLoadModule('/src/features/workflow/RootWorkflowAgent.tsx')
    const rec = await vite.ssrLoadModule('/src/features/workflow/agent/agentReconcile.ts')

    // 1. On workflow workspace, createOpenDraftFromRoot routes through live StageBridge openDraft (flushing prevRunId & bumping draftGen)
    const bridge = new StageBridge()
    useStore.setState({ workspace: 'workflow', wfRun: makeRun({ id: 'wr_prev' }), wfDraft: null })
    let delegated = null
    const stageBinding = {
      editor: { topic: '', workflow: makeWf() },
      runId: 'wr_prev',
      apply: async next => next,
      openRun: () => {},
      openDraft: (wf, opts) => { delegated = { wf, opts } },
      run: () => {},
    }
    const unreg = bridge.register({
      kind: 'workflow_run',
      stageKey: 'wr_prev',
      getBinding: () => stageBinding,
      getSelection: () => ({ selected: '', clearSelection: () => {} }),
      getSnapshot: () => buildStageSnapshot({ kind: 'workflow_run', stageKey: 'wr_prev', binding: stageBinding, selected: '' }),
    })
    const openDraftFromRoot = rootMod.createOpenDraftFromRoot(bridge, 100)
    const draftHex = 'e'.repeat(32)
    await openDraftFromRoot(makeWf({ name: '恢复草稿' }), { draftId: draftHex, topic: '雨夜主题' })
    assert.equal(delegated?.wf.name, '恢复草稿')
    assert.equal(delegated?.opts.draftId, draftHex)
    assert.equal(delegated?.opts.topic, '雨夜主题')
    unreg()
    bridge.reset()

    // 2. From image workspace, createOpenDraftFromRoot clears wfRun, sets wfDraft, and switches to workflow
    useStore.setState({ workspace: 'image', wfRun: makeRun({ id: 'wr_prev' }), wfDraft: null })
    await openDraftFromRoot(makeWf({ name: '跨页恢复草稿' }), { draftId: draftHex, topic: '晴日主题' })
    assert.equal(useStore.getState().workspace, 'workflow')
    assert.equal(useStore.getState().wfRun, null)
    assert.equal(useStore.getState().wfDraft?.draftId, draftHex)
    assert.equal(useStore.getState().wfDraft?.topic, '晴日主题')
    useStore.getState().setWfDraft(null)

    // 3. Materializing a draft from WorkflowStart (target=none) triggers onMaterializedDraft auto-pin with canonical wr_<hex>
    const blankEditor = { topic: '', workflow: makeWf({ name: '空白' }) }
    const nextEditor = { topic: '新主题', workflow: makeWf({ name: '新生成草稿' }) }
    let pinnedDraft = null
    await rec.reconcileLiveSseTerminal({
      key: 'as_' + '3'.repeat(32),
      turnId: 'turn_mat',
      row: { id: 'turn_mat', user: '建流程', answer: '好了', tools: [], state: 'done', target: { kind: 'none' }, editor: nextEditor },
      result: { type: 'done', message: '好了', editor: nextEditor },
      handoff: {
        id: 'turn_mat',
        key: 'as_' + '3'.repeat(32),
        baseToken: { localEditSequence: 0, fingerprint: snapshotFingerprint(blankEditor) },
        baseEditor: blankEditor,
        target: { kind: 'none' },
        matchedStageAtStart: true,
      },
      activeKeyRef: { current: 'as_' + '3'.repeat(32) },
      activeSessionTargetRef: { current: { kind: 'none' } },
      latestBinding: {
        current: {
          editor: blankEditor,
          localEditSequence: 0,
          apply: async next => ({ editor: next, draftId: draftHex, token: { localEditSequence: 0, fingerprint: snapshotFingerprint(next) } }),
          openRun: () => {},
          run: () => {},
        },
      },
      dispatch: () => {},
      handledRemoteEditors: { current: new Set() },
      toast: () => {},
      onMaterializedDraft: (k, did) => { pinnedDraft = { k, did } },
    })
    assert.deepEqual(pinnedDraft, { k: 'as_' + '3'.repeat(32), did: `wr_${draftHex}` })
  })

  test('new PR 2 Working Target Pill & proposal mismatch copy contains zero banned terms', () => {
    const samples = [
      AGENT_COPY.agent.context.targetPrefix,
      AGENT_COPY.agent.context.goToTarget,
      AGENT_COPY.agent.context.rebindCurrent,
      AGENT_COPY.agent.context.bindCurrent,
      AGENT_COPY.agent.context.restoreDraft,
      AGENT_COPY.agent.context.detached,
      AGENT_COPY.agent.context.unboundHint,
      AGENT_COPY.agent.context.rebinding,
      AGENT_COPY.agent.context.rebound('深夜拉面馆'),
      AGENT_COPY.agent.context.rebindBusy,
      AGENT_COPY.agent.context.rebindOffline,
      AGENT_COPY.agent.context.mismatchAction,
      AGENT_COPY.agent.context.draftTarget,
      AGENT_COPY.agent.context.unboundTarget,
      AGENT_COPY.agent.session.running,
      AGENT_COPY.proposal.goToTarget,
      AGENT_COPY.proposal.targetMismatch('生图'),
    ]
    for (const text of samples) {
      assert.deepEqual(findBannedTerms(text, 'chrome'), [], `banned term leaked in: ${text}`)
    }
  })
})

