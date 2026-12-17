import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { api, ApiError } from '../../../api/client'
import { normalizeWorkflowDef, normalizeWorkflowRun, toWorkflowDraftWire, type StepCatalogItem, type WfDef, type WfRun, type WfStep } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { snapshotFingerprint } from '../agent/agentTypes'
import type { AgentBinding } from '../WorkflowAgent'
import type { RunAction } from '../WorkflowAssets'
import { LEGACY_PORTS, LEGACY_TEMPLATE_FIELDS, newNode, removeNode, validateWorkflowGraph } from '../workflowGraph'
import {
  getRunCoordinator, notifyCoordinator, resumeCoordinatorQueue, scheduleCoordinator,
  serializeCoordinatorWrite, subscribeRunCoordinator, useRunSaveQueue, type RunCoordinator,
} from './useRunSaveQueue'
import { findOrphanedShotConflicts, overlayRetainedShotEdits, useShotEdits } from './useShotEdits'
import type { DescriptionEditMeta } from './WorkflowDescription'
import type { CarriedChat, OpenRunOptions, OutputEditor, PendingWrite, Selection, StepUpdate, WorkflowUpdate } from './workflowTypes'

function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value)
  if (Array.isArray(value)) return `[${value.map(item => canonicalJson(item === undefined ? null : item)).join(',')}]`
  const rec = value as Record<string, unknown>
  const keys = Object.keys(rec).filter(k => rec[k] !== undefined).sort()
  return `{${keys.map(k => `${JSON.stringify(k)}:${canonicalJson(rec[k])}`).join(',')}}`
}

function jsonEq(a: unknown, b: unknown): boolean {
  if (a === undefined && b === undefined) return true
  if (a === undefined || b === undefined) return false
  return canonicalJson(a) === canonicalJson(b)
}

export class RebaseConflictError extends Error {
  readonly code = 'revision_conflict' as const
  readonly stepIds: string[]

  constructor(message: string, stepIds: string[] = []) {
    super(message)
    this.name = 'RebaseConflictError'
    this.stepIds = stepIds
  }
}

export type RebaseAttempt =
  | { ok: true; draft: { topic: string; workflow: WfDef }; idRemap: Map<string, string> }
  | { ok: false; message: string; stepIds: string[] }

export function applyCoordinatorOverlays(remoteRun: WfRun, entry: RunCoordinator): WfRun {
  const retained = entry.conflict?.local ?? entry.retainedDraft
  const withConfig = retained && (remoteRun.topic !== retained.topic || remoteRun.workflow !== retained.workflow)
    ? { ...remoteRun, topic: retained.topic, workflow: retained.workflow }
    : remoteRun
  return overlayRetainedShotEdits(withConfig, entry)
}

const TEMPLATE_REF_RE = /\{\{(\s*)([A-Za-z0-9_-]+)((?:\.[A-Za-z0-9_.-]+)?\s*)\}\}/g

function allocateUniqueStepId(baseId: string, usedIds: Set<string>): string {
  const prefix = baseId.replace(/_\d+$/, '')
  let n = 2
  let candidate = `${prefix}_${n}`
  while (usedIds.has(candidate)) {
    candidate = `${prefix}_${++n}`
  }
  usedIds.add(candidate)
  return candidate
}

function remapLocalStepIds(
  steps: WfStep[],
  remap: ReadonlyMap<string, string>,
  stepCatalog: readonly StepCatalogItem[],
): WfStep[] {
  if (!remap.size) return steps
  return steps.map(step => {
    const nextId = remap.get(step.id) ?? step.id
    const cat = stepCatalog.find(c => c.type === step.type)
    const portFields = Object.keys(cat?.input_ports ?? LEGACY_PORTS[step.type] ?? {})
    const tplFields = cat?.template_fields ?? LEGACY_TEMPLATE_FIELDS[step.type] ?? []
    let nextConfig = step.config
    let configChanged = false
    const ensureConfig = () => {
      if (!configChanged) {
        nextConfig = { ...step.config }
        configChanged = true
      }
      return nextConfig
    }
    for (const field of portFields) {
      const value = step.config[field]
      if (typeof value === 'string' && remap.has(value)) {
        ensureConfig()[field] = remap.get(value)!
      } else if (Array.isArray(value) && value.some(item => typeof item === 'string' && remap.has(item))) {
        ensureConfig()[field] = value.map(item => (typeof item === 'string' ? (remap.get(item) ?? item) : item))
      }
    }
    for (const field of tplFields) {
      const value = step.config[field]
      if (typeof value !== 'string') continue
      const replaced = value.replace(TEMPLATE_REF_RE, (match, ws: string, root: string, rest: string) => {
        if ((root === 'scene' && step.type === 'image_gen')
          || (root === 'scene_count' && step.type === 'llm_script')) {
          return match
        }
        const mapped = remap.get(root)
        return mapped ? `{{${ws}${mapped}${rest}}}` : match
      })
      if (replaced !== value) {
        ensureConfig()[field] = replaced
      }
    }
    if (nextId === step.id && !configChanged) return step
    return { ...step, id: nextId, config: nextConfig }
  })
}

function insertRelativeStep(
  target: WfStep[],
  step: WfStep,
  sourceOrder: readonly WfStep[],
  sourceIndex: number,
) {
  for (let i = sourceIndex - 1; i >= 0; i--) {
    const prevIdx = target.findIndex(item => item.id === sourceOrder[i].id)
    if (prevIdx >= 0) {
      target.splice(prevIdx + 1, 0, step)
      return
    }
  }
  for (let i = sourceIndex + 1; i < sourceOrder.length; i++) {
    const nextIdx = target.findIndex(item => item.id === sourceOrder[i].id)
    if (nextIdx >= 0) {
      target.splice(nextIdx, 0, step)
      return
    }
  }
  target.push(step)
}

function valueReferencesAnyId(
  value: unknown,
  stepType: WfStep['type'],
  isTemplate: boolean,
  targetIds: ReadonlySet<string>,
): boolean {
  if (!targetIds.size) return false
  if (isTemplate) {
    if (typeof value !== 'string') return false
    for (const match of value.matchAll(TEMPLATE_REF_RE)) {
      const root = match[2]
      if ((root === 'scene' && stepType === 'image_gen')
        || (root === 'scene_count' && stepType === 'llm_script')) {
        continue
      }
      if (targetIds.has(root)) return true
    }
    return false
  }
  if (typeof value === 'string') return targetIds.has(value)
  if (Array.isArray(value)) return value.some(item => typeof item === 'string' && targetIds.has(item))
  return false
}

function mergeStep(
  baseStep: WfStep | undefined,
  localStep: WfStep,
  remoteStep: WfStep,
  idRemap: ReadonlyMap<string, string>,
  stepCatalog: readonly StepCatalogItem[],
): { ok: true; step: WfStep } | { ok: false; stepId: string } {
  if (!baseStep) {
    if (localStep.type !== remoteStep.type || !jsonEq(localStep, remoteStep)) {
      return { ok: false, stepId: localStep.id }
    }
    return { ok: true, step: structuredClone(localStep) }
  }
  if (
    localStep.type !== baseStep.type
    || remoteStep.type !== baseStep.type
    || localStep.type !== remoteStep.type
  ) {
    // Treat a step type change as an identity replacement: preserve a unilateral replacement in full,
    // or fail closed as a non-auto-mergeable conflict if both sides changed this step identity.
    if (jsonEq(remoteStep, baseStep)) return { ok: true, step: structuredClone(localStep) }
    if (jsonEq(localStep, baseStep)) return { ok: true, step: structuredClone(remoteStep) }
    if (localStep.type === remoteStep.type && jsonEq(localStep, remoteStep)) {
      return { ok: true, step: structuredClone(remoteStep) }
    }
    return { ok: false, stepId: localStep.id }
  }

  const cat = stepCatalog.find(c => c.type === localStep.type)
  const portFields = new Set(Object.keys(cat?.input_ports ?? LEGACY_PORTS[localStep.type] ?? {}))
  const tplFields = new Set(cat?.template_fields ?? LEGACY_TEMPLATE_FIELDS[localStep.type] ?? [])
  const remappedTargets = new Set(idRemap.values())

  const keys = new Set([
    ...Object.keys(baseStep.config ?? {}),
    ...Object.keys(remoteStep.config ?? {}),
    ...Object.keys(localStep.config ?? {}),
  ])
  const config: Record<string, unknown> = {}
  for (const key of keys) {
    const baseVal = baseStep.config?.[key]
    const localVal = localStep.config?.[key]
    const remoteVal = remoteStep.config?.[key]
    const localChanged = !jsonEq(localVal, baseVal)
    const remoteChanged = !jsonEq(remoteVal, baseVal)
    if (
      remappedTargets.size > 0
      && localChanged
      && remoteChanged
      && !jsonEq(localVal, remoteVal)
      && (portFields.has(key) || tplFields.has(key))
      && valueReferencesAnyId(localVal, localStep.type, tplFields.has(key), remappedTargets)
    ) {
      return { ok: false, stepId: localStep.id }
    }
    const chosen = localChanged ? localVal : remoteVal
    if (chosen !== undefined) config[key] = chosen
  }
  return {
    ok: true,
    step: {
      ...remoteStep,
      name: localStep.name !== baseStep.name ? localStep.name : remoteStep.name,
      enabled: localStep.enabled !== baseStep.enabled ? localStep.enabled : remoteStep.enabled,
      pause_after: localStep.pause_after !== baseStep.pause_after ? localStep.pause_after : remoteStep.pause_after,
      position: !jsonEq(localStep.position, baseStep.position) ? localStep.position : remoteStep.position,
      config,
    },
  }
}

function mergeScalar<T>(baseVal: T, localVal: T, remoteVal: T): { ok: true; value: T } | { ok: false } {
  const localChanged = !jsonEq(localVal, baseVal)
  const remoteChanged = !jsonEq(remoteVal, baseVal)
  if (localChanged && remoteChanged && !jsonEq(localVal, remoteVal)) return { ok: false }
  return { ok: true, value: localChanged ? localVal : remoteVal }
}

export function tryRebaseRunEdits(
  base: { topic: string; workflow: WfDef } | undefined,
  local: { topic: string; workflow: WfDef },
  remote: WfRun,
  stepCatalog: readonly StepCatalogItem[],
  pendingAssetStepIds?: ReadonlySet<string>,
): RebaseAttempt {
  const idRemap = new Map<string, string>()
  if (!base) {
    return { ok: false, message: C.conflict.rebaseNoBase, stepIds: [] }
  }
  const baseWf = normalizeWorkflowDef(base.workflow)
  const localWf = normalizeWorkflowDef(local.workflow)
  const remoteWf = normalizeWorkflowDef(remote.workflow)
  const mergedTopic = mergeScalar(base.topic, local.topic, remote.topic)
  const mergedName = mergeScalar(baseWf.name, localWf.name, remoteWf.name)
  const mergedDesc = mergeScalar(baseWf.description, localWf.description, remoteWf.description)
  const mergedDefaultTopic = mergeScalar(baseWf.default_topic, localWf.default_topic, remoteWf.default_topic)
  if (!mergedTopic.ok || !mergedName.ok || !mergedDesc.ok || !mergedDefaultTopic.ok) {
    return { ok: false, message: C.conflict.rebaseFieldConflict, stepIds: [] }
  }
  const topic = mergedTopic.value
  const baseVars = base.workflow.variables ?? {}
  const localVars = local.workflow.variables ?? {}
  const remoteVars = remote.workflow.variables ?? {}
  const varKeys = new Set([...Object.keys(baseVars), ...Object.keys(localVars), ...Object.keys(remoteVars)])
  const mergedVars: Record<string, string | number | boolean> = {}
  for (const key of varKeys) {
    const localChanged = localVars[key] !== baseVars[key]
    const val = localChanged ? localVars[key] : remoteVars[key]
    if (val !== undefined) mergedVars[key] = val
  }

  const hasPendingAssets = !!pendingAssetStepIds && pendingAssetStepIds.size > 0
  let steps: WfStep[]
  if (!hasPendingAssets && jsonEq(local.workflow.steps, base.workflow.steps)) {
    steps = structuredClone(remote.workflow.steps)
  } else if (jsonEq(remote.workflow.steps, base.workflow.steps)) {
    steps = structuredClone(local.workflow.steps)
  } else {
    const baseById = new Map(base.workflow.steps.map(s => [s.id, s]))
    const remoteById = new Map(remote.workflow.steps.map(s => [s.id, s]))
    const rawLocalById = new Map(local.workflow.steps.map(s => [s.id, s]))

    // Iteratively remap concurrent same-ID additions and any dependent local-added steps so
    // remote downstream links stay completely intact.
    const usedIds = new Set<string>([
      ...baseById.keys(),
      ...remoteById.keys(),
      ...rawLocalById.keys(),
    ])
    let localSteps = structuredClone(local.workflow.steps)
    for (let pass = 0; pass <= local.workflow.steps.length; pass++) {
      let addedRemap = false
      for (let i = 0; i < local.workflow.steps.length; i++) {
        const origId = local.workflow.steps[i].id
        if (baseById.has(origId) || !remoteById.has(origId) || idRemap.has(origId)) continue
        const candidateLocal = localSteps[i]
        const remoteStep = remoteById.get(origId)!
        const hasLocalPendingFiles = pendingAssetStepIds?.has(origId) ?? false
        if (!jsonEq(candidateLocal, remoteStep) || hasLocalPendingFiles) {
          idRemap.set(origId, allocateUniqueStepId(origId, usedIds))
          addedRemap = true
        }
      }
      if (!addedRemap) break
      localSteps = remapLocalStepIds(structuredClone(local.workflow.steps), idRemap, stepCatalog)
    }

    const remappedPendingAssetIds = new Set<string>(
      [...(pendingAssetStepIds ?? [])].map(id => idRemap.get(id) ?? id),
    )
    const localById = new Map(localSteps.map(s => [s.id, s]))

    const baseOrder = base.workflow.steps.map(s => s.id)
    const remoteSurviving = remote.workflow.steps.map(s => s.id).filter(id => baseById.has(id))
    const localSurviving = localSteps.map(s => s.id).filter(id => baseById.has(id))
    const remoteReordered = !jsonEq(remoteSurviving, baseOrder.filter(id => remoteById.has(id)))
    const localReordered = !jsonEq(localSurviving, baseOrder.filter(id => localById.has(id)))

    const conflictStepIds: string[] = []
    if (localReordered && !remoteReordered) {
      steps = []
      const emitted = new Set<string>()
      for (const localStep of localSteps) {
        const baseStep = baseById.get(localStep.id)
        const remoteStep = remoteById.get(localStep.id)
        if (remoteStep) {
          const merged = mergeStep(baseStep, localStep, remoteStep, idRemap, stepCatalog)
          if (!merged.ok) {
            conflictStepIds.push(merged.stepId)
          } else {
            steps.push(merged.step)
          }
          emitted.add(localStep.id)
        } else if (!baseStep || !jsonEq(localStep, baseStep) || remappedPendingAssetIds.has(localStep.id)) {
          steps.push(structuredClone(localStep))
          emitted.add(localStep.id)
        }
      }
      for (let i = 0; i < remote.workflow.steps.length; i++) {
        const remoteStep = remote.workflow.steps[i]
        if (emitted.has(remoteStep.id)) continue
        const baseStep = baseById.get(remoteStep.id)
        if (!baseStep || !jsonEq(remoteStep, baseStep)) {
          insertRelativeStep(steps, structuredClone(remoteStep), remote.workflow.steps, i)
          emitted.add(remoteStep.id)
        }
      }
    } else {
      steps = []
      const emitted = new Set<string>()
      for (const remoteStep of remote.workflow.steps) {
        const baseStep = baseById.get(remoteStep.id)
        const localStep = localById.get(remoteStep.id)
        if (!localStep) {
          // Deleted locally: drop unless remote modified it relative to base.
          if (!baseStep || !jsonEq(remoteStep, baseStep)) {
            steps.push(structuredClone(remoteStep))
            emitted.add(remoteStep.id)
          }
          continue
        }
        const merged = mergeStep(baseStep, localStep, remoteStep, idRemap, stepCatalog)
        if (!merged.ok) {
          conflictStepIds.push(merged.stepId)
        } else {
          steps.push(merged.step)
        }
        emitted.add(remoteStep.id)
      }
      for (let i = 0; i < localSteps.length; i++) {
        const localStep = localSteps[i]
        if (emitted.has(localStep.id)) continue
        const baseStep = baseById.get(localStep.id)
        if (!baseStep || !jsonEq(localStep, baseStep) || remappedPendingAssetIds.has(localStep.id)) {
          insertRelativeStep(steps, structuredClone(localStep), localSteps, i)
          emitted.add(localStep.id)
        }
      }
    }

    if (conflictStepIds.length > 0) {
      return {
        ok: false,
        message: C.conflict.rebaseStepConflict,
        stepIds: [...new Set(conflictStepIds)],
      }
    }

    if (pendingAssetStepIds && pendingAssetStepIds.size > 0) {
      const droppedAssetSteps: string[] = []
      for (const origId of pendingAssetStepIds) {
        const targetId = idRemap.get(origId) ?? origId
        const targetStep = steps.find(step => step.id === targetId)
        if (!targetStep || targetStep.type !== 'asset_input') {
          droppedAssetSteps.push(origId)
        }
      }
      if (droppedAssetSteps.length > 0) {
        return {
          ok: false,
          message: C.conflict.rebaseAssetConflict,
          stepIds: [...new Set(droppedAssetSteps)],
        }
      }
    }

    const mergedValid = validateWorkflowGraph(steps, stepCatalog)
    if (!mergedValid.ok) {
      const localValid = validateWorkflowGraph(local.workflow.steps, stepCatalog)
      const remoteValid = validateWorkflowGraph(remote.workflow.steps, stepCatalog)
      if (localValid.ok && remoteValid.ok) {
        return {
          ok: false,
          message: C.conflict.rebaseEdgeConflict,
          stepIds: [...new Set(mergedValid.issues.map(issue => issue.step_id).filter(Boolean))],
        }
      }
    }
  }

  return {
    ok: true,
    idRemap,
    draft: {
      topic,
      workflow: {
        ...remoteWf,
        name: mergedName.value,
        description: mergedDesc.value,
        default_topic: mergedDefaultTopic.value,
        variables: mergedVars,
        steps,
      },
    },
  }
}

export function rebaseRunEdits(
  base: { topic: string; workflow: WfDef } | undefined,
  local: { topic: string; workflow: WfDef },
  remote: WfRun,
  stepCatalog: readonly StepCatalogItem[],
  pendingAssetStepIds?: ReadonlySet<string>,
): { topic: string; workflow: WfDef } {
  const result = tryRebaseRunEdits(base, local, remote, stepCatalog, pendingAssetStepIds)
  if (!result.ok) {
    throw new RebaseConflictError(result.message, result.stepIds)
  }
  return result.draft
}

function hasEntryPendingAssets(entry: RunCoordinator): boolean {
  if (!entry.pendingAssets || entry.pendingAssets.size === 0) return false
  for (const list of entry.pendingAssets.values()) {
    if (list.length > 0) return true
  }
  return false
}

function nextSettledStatus(entry: RunCoordinator, ignoreConfigKey = false): RunCoordinator['status'] {
  if (entry.conflict || entry.shotConflicts.size > 0) return 'conflict'
  const otherPending = ignoreConfigKey
    ? [...entry.pending.keys()].some(key => key !== 'config')
    : entry.pending.size > 0
  if (otherPending || entry.shotEdits.size > 0 || !!entry.retainedDraft || hasEntryPendingAssets(entry)) {
    return 'pending'
  }
  return 'saved'
}

function mergeServerAssetFiles(draftWorkflow: WfDef, serverWorkflow: WfDef): WfDef {
  const serverById = new Map(serverWorkflow.steps.map(step => [step.id, step]))
  let changed = false
  const steps = draftWorkflow.steps.map(step => {
    if (step.type !== 'asset_input') return step
    const serverStep = serverById.get(step.id)
    if (!serverStep || serverStep.type !== 'asset_input') return step
    const serverFiles = Array.isArray(serverStep.config?.asset_files)
      ? (serverStep.config.asset_files as string[])
      : []
    const localFiles = Array.isArray(step.config?.asset_files)
      ? (step.config.asset_files as string[])
      : []
    const merged = [...localFiles]
    for (const fn of serverFiles) {
      if (!merged.includes(fn)) merged.push(fn)
    }
    if (merged.length === localFiles.length) return step
    changed = true
    return { ...step, config: { ...step.config, asset_files: merged } }
  })
  return changed ? { ...draftWorkflow, steps } : draftWorkflow
}

function matchesExpectedPostAssetRun(
  base: { topic: string; workflow: WfDef },
  refreshed: WfRun,
  uploadedFilenamesByStep: ReadonlyMap<string, string[]>,
  uploadedCountByStep: ReadonlyMap<string, number>,
): boolean {
  if (refreshed.topic !== base.topic) return false
  if (
    refreshed.workflow.name !== base.workflow.name
    || refreshed.workflow.description !== base.workflow.description
    || refreshed.workflow.default_topic !== base.workflow.default_topic
    || !jsonEq(refreshed.workflow.variables ?? {}, base.workflow.variables ?? {})
  ) {
    return false
  }
  const baseSteps = base.workflow.steps
  const refreshedSteps = refreshed.workflow.steps
  if (baseSteps.length !== refreshedSteps.length) return false
  for (let i = 0; i < baseSteps.length; i++) {
    const b = baseSteps[i]
    const r = refreshedSteps[i]
    if (
      b.id !== r.id
      || b.type !== r.type
      || b.name !== r.name
      || b.enabled !== r.enabled
      || b.pause_after !== r.pause_after
      || !jsonEq(b.position, r.position)
    ) {
      return false
    }
    const uploadedCount = uploadedCountByStep.get(b.id) ?? 0
    if (uploadedCount === 0 || b.type !== 'asset_input') {
      if (!jsonEq(b.config ?? {}, r.config ?? {})) return false
      continue
    }
    const bRest = { ...(b.config ?? {}) }
    const rRest = { ...(r.config ?? {}) }
    const bFiles = Array.isArray(bRest.asset_files) ? (bRest.asset_files as string[]) : []
    const rFiles = Array.isArray(rRest.asset_files) ? (rRest.asset_files as string[]) : []
    delete bRest.asset_files
    delete rRest.asset_files
    if (!jsonEq(bRest, rRest)) return false
    for (const fn of bFiles) {
      if (!rFiles.includes(fn)) return false
    }
    const added = rFiles.filter(fn => !bFiles.includes(fn))
    const expectedNames = uploadedFilenamesByStep.get(b.id) ?? []
    if (expectedNames.length === uploadedCount) {
      if (added.length !== expectedNames.length) return false
      for (const fn of expectedNames) {
        if (!rFiles.includes(fn)) return false
      }
    } else if (added.length !== uploadedCount) {
      return false
    }
  }
  return true
}

async function flushPendingAssetsForRun(
  runId: string,
  baseRun: WfRun,
  entry: RunCoordinator,
  idRemap?: ReadonlyMap<string, string>,
): Promise<{
  run: WfRun
  remaining: Map<string, File[]>
  error: unknown
  uploadedAny: boolean
  refreshed: boolean
  uploadedFilenamesByStep: Map<string, string[]>
  uploadedCountByStep: Map<string, number>
}> {
  const remaining = new Map<string, File[]>()
  const uploadedFilenamesByStep = new Map<string, string[]>()
  const uploadedCountByStep = new Map<string, number>()
  if (!entry.pendingAssets?.size) {
    return {
      run: baseRun, remaining, error: null, uploadedAny: false, refreshed: false,
      uploadedFilenamesByStep, uploadedCountByStep,
    }
  }
  const entries = [...entry.pendingAssets.entries()]
  let uploadedAny = false
  let uploadError: unknown = null
  for (const [origStepId, fileList] of entries) {
    if (!fileList.length) continue
    const targetStepId = idRemap?.get(origStepId) ?? origStepId
    const targetStep = baseRun.workflow.steps.find(step => step.id === targetStepId && step.type === 'asset_input')
    if (!targetStep) {
      remaining.set(targetStepId, [...fileList])
      uploadError ??= new ApiError(409, '', 'revision_conflict')
      continue
    }
    if (uploadError) {
      remaining.set(targetStepId, [...fileList])
      continue
    }
    for (let i = 0; i < fileList.length; i++) {
      try {
        const res = await api.wf.uploadAsset(runId, fileList[i], targetStepId) as { asset?: { filename?: string } } | undefined
        uploadedAny = true
        uploadedCountByStep.set(targetStepId, (uploadedCountByStep.get(targetStepId) ?? 0) + 1)
        const fn = res?.asset?.filename
        if (typeof fn === 'string' && fn) {
          const list = uploadedFilenamesByStep.get(targetStepId) ?? []
          list.push(fn)
          uploadedFilenamesByStep.set(targetStepId, list)
        }
      } catch (err) {
        remaining.set(targetStepId, fileList.slice(i))
        uploadError = err
        break
      }
    }
  }
  let latestRun = baseRun
  let refreshed = false
  if (uploadedAny) {
    try {
      latestRun = (await api.wf.run(runId)).run
      refreshed = true
    } catch {
      /* keep latestRun when refresh fails transiently */
    }
  }
  return {
    run: latestRun, remaining, error: uploadError, uploadedAny, refreshed,
    uploadedFilenamesByStep, uploadedCountByStep,
  }
}

function createPendingAssetsWriter(runId: string): PendingWrite {
  const writeAssets: PendingWrite = async () => {
    const liveEntry = getRunCoordinator(runId)
    if (liveEntry.conflict || !hasEntryPendingAssets(liveEntry)) {
      if (liveEntry.pending.get('assets') === writeAssets) liveEntry.pending.delete('assets')
      return
    }
    liveEntry.status = 'saving'
    notifyCoordinator(liveEntry)
    const currentRun = useStore.getState().wfRun?.id === runId
      ? useStore.getState().wfRun!
      : (await api.wf.run(runId)).run
    const expectedBase = liveEntry.baseSnapshot ?? { topic: currentRun.topic, workflow: currentRun.workflow }
    const result = await flushPendingAssetsForRun(runId, currentRun, liveEntry)
    if (result.refreshed) {
      if (
        !matchesExpectedPostAssetRun(
          expectedBase,
          result.run,
          result.uploadedFilenamesByStep,
          result.uploadedCountByStep,
        )
      ) {
        liveEntry.pendingAssets = result.remaining.size > 0 ? result.remaining : undefined
        if (result.remaining.size === 0 && liveEntry.pending.get('assets') === writeAssets) {
          liveEntry.pending.delete('assets')
        }
        liveEntry.pending.delete('config')
        const localDraftBase = liveEntry.retainedDraft ?? expectedBase
        const localDraft = {
          ...localDraftBase,
          workflow: mergeServerAssetFiles(localDraftBase.workflow, result.run.workflow),
        }
        liveEntry.retainedDraft = localDraft
        if (result.run.editor_revision) liveEntry.acknowledgedRevision = result.run.editor_revision
        liveEntry.conflict = {
          local: localDraft,
          remote: result.run,
          base: expectedBase,
        }
        liveEntry.status = 'conflict'
        notifyCoordinator(liveEntry)
        throw new ApiError(409, '', 'revision_conflict')
      }
      if (result.run.editor_revision) liveEntry.acknowledgedRevision = result.run.editor_revision
      liveEntry.baseSnapshot = { topic: result.run.topic, workflow: result.run.workflow }
    }
    if (result.remaining.size > 0) {
      liveEntry.pendingAssets = result.remaining
      if (liveEntry.retainedDraft && result.refreshed) {
        liveEntry.retainedDraft = {
          ...liveEntry.retainedDraft,
          workflow: mergeServerAssetFiles(liveEntry.retainedDraft.workflow, result.run.workflow),
        }
      }
      liveEntry.status = 'error'
      notifyCoordinator(liveEntry)
      if (result.refreshed && useStore.getState().wfRun?.id === runId) {
        useStore.getState().setWfRun(applyCoordinatorOverlays(result.run, liveEntry))
      }
      throw result.error
    }
    liveEntry.pendingAssets = undefined
    if (liveEntry.pending.get('assets') === writeAssets) liveEntry.pending.delete('assets')
    if (liveEntry.retainedDraft && result.refreshed) {
      liveEntry.retainedDraft = {
        ...liveEntry.retainedDraft,
        workflow: mergeServerAssetFiles(liveEntry.retainedDraft.workflow, result.run.workflow),
      }
    }
    liveEntry.status = nextSettledStatus(liveEntry)
    notifyCoordinator(liveEntry)
    if (result.refreshed && useStore.getState().wfRun?.id === runId) {
      useStore.getState().setWfRun(applyCoordinatorOverlays(result.run, liveEntry))
    }
  }
  return writeAssets
}

function createConflictRecoveryWriter(runId: string): PendingWrite {
  const recoveryWrite: PendingWrite = async () => {
    const liveEntry = getRunCoordinator(runId)
    if (liveEntry.conflict) return
    liveEntry.status = 'saving'
    notifyCoordinator(liveEntry)
    try {
      const { run: remote } = await api.wf.run(runId)
      if (remote.editor_revision) liveEntry.acknowledgedRevision = remote.editor_revision
      const localDraft = liveEntry.retainedDraft ?? { topic: remote.topic, workflow: remote.workflow }
      if (liveEntry.pending.get('config') === recoveryWrite) {
        liveEntry.pending.delete('config')
      }
      liveEntry.conflict = {
        local: localDraft,
        remote,
        base: liveEntry.baseSnapshot,
      }
      liveEntry.status = 'conflict'
      notifyCoordinator(liveEntry)
    } catch (error) {
      liveEntry.status = 'error'
      notifyCoordinator(liveEntry)
      throw error
    }
    throw new ApiError(409, '', 'revision_conflict')
  }
  return recoveryWrite
}

function createConfigWriter(
  runId: string,
  draft: { topic: string; workflow: WfDef },
  editGen: number,
): PendingWrite {
  const writeConfig: PendingWrite = async () => {
    const liveEntry = getRunCoordinator(runId)
    if (liveEntry.conflict) return
    const payloadDraft = liveEntry.retainedDraft ?? draft
    const payloadEditGen = liveEntry.retainedDraft ? liveEntry.editGeneration : editGen
    liveEntry.status = 'saving'
    notifyCoordinator(liveEntry)
    const { run: saved } = await api.wf.update(runId, {
      topic: payloadDraft.topic,
      workflow: toWorkflowDraftWire(payloadDraft.workflow),
      if_revision: liveEntry.acknowledgedRevision || undefined,
    }).catch(async error => {
      if (error instanceof ApiError && error.code === 'revision_conflict') {
        try {
          const remote = normalizeWorkflowRun((await api.wf.run(runId)).run)
          if (remote.editor_revision) liveEntry.acknowledgedRevision = remote.editor_revision
          liveEntry.pending.delete('config')
          liveEntry.conflict = {
            local: liveEntry.retainedDraft ?? payloadDraft,
            remote,
            base: liveEntry.baseSnapshot,
          }
          liveEntry.status = 'conflict'
          notifyCoordinator(liveEntry)
        } catch {
          // Keep a retryable conflict-recovery operation when fetching remote fails.
          if (liveEntry.pending.get('config') === writeConfig) {
            liveEntry.pending.set('config', createConflictRecoveryWriter(runId))
          }
          liveEntry.status = 'error'
          notifyCoordinator(liveEntry)
        }
        throw error
      }
      liveEntry.status = 'error'
      notifyCoordinator(liveEntry)
      throw error
    })
    // Always advance the acknowledged revision even if a newer local edit was queued in flight.
    if (saved.editor_revision) {
      liveEntry.acknowledgedRevision = saved.editor_revision
    }
    liveEntry.baseSnapshot = { topic: saved.topic, workflow: saved.workflow }
    const isLatestLocal = liveEntry.editGeneration === payloadEditGen
      && (
        !liveEntry.retainedDraft
        || (liveEntry.retainedDraft.workflow === payloadDraft.workflow && liveEntry.retainedDraft.topic === payloadDraft.topic)
      )
    if (isLatestLocal) {
      liveEntry.retainedDraft = undefined
    }
    liveEntry.status = nextSettledStatus(liveEntry, true)
    notifyCoordinator(liveEntry)

    if (!isLatestLocal) return
    const latest = useStore.getState().wfRun
    if (latest?.id !== runId) return
    useStore.getState().setWfRun(overlayRetainedShotEdits(saved, liveEntry))
  }
  return writeConfig
}

export function canCommitAgentRefresh(params: {
  startEditGen: number
  liveEditGen: number
  startAckRev?: string
  liveAckRev?: string
  hasPending: boolean
  hasRetainedDraft: boolean
}): boolean {
  return params.liveEditGen === params.startEditGen
    && params.liveAckRev === params.startAckRev
    && !params.hasPending
    && !params.hasRetainedDraft
}

export function useRunEditor(
  run: WfRun,
  openRun: (id: string, handoff?: CarriedChat, opts?: OpenRunOptions) => void,
  selection: Selection,
  carriedChat?: CarriedChat | null,
  consumePendingAction?: () => void,
  clearCarriedChat?: () => void,
) {
  const data = useStore(s => s.wfData)!
  const setRun = useStore(s => s.setWfRun)
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)

  const subscribe = useCallback((listener: () => void) => subscribeRunCoordinator(run.id, listener), [run.id])
  const getSnapshot = useCallback(() => getRunCoordinator(run.id).version, [run.id])
  const coordVersion = useSyncExternalStore(subscribe, getSnapshot, getSnapshot)

  const coord = getRunCoordinator(run.id)
  const initialTopic = coord.conflict?.local.topic ?? coord.retainedDraft?.topic ?? run.topic
  const [topic, setTopic] = useState(initialTopic)
  const [acting, setActing] = useState(false)
  const [localEditSequence, setLocalEditSequence] = useState(0)
  const localEditSeqRef = useRef(0)
  const refreshSeqRef = useRef(0)
  const dirtyInlineRef = useRef(false)
  const setInlineDirty = useCallback((dirty: boolean) => { dirtyInlineRef.current = dirty }, [])
  useEffect(() => () => { refreshSeqRef.current++ }, [])

  const queue = useRunSaveQueue(run.id)
  const shots = useShotEdits(run.id, queue)

  const running = run.status === 'running'
  const effectiveActing = acting || coord.resolvingConflict

  const bumpLocalEditSeq = useCallback(() => {
    const next = localEditSeqRef.current + 1
    localEditSeqRef.current = next
    setLocalEditSequence(next)
    return next
  }, [])

  // Restore retained local edits if returning to a run or if an external refresh (sidebar click / polling)
  // replaced `wfRun` while autosaves, conflicts, or shot edits are still outstanding.
  useEffect(() => {
    const entry = getRunCoordinator(run.id)
    const current = useStore.getState().wfRun
    if (current?.id !== run.id) return
    if (
      entry.conflict
      && !entry.resolvingConflict
      && (
        (!!current.editor_revision && current.editor_revision !== entry.conflict.remote.editor_revision)
        || (entry.conflict.remote.status === 'running' && current.status !== 'running')
      )
      && (current.topic !== entry.conflict.local.topic || current.workflow !== entry.conflict.local.workflow)
    ) {
      entry.conflict = { ...entry.conflict, remote: normalizeWorkflowRun(current) }
      if (current.editor_revision) entry.acknowledgedRevision = current.editor_revision
      notifyCoordinator(entry)
    }
    const retained = entry.conflict?.local ?? entry.retainedDraft
    if (retained) {
      setTopic(retained.topic)
    }
    const overlaid = applyCoordinatorOverlays(current, entry)
    if (overlaid !== current) {
      setRun(overlaid)
    }
  }, [run, setRun])

  useEffect(() => {
    const entry = getRunCoordinator(run.id)
    if (!running && !entry.conflict && !entry.retainedDraft) {
      setTopic(run.topic)
    }
  }, [run.id, run.topic, running, coordVersion])

  useEffect(() => {
    const entry = getRunCoordinator(run.id)
    if (!queue.hasPending() && !entry.conflict && !entry.retainedDraft) {
      if (run.editor_revision) entry.acknowledgedRevision = run.editor_revision
      entry.baseSnapshot = { topic: run.topic, workflow: run.workflow }
    } else if (!entry.acknowledgedRevision && run.editor_revision) {
      entry.acknowledgedRevision = run.editor_revision
    }
  }, [run.editor_revision, run.id, run.topic, run.workflow, queue])

  const save = useCallback((next: Partial<Pick<WfRun, 'topic' | 'workflow'>>) => {
    const current = useStore.getState().wfRun
    if (current?.id !== run.id) return
    const entry = getRunCoordinator(run.id)
    const retained = entry.conflict?.local ?? entry.retainedDraft
    const baseCurrent: WfRun = retained && (current.topic !== retained.topic || current.workflow !== retained.workflow)
      ? { ...current, topic: retained.topic, workflow: retained.workflow }
      : current
    const merged: WfRun = { ...baseCurrent, ...next }
    if (next.workflow) {
      for (const s of baseCurrent.workflow.steps) {
        if (!merged.workflow.steps.some(step => step.id === s.id)) {
          shots.clearStepEdits(s.id)
          if (entry.pendingAssets?.delete(s.id) && entry.pendingAssets.size === 0) {
            entry.pendingAssets = undefined
          }
        }
      }
    }
    bumpLocalEditSeq()
    const editGen = ++entry.editGeneration

    if (!entry.baseSnapshot && !entry.retainedDraft && !entry.conflict) {
      entry.baseSnapshot = { topic: baseCurrent.topic, workflow: baseCurrent.workflow }
    }
    const nextDraft = { topic: merged.topic, workflow: merged.workflow }
    entry.retainedDraft = nextDraft

    if (entry.conflict) {
      entry.conflict = { ...entry.conflict, local: nextDraft }
      entry.status = 'conflict'
      notifyCoordinator(entry)
      setRun(merged)
      return
    }

    queue.setStatus('pending')
    queue.enqueue('config', createConfigWriter(run.id, nextDraft, editGen))
    setRun(merged)
    queue.schedule()
  }, [bumpLocalEditSeq, queue, run.id, setRun, shots])

  const resolveConflict = useCallback(async (mode: 'rebase' | 'overwrite' | 'discard') => {
    const entry = getRunCoordinator(run.id)
    if (entry.resolvingConflict || !entry.conflict) return

    entry.resolvingConflict = true
    notifyCoordinator(entry)
    let reloadList = false
    let scheduleFollowUp = false
    try {
      await serializeCoordinatorWrite(entry, async () => {
        const activeConflict = entry.conflict
        if (!activeConflict) return
        const startGen = entry.editGeneration

        if (mode === 'discard') {
          const remote = activeConflict.remote
          entry.conflict = null
          entry.retainedDraft = undefined
          entry.pendingAssets?.clear()
          entry.pendingAssets = undefined
          entry.pending.delete('assets')
          entry.editGeneration++
          if (remote.editor_revision) entry.acknowledgedRevision = remote.editor_revision
          entry.baseSnapshot = { topic: remote.topic, workflow: remote.workflow }
          entry.pending.delete('config')
          const overlaid = overlayRetainedShotEdits(remote, entry)
          entry.status = nextSettledStatus(entry)
          notifyCoordinator(entry)
          bumpLocalEditSeq()
          if (useStore.getState().wfRun?.id === run.id) {
            setTopic(overlaid.topic)
            setRun(overlaid)
          }
          return
        }

        let candidate = activeConflict.local
        let idRemap: ReadonlyMap<string, string> | undefined
        if (mode === 'rebase') {
          const pendingAssetStepIds = entry.pendingAssets?.size
            ? new Set([...entry.pendingAssets.entries()].filter(([, list]) => list.length > 0).map(([stepId]) => stepId))
            : undefined
          const rebased = tryRebaseRunEdits(
            activeConflict.base,
            activeConflict.local,
            activeConflict.remote,
            data.step_catalog,
            pendingAssetStepIds,
          )
          if (!rebased.ok) {
            toast(rebased.message, 'err')
            return
          }
          candidate = rebased.draft
          idRemap = rebased.idRemap
        }

        const { run: saved } = await api.wf.update(run.id, {
          topic: candidate.topic,
          workflow: toWorkflowDraftWire(candidate.workflow),
          if_revision: activeConflict.remote.editor_revision || undefined,
        })
        let committedRun = saved
        if (hasEntryPendingAssets(entry)) {
          const assetResult = await flushPendingAssetsForRun(run.id, saved, entry, idRemap)
          committedRun = assetResult.run
          const postAssetBase = { topic: saved.topic, workflow: saved.workflow }
          if (
            assetResult.refreshed
            && !matchesExpectedPostAssetRun(
              postAssetBase,
              committedRun,
              assetResult.uploadedFilenamesByStep,
              assetResult.uploadedCountByStep,
            )
          ) {
            const localDraftBase = entry.retainedDraft ?? postAssetBase
            const localDraft = {
              ...localDraftBase,
              workflow: mergeServerAssetFiles(localDraftBase.workflow, committedRun.workflow),
            }
            entry.retainedDraft = localDraft
            entry.pendingAssets = assetResult.remaining.size > 0 ? assetResult.remaining : undefined
            entry.pending.delete('config')
            if (assetResult.remaining.size === 0) entry.pending.delete('assets')
            if (committedRun.editor_revision) entry.acknowledgedRevision = committedRun.editor_revision
            entry.baseSnapshot = postAssetBase
            entry.conflict = {
              local: localDraft,
              remote: committedRun,
              base: postAssetBase,
            }
            entry.status = 'conflict'
            notifyCoordinator(entry)
            reloadList = true
            throw new ApiError(409, '', 'revision_conflict')
          }
          if (assetResult.remaining.size > 0) {
            if (committedRun.editor_revision) entry.acknowledgedRevision = committedRun.editor_revision
            entry.baseSnapshot = { topic: committedRun.topic, workflow: committedRun.workflow }
            entry.conflict = null
            entry.pendingAssets = assetResult.remaining
            entry.pending.delete('config')
            entry.pending.set('assets', createPendingAssetsWriter(run.id))
            if (entry.editGeneration === startGen) {
              entry.retainedDraft = undefined
              const overlaid = overlayRetainedShotEdits(committedRun, entry)
              entry.status = 'error'
              notifyCoordinator(entry)
              bumpLocalEditSeq()
              if (useStore.getState().wfRun?.id === run.id) {
                setTopic(overlaid.topic)
                setRun(overlaid)
              }
            } else if (entry.retainedDraft) {
              entry.retainedDraft = {
                ...entry.retainedDraft,
                workflow: mergeServerAssetFiles(entry.retainedDraft.workflow, committedRun.workflow),
              }
              entry.pending.set('config', createConfigWriter(run.id, entry.retainedDraft, entry.editGeneration))
              entry.status = 'error'
              notifyCoordinator(entry)
            }
            reloadList = true
            throw assetResult.error
          }
          entry.pendingAssets = undefined
          entry.pending.delete('assets')
        }

        if (committedRun.editor_revision) entry.acknowledgedRevision = committedRun.editor_revision
        entry.baseSnapshot = { topic: committedRun.topic, workflow: committedRun.workflow }
        entry.conflict = null

        if (entry.editGeneration === startGen) {
          entry.retainedDraft = undefined
          entry.pending.delete('config')
          const overlaid = overlayRetainedShotEdits(committedRun, entry)
          entry.status = nextSettledStatus(entry)
          notifyCoordinator(entry)
          bumpLocalEditSeq()
          if (useStore.getState().wfRun?.id === run.id) {
            setTopic(overlaid.topic)
            setRun(overlaid)
          }
          reloadList = true
          if (entry.shotConflicts.size > 0) {
            toast(C.conflict.orphanedRunTitle(entry.shotConflicts.size), 'err')
          } else {
            toast(C.toast.saved, 'ok')
          }
        } else if (entry.retainedDraft) {
          // A newer local edit arrived while this conflict resolution PATCH was in flight;
          // preserve the newer draft (and any newly uploaded asset_files) and queue it against the new revision.
          entry.retainedDraft = {
            ...entry.retainedDraft,
            workflow: mergeServerAssetFiles(entry.retainedDraft.workflow, committedRun.workflow),
          }
          entry.pending.set('config', createConfigWriter(run.id, entry.retainedDraft, entry.editGeneration))
          entry.status = 'pending'
          notifyCoordinator(entry)
          scheduleFollowUp = true
          reloadList = true
        }
      })
    } catch (error) {
      if (error instanceof ApiError && error.code === 'revision_conflict') {
        try {
          const remote = normalizeWorkflowRun((await api.wf.run(run.id)).run)
          if (remote.editor_revision) entry.acknowledgedRevision = remote.editor_revision
          if (entry.conflict) {
            entry.conflict = {
              ...entry.conflict,
              local: entry.retainedDraft ?? entry.conflict.local,
              remote,
            }
            entry.status = 'conflict'
            notifyCoordinator(entry)
          }
        } catch { /* keep existing conflict state */ }
      }
      toast(errorCopy(error instanceof ApiError ? error.code : undefined).text, 'err')
    } finally {
      entry.resolvingConflict = false
      notifyCoordinator(entry)
    }

    if (scheduleFollowUp) {
      scheduleCoordinator(entry)
    } else {
      resumeCoordinatorQueue(entry)
    }
    if (reloadList) {
      await loadWf()
    }
  }, [bumpLocalEditSeq, data.step_catalog, loadWf, run.id, setRun, toast])

  const updateWorkflow = useCallback((updater: WorkflowUpdate) => {
    const current = useStore.getState().wfRun
    if (current?.id !== run.id) return
    const entry = getRunCoordinator(run.id)
    const currentWorkflow = entry.conflict?.local.workflow ?? entry.retainedDraft?.workflow ?? current.workflow
    const nextWorkflow = updater(currentWorkflow)
    if (nextWorkflow === currentWorkflow) return
    save({ workflow: nextWorkflow })
  }, [run.id, save])

  const updateStep = useCallback((id: string, updater: StepUpdate) => {
    updateWorkflow(wf => {
      let changed = false
      const steps = wf.steps.map(step => {
        if (step.id !== id) return step
        const next = updater(step)
        if (next !== step) changed = true
        return next
      })
      return changed ? { ...wf, steps } : wf
    })
  }, [updateWorkflow])

  const updateTopic = useCallback((value: string) => {
    setTopic(value)
    save({ topic: value })
  }, [save])

  const updateDescription = useCallback((description: string, meta?: DescriptionEditMeta) => {
    const current = useStore.getState().wfRun
    if (current?.id !== run.id) return
    const entry = getRunCoordinator(run.id)
    if (
      meta?.baseDescription !== undefined
      && !entry.conflict
      && !entry.retainedDraft
      && normalizeWorkflowDef(current.workflow).description.trim() !== meta.baseDescription.trim()
    ) {
      const baseWf = { ...normalizeWorkflowDef(current.workflow), description: meta.baseDescription }
      const localDraft = { topic: current.topic, workflow: { ...normalizeWorkflowDef(current.workflow), description } }
      bumpLocalEditSeq()
      entry.editGeneration++
      entry.baseSnapshot = { topic: current.topic, workflow: baseWf }
      entry.retainedDraft = localDraft
      entry.conflict = { local: localDraft, remote: normalizeWorkflowRun(current), base: entry.baseSnapshot }
      entry.status = 'conflict'
      notifyCoordinator(entry)
      setRun({ ...current, workflow: localDraft.workflow })
      return
    }
    updateWorkflow(prev => ({ ...normalizeWorkflowDef(prev), description }))
  }, [bumpLocalEditSeq, run.id, setRun, updateWorkflow])

  const act: RunAction = useCallback(async (fn, msg) => {
    setActing(true)
    try {
      if (!running && !(await queue.flush())) return
      const r = await fn()
      const entry = getRunCoordinator(run.id)
      if (r.run.editor_revision) entry.acknowledgedRevision = r.run.editor_revision
      entry.baseSnapshot = { topic: r.run.topic, workflow: r.run.workflow }
      if (useStore.getState().wfRun?.id === run.id) setRun(r.run)
      await loadWf()
      if (msg) toast(msg, 'ok')
    } catch (e) {
      toast(e instanceof Error ? e.message : '操作失败', 'err')
    } finally {
      setActing(false)
    }
  }, [loadWf, queue, run.id, running, setRun, toast])

  const remove = useCallback((id: string) => {
    updateWorkflow(wf => removeNode(wf, id, data.step_catalog))
    if (selection.selected === id) selection.select('')
  }, [data.step_catalog, selection, updateWorkflow])

  const addStep = useCallback((type: WfStep['type']) => {
    const catalogItem = data.step_catalog.find(c => c.type === type)
    if (!catalogItem) return
    let createdId = ''
    updateWorkflow(wf => {
      const step = newNode(catalogItem, wf.steps)
      createdId = step.id
      return { ...wf, steps: [...wf.steps, step] }
    })
    if (createdId) selection.select(createdId)
  }, [data.step_catalog, selection, updateWorkflow])

  const moveStep = useCallback((idx: number, delta: number) => {
    updateWorkflow(wf => {
      const j = idx + delta
      if (j < 0 || j >= wf.steps.length) return wf
      const next = [...wf.steps]
      ;[next[idx], next[j]] = [next[j], next[idx]]
      return { ...wf, steps: next }
    })
  }, [updateWorkflow])

  const applyAgent: AgentBinding['apply'] = useCallback(async (next, revision, meta) => {
    setActing(true)
    try {
      const entry = getRunCoordinator(run.id)
      const force = !!meta?.forceOverwrite
      if (!force && (entry.conflict || queue.hasPending() || dirtyInlineRef.current || (revision && entry.acknowledgedRevision && revision !== entry.acknowledgedRevision))) {
        throw new ApiError(409, '', 'revision_conflict')
      }
      const saved = normalizeWorkflowRun((await api.wf.update(run.id, {
        topic: next.topic,
        workflow: toWorkflowDraftWire(next.workflow),
        if_revision: (force ? entry.acknowledgedRevision : (revision ?? entry.acknowledgedRevision)) ?? undefined,
      })).run)
      if (saved.editor_revision) entry.acknowledgedRevision = saved.editor_revision
      entry.baseSnapshot = { topic: saved.topic, workflow: saved.workflow }
      entry.retainedDraft = undefined
      entry.conflict = null
      entry.pending.delete('config')
      const overlaid = overlayRetainedShotEdits(saved, entry)
      entry.status = nextSettledStatus(entry)
      notifyCoordinator(entry)
      resumeCoordinatorQueue(entry)
      const committedEditor = { topic: saved.topic, workflow: saved.workflow }
      if (useStore.getState().wfRun?.id === run.id) { setTopic(saved.topic); setRun(overlaid) }
      await loadWf()
      return {
        editor: committedEditor,
        token: { editorRevision: saved.editor_revision, localEditSequence: localEditSeqRef.current, fingerprint: snapshotFingerprint(committedEditor) },
      }
    } finally {
      setActing(false)
    }
  }, [loadWf, queue, run.id, setRun])

  const refreshAgent = useCallback(async () => {
    const entry = getRunCoordinator(run.id)
    if (!entry.conflict && (queue.hasPending() || entry.retainedDraft)) return
    const reqSeq = ++refreshSeqRef.current
    const startEditGen = entry.editGeneration
    const startAckRev = entry.acknowledgedRevision
    const saved = normalizeWorkflowRun((await api.wf.run(run.id)).run)
    const liveEntry = getRunCoordinator(run.id)
    if (reqSeq !== refreshSeqRef.current || liveEntry !== entry || useStore.getState().wfRun?.id !== run.id) return
    if (entry.conflict) {
      const r = entry.conflict.remote
      if (!entry.resolvingConflict && (saved.editor_revision !== r.editor_revision || saved.status !== r.status || saved.updated_at !== r.updated_at)) {
        entry.conflict = { ...entry.conflict, remote: saved }
        if (saved.editor_revision) entry.acknowledgedRevision = saved.editor_revision
        notifyCoordinator(entry)
      }
      return
    }
    if (canCommitAgentRefresh({
      startEditGen,
      liveEditGen: entry.editGeneration,
      startAckRev,
      liveAckRev: entry.acknowledgedRevision,
      hasPending: queue.hasPending(),
      hasRetainedDraft: !!entry.retainedDraft,
    })) {
      if (saved.editor_revision) entry.acknowledgedRevision = saved.editor_revision
      entry.baseSnapshot = { topic: saved.topic, workflow: saved.workflow }
      setTopic(saved.topic)
      setRun(overlayRetainedShotEdits(saved, entry))
      return { topic: saved.topic, workflow: saved.workflow }
    }
  }, [queue, run.id, setRun])

  const runAgent: AgentBinding['run'] = useCallback(action => {
    void act(() => {
      const rev = getRunCoordinator(run.id).acknowledgedRevision || undefined
      if (action.step_id) return api.wf.retry(run.id, action.step_id, action.single_step, rev)
      if (run.status === 'paused') return api.wf.resume(run.id, rev)
      return api.wf.start(run.id, undefined, false, rev)
    })
  }, [act, run.id, run.status])

  const getRevision = useCallback(() => getRunCoordinator(run.id).acknowledgedRevision || undefined, [run.id])
  const getEditorToken = useCallback(() => {
    const current = useStore.getState().wfRun
    const editor = current?.id === run.id
      ? { topic: current.topic, workflow: current.workflow }
      : { topic, workflow: run.workflow }
    return {
      editorRevision: getRunCoordinator(run.id).acknowledgedRevision ?? run.editor_revision,
      localEditSequence: localEditSeqRef.current,
      fingerprint: snapshotFingerprint(editor),
    }
  }, [run.editor_revision, run.id, run.workflow, topic])

  const currentRevision = coord.acknowledgedRevision ?? run.editor_revision
  const orphanedShotConflicts = useMemo(() => {
    void coordVersion
    return findOrphanedShotConflicts(run, getRunCoordinator(run.id).shotConflicts.values())
  }, [coordVersion, run])

  const agentBinding: AgentBinding = {
    editor: { workflow: run.workflow, topic },
    editorRevision: currentRevision,
    localEditSequence,
    runId: run.id,
    status: run.status,
    locked: effectiveActing,
    beforeSend: queue.flush,
    apply: applyAgent,
    refresh: refreshAgent,
    getRevision,
    getEditorToken,
    openRun,
    carriedChat,
    clearCarriedChat,
    consumePendingAction,
    hasDirtyInlineEdit: () => dirtyInlineRef.current,
    run: runAgent,
    onShotUpdate: shots.receiveOutput,
  }

  const outputEditor: OutputEditor = {
    change: shots.editOutput,
    flush: queue.flush,
    receive: shots.receiveOutput,
    flashes: shots.flashes,
    clearFlash: shots.clearFlash,
    selectShot: selection.selectShot,
    conflicts: shots.conflicts,
    resolveConflict: shots.resolveConflict,
    dismissOrphanedConflicts: shots.dismissOrphanedConflicts,
  }

  return {
    data,
    topic,
    updateTopic,
    updateDescription,
    setInlineDirty,
    acting: effectiveActing,
    running,
    queue,
    conflict: coord.conflict,
    orphanedShotConflicts,
    dismissOrphanedShotConflicts: shots.dismissOrphanedConflicts,
    resolveConflict,
    act,
    updateWorkflow,
    updateStep,
    remove,
    addStep,
    moveStep,
    agentBinding,
    outputEditor,
    getRevision,
  }
}
