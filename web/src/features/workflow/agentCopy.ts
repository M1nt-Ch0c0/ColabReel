// 助手、节点图、提案、操作卡的全部用户可见中文文案。
// 规则见 docs/harness/ui-motion-spec.md。组件里不得再写死中文字符串，也不得渲染服务端回退文案。
// 本文件只含常量、类型和纯格式化函数，不依赖任何业务模块。

/* ── 基础类型 ── */

export type StepTypeKey =
  | 'asset_input' | 'llm_script' | 'web_asset_fetch' | 'image_gen' | 'h3_prompt' | 'video_gen' | 'video_stitch'

export type ProposalField = 'keyframe_prompt' | 'video_prompt' | 'prompt'

export type ProposalState = 'writing' | 'pending' | 'applying' | 'applied' | 'undoing' | 'undone' | 'rejected' | 'expired'

export type OperationState =
  | 'awaiting_approval' | 'queued' | 'running' | 'partial' | 'done' | 'failed' | 'canceled' | 'unknown'

export type OperationKind = 'image' | 'video'

export interface Suggestion {
  /** 列表里显示的短句 */
  readonly label: string
  /** 点击后填入输入框的完整指令 */
  readonly prompt: string
}

/* ── 格式化工具 ── */

const DIGIT_START = /^[0-9]/

/** 拼接中文与数字开头的片段时补一个空格，与现有界面「3 个镜头」的排版一致。 */
function glue(head: string, tail: string): string {
  return DIGIT_START.test(tail) ? `${head} ${tail}` : head + tail
}

/** 匹配回复中的作品编号（#0042）或镜号（第 3 镜），供渲染可点击的舞台引用芯片。 */
export const STAGE_REF_PATTERN = /(?:(?<![A-Za-z0-9_])#(\d{3,6})(?![A-Za-z0-9_])|第\s*(\d{1,3})\s*镜)/g

/** 「第 3 镜」 */
export function shotLabel(n: number): string {
  return `第 ${n} 镜`
}

/** 最多列出 3 个镜号：「第 3、5 镜」；更多时只给数量：「7 镜」。 */
export function shotList(nums: readonly number[]): string {
  if (nums.length === 0) return ''
  if (nums.length <= 3) return `第 ${nums.join('、')} 镜`
  return `${nums.length} 镜`
}

/** 「约 25.8 秒」「约 1 分 05 秒」 */
export function approxDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return ''
  if (seconds < 60) return `约 ${Number(seconds.toFixed(1))} 秒`
  const total = Math.round(seconds)
  const m = Math.floor(total / 60)
  const s = String(total % 60).padStart(2, '0')
  return `约 ${m} 分 ${s} 秒`
}

export function sizeLabel(width: number, height: number): string {
  return `${width} × ${height}`
}

export function framesLabel(frames: number): string {
  return `${frames} 帧`
}

export function progressLabel(done: number, total: number): string {
  return `${done}/${total}`
}

/* ── 结构化错误码（与 draw_studio/api/error_models.py & harness_errors.py 对应） ── */

export const HARNESS_ERROR_CODES = [
  'invalid_argument',
  'unauthorized',
  'forbidden',
  'not_found',
  'method_not_allowed',
  'state_conflict',
  'gone',
  'payload_too_large',
  'range_not_satisfiable',
  'rate_limited',
  'revision_conflict',
  'shot_conflict',
  'busy',
  'running_locked',
  'draft_already_saved',
  'model_unconfigured',
  'model_error',
  'upstream_error',
  'service_unavailable',
  'host_disconnected',
  'session_busy',
  'session_archived',
  'session_blocked',
  'turn_blocked',
  'question_expired',
  'turn_stopped',
  'turn_timeout',
  'plugin_unavailable',
  'approval_required',
  'queue_full',
  'colab_unauthed',
  'media_invalid',
  'tool_limit_reached',
  'internal_error',
] as const

export type HarnessErrorCode = (typeof HARNESS_ERROR_CODES)[number]

export type ErrorAction =
  | 'retry' | 'regenerate' | 'edit' | 'switchModel'
  | 'openModelSettings' | 'openHostSettings' | 'openCompute' | 'openRun' | 'newSession'

export interface ErrorCopy {
  readonly text: string
  readonly action?: ErrorAction
}

export const HARNESS_ERROR_COPY: Readonly<Record<HarnessErrorCode, ErrorCopy>> = {
  invalid_argument: { text: '参数有误', action: 'edit' },
  unauthorized: { text: '登录状态已失效，重新登录后再试' },
  forbidden: { text: '没有这项操作的权限' },
  not_found: { text: '内容已不存在' },
  method_not_allowed: { text: '不支持这项操作' },
  state_conflict: { text: '当前状态已变化，刷新后再试', action: 'retry' },
  gone: { text: '这项功能已下线' },
  payload_too_large: { text: '内容超过大小限制', action: 'edit' },
  range_not_satisfiable: { text: '请求范围无效' },
  rate_limited: { text: '操作太频繁，稍后再试', action: 'retry' },
  revision_conflict: { text: '原内容已变', action: 'regenerate' },
  shot_conflict: { text: '镜头已被改动', action: 'regenerate' },
  busy: { text: '助手正忙，稍后再试', action: 'retry' },
  running_locked: { text: '工作流正在运行，停下后再改' },
  draft_already_saved: { text: '草稿已存为运行记录', action: 'openRun' },
  model_unconfigured: { text: '还没选对话模型', action: 'openModelSettings' },
  model_error: { text: '模型这次没有回应', action: 'retry' },
  upstream_error: { text: '上游服务暂时异常，稍后再试', action: 'retry' },
  service_unavailable: { text: '服务暂时不可用，稍后再试', action: 'retry' },
  host_disconnected: { text: '助手端没连上', action: 'openHostSettings' },
  session_busy: { text: '这段对话还在回复', action: 'retry' },
  session_archived: { text: '这段对话已在助手端归档，可取消归档或新建对话', action: 'newSession' },
  session_blocked: { text: '助手端已暂停这段对话，查看会话状态后重试' },
  turn_blocked: { text: '助手端阻止了这轮对话' },
  question_expired: { text: '这个问题已结束，查看最新回复' },
  turn_stopped: { text: '已停止' },
  turn_timeout: { text: '响应超时', action: 'retry' },
  plugin_unavailable: { text: '助手端暂不支持这项能力，更新或检查连接后再试', action: 'openHostSettings' },
  approval_required: { text: '等你确认后再执行' },
  queue_full: { text: '队列已满，稍后再提交' },
  colab_unauthed: { text: '还没连接算力', action: 'openCompute' },
  media_invalid: { text: '素材不可用' },
  tool_limit_reached: { text: '一次做不完，分几次说', action: 'edit' },
  internal_error: { text: '出了点问题，再试一次', action: 'retry' },
}

const ERROR_REASON_COPY: Readonly<Record<string, ErrorCopy>> = {
  session_archived: HARNESS_ERROR_COPY.session_archived,
  session_blocked: HARNESS_ERROR_COPY.session_blocked,
  turn_blocked: HARNESS_ERROR_COPY.turn_blocked,
  question_expired: HARNESS_ERROR_COPY.question_expired,
  mid_turn_disconnect: { text: '回复中途连接中断', action: 'openHostSettings' },
  mid_turn_reconnected: { text: '回复中途连接中断，助手端已恢复', action: 'retry' },
  host_reconnected: { text: '助手端已恢复连接', action: 'retry' },
  conversation_scope_mismatch: { text: '当前对话不属于这个工作区', action: 'newSession' },
  chat_images_unsupported: { text: '助手端暂不支持发送聊天参考图，更新后再试', action: 'openHostSettings' },
}

export const ERROR_ACTION_LABELS: Readonly<Record<ErrorAction, string>> = {
  retry: '重试',
  regenerate: '重新生成',
  edit: '重新编辑',
  switchModel: '换模型',
  openModelSettings: '去设置',
  openHostSettings: '去设置',
  openCompute: '去连接',
  openRun: '打开记录',
  newSession: '新建对话',
}

export function isHarnessErrorCode(value: unknown): value is HarnessErrorCode {
  return typeof value === 'string' && (HARNESS_ERROR_CODES as readonly string[]).includes(value)
}

/**
 * 按错误码或结构化原因取文案。未知错误码一律落到 internal_error，不回显服务端原文。
 * 第二参数可传入冲突镜号数组（shot_conflict）或结构化 reason 字符串。
 */
export function errorCopy(code: unknown, detail?: readonly number[] | string): ErrorCopy {
  if (typeof detail === 'string' && Object.hasOwn(ERROR_REASON_COPY, detail)) {
    return ERROR_REASON_COPY[detail]
  }
  const key: HarnessErrorCode = isHarnessErrorCode(code) ? code : 'internal_error'
  const base = HARNESS_ERROR_COPY[key]
  if (key === 'shot_conflict' && Array.isArray(detail) && detail.length > 0) {
    return { ...base, text: `${shotList(detail)}已被改动` }
  }
  return base
}

/* ── 工具徽章（26 个静态创作工具 + 技能） ── */

export const STATIC_TOOLS = [
  'studio_read_context',
  'studio_get_catalog',
  'studio_list_templates',
  'studio_manage_template',
  'studio_list_runs',
  'studio_create_draft',
  'studio_read_workflow',
  'studio_list_nodes',
  'studio_edit_workflow',
  'studio_validate_workflow',
  'studio_manage_run_assets',
  'studio_read_shots',
  'studio_rewrite_prompt',
  'studio_apply_shot_edits',
  'studio_undo_change',
  'studio_request_run',
  'studio_run_status',
  'studio_find_assets',
  'studio_inspect_asset',
  'studio_edit_media',
  'studio_prepare_mask',
  'studio_references',
  'studio_library_actions',
  'studio_presets',
  'studio_generation',
  'studio_jobs',
] as const

export type StaticToolName = (typeof STATIC_TOOLS)[number]

export const SKILL_TOOLS = ['skill'] as const

export type SkillToolName = (typeof SKILL_TOOLS)[number]

export type ToolName = StaticToolName | SkillToolName

/** 工具徽章默认标签，2–6 字动词短语。 */
export const TOOL_LABELS: Readonly<Record<ToolName, string>> = {
  studio_read_context: '查看工作台',
  studio_get_catalog: '查看模型参数',
  studio_list_templates: '浏览模板',
  studio_manage_template: '整理模板',
  studio_list_runs: '查看运行记录',
  studio_create_draft: '新建草稿',
  studio_read_workflow: '读取工作流',
  studio_list_nodes: '查看节点',
  studio_edit_workflow: '修改工作流',
  studio_validate_workflow: '检查工作流',
  studio_manage_run_assets: '整理素材',
  studio_read_shots: '读取分镜',
  studio_rewrite_prompt: '改写提示词',
  studio_apply_shot_edits: '应用修改',
  studio_undo_change: '撤销修改',
  studio_request_run: '准备运行',
  studio_run_status: '查看进度',
  studio_find_assets: '查找作品',
  studio_inspect_asset: '查看作品信息',
  studio_edit_media: '编辑素材',
  studio_prepare_mask: '准备选区',
  studio_references: '调整参考图',
  studio_library_actions: '整理作品',
  studio_presets: '管理预设',
  studio_generation: '准备生成',
  studio_jobs: '查看任务',
  skill: '读取技能',
}

/** 带 op 的工具按 op 显示更具体的标签；缺省回落到 TOOL_LABELS。 */
export const TOOL_OP_LABELS = {
  studio_manage_template: { save: '保存模板', delete: '删除模板' },
  studio_manage_run_assets: { list: '查看素材', bind_rounds: '绑定素材', remove: '移除素材', adopt: '采用作品', clear_adoption: '取消采用', accept_review: '采用现有分镜' },
  studio_run_status: { watch: '查看进度', cancel: '停止运行' },
  studio_edit_media: { crop: '裁剪图片', extract_frame: '截取画面', clip_video: '剪辑片段' },
  studio_references: { read: '查看参考图', use_round: '设为参考', remove: '移除参考', clear: '清空参考' },
  studio_library_actions: { star: '收藏作品', trash: '移到回收站', list_trash: '查看回收站', restore: '恢复作品' },
  studio_presets: { list: '查看预设', save: '保存预设', delete: '删除预设', parse_comfy_link: '解析模型链接' },
  studio_generation: { edit_composer: '调整参数', prepare: '检查参数', submit_image: '提交生图', submit_video: '提交视频' },
  studio_jobs: { list: '查看队列', read: '查看任务', cancel: '取消任务', retry: '重试任务', watch: '等待任务' },
} as const satisfies { readonly [K in ToolName]?: Readonly<Record<string, string>> }

const OP_LABEL_INDEX: Readonly<Record<string, Readonly<Record<string, string>> | undefined>> = TOOL_OP_LABELS

/** 未登记的扩展工具 */
export const UNKNOWN_TOOL_LABEL = '使用扩展'

export function isToolName(value: string): value is ToolName {
  return Object.hasOwn(TOOL_LABELS, value)
}

/** 徽章标签：优先 op 级标签，其次工具标签，第三方扩展工具直接显示工具名。 */
export function toolLabel(name: string, op?: string): string {
  if (name === 'ask_user_question') return '询问你'
  const byOp = op ? OP_LABEL_INDEX[name]?.[op] : undefined
  if (byOp) return byOp
  if (isToolName(name)) return TOOL_LABELS[name]
  return name.trim() ? name.trim().slice(0, 28) : UNKNOWN_TOOL_LABEL
}

/* ── 界面文案 ── */

export const PROPOSAL_FIELD_LABELS: Readonly<Record<ProposalField, string>> = {
  keyframe_prompt: '关键帧提示词',
  video_prompt: '视频提示词',
  prompt: '提示词',
}

export const AGENT_COPY = {
  board: {
    title: '节点画布',
    create: '新建工作流',
    begin: '选择模板，检查每一步需要的素材和参数，再运行或保存为草稿。',
    blank: '空白工作流',
    withAgent: '用助手创建工作流',
    openAgent: '打开助手',
    closeAgent: '收起助手',
    description: '工作流简介',
    descriptionHint: '简要说明工作流用途或步骤，留空则隐藏',
    addDescription: '添加简介',
    editDescription: '编辑简介',
    clearDescription: '清空简介',
    topic: '创作主题',
    topicHint: '描述场景与镜头，例如用三个镜头拍下雨夜的霓虹街道',
    noRuns: '保存草稿或开始运行后，可在这里继续编辑。',
    overview: '定位节点',
    details: '步骤与产出',
    navigate: (name: string) => `在画布上定位「${name}」`,
    add: '添加节点',
    empty: '添加第一个节点',
    emptyBody: '点击上方工具，或拖到画布上。',
    checkpoints: (count: number) => `${count} 处暂停`,
    inspectResult: '查看产出',
    inspectStaleResult: '查看旧产出（待重跑）',
    resumeRun: '继续运行',
    resumeStep: '继续未完成镜头',
    resumeFromHere: '从这里续跑后续',
    restartStep: '重新生成全部',
    pendingJob: (id: string) => `待核对的任务编号 ${id}`,
    verifyJob: '重新核对结果',
    unknownJobTitle: '确认重新生成这个步骤？',
    unknownJobBody: '上次任务可能已经完成。请先核对队列和作品库。重新生成会清除本步骤的断点，所有镜头都会再次使用算力。',
    shotCount: (n: number) => `${n} 镜`,
    review: '检查步骤与产出',
    reviewStep: (name: string): string => `去审核：${name}`,
    back: '返回画布',
    canvas: '节点画布',
    variables: '变量',
    zoomIn: '放大',
    zoomOut: '缩小',
    zoomReset: '恢复 100%',
    zoomFit: '适应画布',
    zoomValue: (scale: number) => `${Math.round(scale * 100)}%`,
    selectNode: (name: string) => `选择节点 ${name}`,
    deleteSelected: '删除选中节点',
    keepOneNode: '已保存的工作流至少保留一个节点',
    runNode: '运行节点',
    runSingleStep: '只跑这一步',
    nodeOff: '已停用',
    gpuUnavailable: '算力不可用',
    sourceOrderHint: {
      refs: '按选中顺序传入',
      clips: '按选中顺序拼接',
    },
    sourceOrder: (n: number) => `顺序 ${n}`,
    sourceCount: (n: number, unit: 'image' | 'video') => (unit === 'video' ? `${n} 段` : `${n} 张`),
    sourceSelectedAria: (name: string, order: number, count?: string) =>
      `${name}，已选为第 ${order} 顺位${count ? `，${count}` : ''}，点击取消`,
    sourceUnselectedAria: (name: string, nextOrder: number, count?: string) =>
      `${name}${count ? `，${count}` : ''}，点击添加为第 ${nextOrder} 顺位`,
    nodeDetail: {
      scenes: (n: number) => `${n} 个镜头`,
      size: sizeLabel,
    },
    nodeTypes: {
      asset_input: '素材',
      llm_script: '分镜',
      web_asset_fetch: '找图',
      image_gen: '关键帧',
      h3_prompt: '提示词',
      video_gen: '视频',
      video_stitch: '剪辑',
    } satisfies Readonly<Record<StepTypeKey, string>>,
    hint: '拖动标题移动节点，拖动或依次点击两个端口连线。',
    emptyHint: '也可以打开助手，根据创作主题编排步骤。',
    library: '模板与运行记录',
    resizeLibrary: '调整工作流侧边栏宽度',
    saveDraft: '保存草稿',
    editNode: '步骤详情',
    askAgent: '问助手',
    refs: '参考图',
    allAssets: '全部素材',
    refAlt: (stepName: string) => `${stepName} 的参考图`,
  },

  vars: {
    title: '变量',
    empty: '添加变量，可在多个节点中复用同一设置。',
    add: '添加变量',
    edit: (name: string) => `编辑 ${name}`,
    remove: (name: string) => `删除 ${name}`,
    copyRef: (name: string) => `复制 ${name} 的引用`,
    nameLabel: '变量名',
    typeLabel: '类型',
    valueLabel: '值',
    namePlaceholder: '名称，如 style',
    valuePlaceholder: '值',
    types: { string: '文本', number: '数字', boolean: '开关' },
    booleanValues: { true: '开', false: '关' },
    save: '保存',
    cancel: '取消',
    errors: {
      name: '以字母或下划线开头，只含字母、数字和下划线',
      taken: '已有同名变量',
      tooMany: '最多 32 个变量',
      reserved: '有步骤占用了 vars 这个名字，先给它改名',
      number: '输入数字',
    },
  },

  agent: {
    launcher: '助手',
    launcherBusy: '助手正在处理',
    launcherUnread: '助手有新回复',
    topbar: {
      connected: '助手端已连',
      connect: '连接助手端',
      connectTitle: '在设置中连接本机助手端',
      open: '打开创作助手',
      close: '收起创作助手',
    },
    title: '助手',
    moveAside: '移到另一侧',
    moveUp: '移到上方',
    moveDown: '移到下方',
    collapse: '收起',
    resizeWidth: '调整助手面板宽度',
    tabs: { aria: '助手视图', chat: '对话', settings: '设置' },
    context: {
      aria: '当前对象',
      clear: '改为整个工作流',
      shot: shotLabel,
      targetPrefix: '目标：',
      goToTarget: '前往',
      rebindCurrent: '改绑当前页',
      bindCurrent: '绑定当前页',
      restoreDraft: '恢复草稿到画布',
      detached: '原目标已移除',
      unboundHint: '未绑定工作目标',
      rebinding: '切换中…',
      rebound: (name: string) => `已绑定到「${name}」`,
      rebindBusy: '这段对话正在回复，等完成后再改绑',
      rebindOffline: '助手端未连接，连上后再改绑当前页',
      mismatchAction: '请先前往对应页面再应用这项修改',
      draftTarget: '工作流草稿',
      unboundTarget: '未绑定',
    },
    workspace: {
      image: '生图',
      video: '视频',
    },
    empty: {
      workflow: '规划或调整工作流',
      step: '调整当前步骤',
      image: '调整画面与提示词',
      video: '调整视频与运镜',
    },
    suggestions: {
      workflow: [
        { label: '检查缺少的输入', prompt: '检查工作流里缺少哪些上游输入' },
        { label: '添加风格变量', prompt: '添加文本变量 style，值为胶片质感，并在分镜指令里引用它' },
        { label: '编排三镜头短片', prompt: '搭一条三镜头短片流程：分镜、关键帧、视频、剪辑' },
      ] satisfies readonly Suggestion[],
      image: [
        { label: '润色提示词', prompt: '润色当前提示词，补全构图和光影细节' },
        { label: '调整画幅尺寸', prompt: '把当前画幅改成 16:9 横图' },
        { label: '挑一张参考图', prompt: '从作品库里找最近的图片作为参考' },
      ] satisfies readonly Suggestion[],
      video: [
        { label: '润色视频提示词', prompt: '润色当前视频提示词，补全运镜和声音细节' },
        { label: '调整视频帧数', prompt: '把当前视频改成约 7 秒的帧数' },
        { label: '查看参考素材', prompt: '查看当前参考图和参考视频设置' },
      ] satisfies readonly Suggestion[],
      step: { label: '检查这一步的输入', prompt: '检查这个节点的输入和参数' } satisfies Suggestion,
      sceneCount: (n: number): Suggestion => ({ label: `改成 ${n} 个镜头`, prompt: `把这个分镜改成 ${n} 个镜头` }),
      polish: { label: '逐镜润色提示词', prompt: '逐镜润色这一步的提示词，保持人物和场景一致' } satisfies Suggestion,
    },
    writingGuide: '写作要求',
    writingGuideRefs: (n: number) => `${n} 张参考图`,
    composer: {
      aria: '给助手的话',
      placeholder: '描述想法，粘贴图片或输入 / 查看命令',
      placeholderStep: '描述这一步的修改，输入 / 查看命令',
      placeholderOffline: '连接助手端后即可发送消息',
      send: '发送',
      stop: '停止',
      imagePrompt: '看一下这些图片。',
      imageName: '粘贴的图片',
      imageLoading: '正在读取图片',
      imageFailed: '图片读取失败，移除后重新粘贴',
      imageFormat: '支持静态 PNG、JPEG 和 WebP 图片',
      imageSize: '每张图片最多 4 MB，每条消息合计最多 8 MB',
      imagePixels: '图片超过 1600 万像素，缩小后再粘贴',
      imageCount: '每条消息最多附 4 张图片',
      imageCommand: '把图片随普通消息发送',
      imageRemove: (name: string) => `移除 ${name}`,
      imagePreview: (name: string) => `预览 ${name}`,
    },
    session: {
      open: '最近会话',
      new: '新对话',
      title: '最近会话',
      back: '返回对话',
      backToSettings: '返回设置',
      here: '这里',
      all: '全部',
      search: '搜索会话标题或内容',
      untitled: '新对话',
      untitledWorkflow: '未命名工作流',
      current: '当前',
      running: '回复中',
      empty: '还没有对话记录',
      loadFailed: '会话列表加载失败',
      retry: '重试',
      groups: { today: '今天', yesterday: '昨天', week: '近 7 天', older: '更早' },
      workspace: { workflow: '工作流', image: '生图', video: '视频' },
      count: (n: number) => `${n} 条`,
      generating: '生成中',
      removeAria: (t: string) => `删除「${t}」`,
      removeAsk: '删除这段对话？删除后无法恢复。',
      remove: '删除',
      cancel: '取消',
      removeFailed: '删除失败，再试一次',
      removeBusy: '助手正在回复',
    },
    pending: {
      ask: '停止当前回复？',
      wait: '继续等待',
      confirm: { clear: '停止并清空', delete: '停止并删除' },
    },
    clear: { ask: '清空这段对话？清空后无法恢复。', confirm: '清空', cancel: '取消' },
    host: {
      loading: '检测中',
      offline: '未连接',
      noModel: '未选模型',
      desktop: '桌面端',
      web: '网页端',
      neutral: '助手端',
      aria: {
        ready: (p: string) => `助手端已连接，${p}`,
        offline: '助手端未连接，去设置',
        noModel: '还没选对话模型',
        loading: '正在检测助手端连接',
      },
      guideTitle: '连接创作助手',
      guideBody: '打开已配对的桌面端或网页端。首次使用在设置中完成配对。',
      guideSettings: '去设置',
      guideRetry: '重新检测',
      waiting: '正在等待连接',
      offlineBar: '助手端已断开',
      offlineAction: '去设置',
      openWeb: '打开网页端',
    },
    model: {
      aria: (m: string) => `对话模型：${m}，点击切换`,
      listAria: '选择对话模型',
      search: '搜模型',
      empty: '没有匹配的模型',
      switched: (m: string) => `已换成 ${m}`,
      more: '去设置添加模型',
    },
    slash: {
      open: '命令',
      aria: '命令',
      count: (n: number) => `${n} 个命令`,
      empty: '没有匹配的命令，回车直接发送',
      foot: { move: '选择', complete: '补全', run: '执行', close: '关闭' },
      groups: { recent: '最近用过', app: '快捷', host: '助手端命令', skill: '技能', plugin: '扩展' },
      disabled: {
        busy: '正在回复',
        idle: '没有在回复',
        offline: '先连上助手端',
        locked: '工作流运行中',
        empty: '对话是空的',
      },
    },
    note: {
      helpTitle: '命令和快捷键',
      close: '关闭',
      shortcutLine: 'Tab 补全 · Enter 执行或发送 · Esc 关闭',
    },
    origin: {
      goal: '目标续跑',
      host: '助手端同步',
    },
    status: {
      working: '处理中',
      waiting: '等待你回答',
      waitingHost: '等待宿主机本地确认',
      stopping: '正在停止',
      stopped: '已停止',
      jumpLatest: '回到最新',
      historyAria: '对话记录',
    },
    thinking: {
      working: '思考中',
      done: '思考过程',
      expand: '展开思考过程',
      collapse: '收起思考过程',
    },
    plan: {
      title: '执行计划',
      progress: progressLabel,
      status: {
        pending: '待处理',
        in_progress: '进行中',
        completed: '已完成',
      },
    },
    hostApproval: {
      waiting: '等待宿主机本地确认',
      resolved: '宿主机已确认',
      waitingHint: '请在已配对的本机助手端界面确认后继续',
      capsule: '待本机确认',
    },
    markdown: {
      copyCode: '复制代码',
      copiedCode: '已复制',
      codeFallback: '代码',
      stageNode: (name: string) => `节点：${name}`,
      stageShot: (n: number) => shotLabel(n),
      stageRound: (id: string) => `作品 #${id}`,
      stageAsset: (name: string) => `素材：${name}`,
      openStageRef: '定位查看',
    },
    tools: {
      failedAria: (label: string) => `${label}失败`,
      more: (n: number) => `+${n}`,
      repeat: (n: number) => `×${n}`,
      expand: '查看详情',
      collapse: '收起详情',
      running: '执行中',
    },
    question: {
      aria: '回答助手的问题',
      custom: '文字回答',
      customHint: '可选择选项，也可直接输入',
      multiple: '可多选',
      submit: '提交回答',
      submitting: '提交中',
      skip: '跳过问题',
      skipped: '已跳过',
      answered: '已回答',
      closed: '问题已结束',
      blankHint: '留空的问题将跳过',
    },
    applied: {
      workflow: '已更新工作流',
      sceneCount: (from: number, to: number) => `镜头数 ${from} → ${to}`,
      shots: (nums: readonly number[]) => glue('已更新', shotList(nums)),
    },
    run: {
      start: '运行',
      resume: '继续运行',
      step: (stepName: string) => `运行「${stepName}」`,
      from: (stepName: string) => `从「${stepName}」开始运行`,
    },
    stale: {
      text: '工作流已更新，建议尚未应用',
      resend: '重新发送',
      dismiss: '不用了',
    },
    unsaved: '修改尚未保存，先保存再重试',
    openDraft: '打开草稿',
    draftOpened: '已打开草稿',
    editorSaveFailed: (detail: string) => `工作流修改未能保存：${detail}`,
    editorSaveFailedShort: '工作流修改尚未保存',
    applyRecoveredEditor: '重新应用修改',
    applyingRecoveredEditor: '应用中…',
    legacyRecoverWarn: '该历史快照缺少基线版本，直接应用将覆盖当前内容',
    confirmOverwriteApply: '确认覆盖应用',
  },

  settings: {
    loading: '读取中',
    loadFailed: '助手状态加载失败',
    retry: '重试',
    state: { enabled: '已启用', disabled: '已停用' },
    connected: '已连接',
    connecting: '等待连接',
    hostSettings: '连接设置',
    syncDesc: '在助手端管理扩展、技能和模型，工作台会自动同步。',
    openWeb: '打开网页端',
    commands: '可用命令',
    skills: '技能',
    extensions: '助手端扩展',
    builtins: '内置能力',
    autoConfirm: {
      title: '自动确认',
      desc: '开启后，助手提交生成或运行工作流且附带自动确认时直接开始，无需手动点卡片。',
      heldOnly: '仅使用已持有的算力',
      heldOnlyDesc: '自动确认生图、视频或工作流时只在当前已有算力上运行，不自动抢新卡。',
      enabledBadge: '自动确认已开',
      loadFailed: '自动确认设置加载失败',
      saveFailed: '保存助手设置失败',
    },
  },

  proposal: {
    field: PROPOSAL_FIELD_LABELS,
    /** 「第 3 镜 · 关键帧提示词」；无镜号时只显示字段名。 */
    title: (shots: readonly number[], field: ProposalField): string => {
      const fieldLabel = PROPOSAL_FIELD_LABELS[field]
      return shots.length ? `${shotList(shots)} · ${fieldLabel}` : fieldLabel
    },
    before: '原文',
    after: '改写',
    expand: '展开',
    collapse: '收起',
    moreShots: (n: number) => `还有 ${n} 镜`,
    refsAria: (n: number) => `参考了 ${n} 张图`,
    refAlt: (assetLabel: string) => `参考 ${assetLabel}`,
    moreRefs: (n: number) => `+${n}`,
    apply: '采用',
    applyShots: (n: number) => `采用 ${n} 镜`,
    applyAll: (n: number) => `全部采用（${n}）`,
    applyingAll: '正在应用…',
    groupTitle: (n: number) => `${n} 项改写提案`,
    pendingCount: (n: number) => `${n} 项待处理`,
    expandGroup: (n: number) => `展开其余 ${n} 项`,
    collapseGroup: '收起提案组',
    reject: '放弃',
    undo: '撤销',
    dismiss: '关闭',
    regenerate: '重新生成',
    goToTarget: '前往对应页面',
    targetMismatch: (name: string) => `属于「${name}」`,
    state: {
      writing: '改写中',
      pending: '',
      applying: '应用中',
      applied: '已应用',
      undoing: '撤销中',
      undone: '已撤销',
      rejected: '已放弃',
      expired: '已过期',
    } satisfies Readonly<Record<ProposalState, string>>,
  },

  conflict: {
    changed: '原内容已变',
    shots: (nums: readonly number[]) => `${shotList(nums)}已被改动`,
    partial: (applied: number, nums: readonly number[]) => `已应用 ${applied} 镜，${shotList(nums)}原内容已变`,
    regenerate: '重新生成',
    keep: '保留现稿',
    runTitle: '工作流已在别处更新，本地修改尚未保存',
    runTitleNoBase: '工作流已在别处创建或更新，请选择保留本地修改或采用远端版本',
    rebase: '合并保存',
    rebaseFieldConflict: '工作流信息在两端均已修改，请点「覆盖保存」或「放弃修改」',
    rebaseNoBase: '缺少共同版本记录，请点「覆盖保存」或「放弃修改」',
    rebaseStepConflict: '节点在两端发生冲突，请点「覆盖保存」或「放弃修改」',
    rebaseAssetConflict: '待上传素材对应的节点已被远端更改或删除，请点「覆盖保存」或「放弃修改」',
    rebaseEdgeConflict: '节点连线在两端发生冲突，请点「覆盖保存」或「放弃修改」',
    overwrite: '覆盖保存',
    discard: '放弃修改',
    shotTitle: '镜头已在别处更新，已保留你的修改',
    keepLocal: '保留我的修改并保存',
    useRemote: '采用远端内容',
    orphanedShotTitle: '原镜头已重新生成，未保存的修改已保留',
    orphanedRunTitle: (count: number) => `有 ${count} 处旧镜头修改因重新生成已失效`,
    copyLocal: '复制我的修改',
    discardOrphaned: '清除旧修改',
  },

  operation: {
    title: {
      image: (n: number) => `生成 ${n} 张图`,
      video: (n: number) => `生成 ${n} 段视频`,
    } satisfies Readonly<Record<OperationKind, (n: number) => string>>,
    state: {
      awaiting_approval: '待确认',
      queued: '排队中',
      running: '生成中',
      partial: '部分完成',
      done: '已完成',
      failed: '失败',
      canceled: '已取消',
      unknown: '同步中',
    } satisfies Readonly<Record<OperationState, string>>,
    confirm: '开始生成',
    prestart: '预提交',
    prestartGrab: '预提交并抢卡',
    waitingForGpu: '等待算力',
    cancel: '取消',
    stop: '停止',
    retryFailed: (n: number) => `重试 ${n} 项`,
    retryCanceled: '重新提交',
    retryItem: '重试这一项',
    refresh: '重新同步',
    view: '上舞台预览',
    useAsRef: '设为参考',
    useAsRefAria: (index: number) => `将第 ${index} 项设为参考图`,
    previewResultAria: (index: number) => `上舞台预览第 ${index} 项产出`,
    item: (n: number) => `第 ${n} 项`,
    moreItems: (n: number) => `还有 ${n} 项`,
    progress: progressLabel,
    size: sizeLabel,
    frames: framesLabel,
    count: (n: number, kind: OperationKind) => (kind === 'image' ? `${n} 张` : `${n} 段`),
    needsCompute: '还没连接算力',
    connect: '去连接',
    cancelReason: (reason?: string | null) =>
      reason === 'agent_canceled' ? '已由助手取消'
        : reason === 'user_canceled' ? '已手动取消' : '',
  },

  stepAi: {
    trigger: 'AI 改写',
    triggerAria: (n: number) => `AI 改写${shotLabel(n)}`,
    rewriteAll: '全部改写',
    placeholder: '怎么改？比如：更有电影感',
    submit: '生成',
    generating: '生成中',
    cancel: '取消',
    /** 用户没填要求时发送的默认指令 */
    defaultInstruction: '润色这段提示词，保持原意',
  },

  nodeFields: {
    maxScenesLabel: '最多镜头',
    samplingSummary: (steps: number, cfg: number, maxScenes?: number) =>
      `尺寸与采样 · ${steps} 步 · CFG ${cfg}${maxScenes != null ? ` · 最多 ${maxScenes} 镜` : ''}`,
    maxScenesTruncate: (max: number, total: number) => `当前上限 ${max} 镜，上游分镜有 ${total} 镜，后续镜头将被截断`,
    syncMaxScenes: (total: number) => `同步为 ${total} 镜`,
    webSourceModeUrl: '当前来源：目标网页（直接抓取该页，忽略分镜与搜索词）',
    webSourceModeScenes: '当前来源：按分镜逐镜检索（下方搜索词作兜底；要按搜索词单独检索请先断开分镜来源）',
    webSourceModeQuery: '当前来源：自定义搜索词（留空则按主题检索）',
    webQueryLabel: '搜索词',
    webFallbackQueryLabel: '兜底搜索词',
    webQueryActiveHint: '按此词检索公开图库',
    webQueryFallbackHint: '分镜无命中时兜底',
    webQueryIgnoredByUrl: '已填目标网页，此项暂不生效',
    webUrlLabel: '目标网页',
    webUrlPlaceholder: '粘贴网址',
    webUrlHint: '优先级最高，留空则按分镜或搜索词检索',
    webUrlActiveHint: '优先抓取此页',
    webUseQueryOnly: '断开分镜，改按此词检索',
    commaSeparated: '逗号分隔',
    onlySceneLabel: '指定镜头',
    onlySceneHint: '默认运行全部镜头；选序号只跑单个镜头',
    allScenes: '全部镜头',
    onlySceneN: (n: number) => `仅第 ${n} 镜`,
    runtimeGpuLabel: '运行 GPU',
    autoGpuOption: '自动选择已持有 GPU',
    gpuUnavailableOption: (endpoint: string) => `当前不可用 · ${endpoint}`,
    noHeldGpuHint: '当前没有已持有的 GPU',
    imageEngineLabel: '生图引擎',
    imageModelLabel: '生图模型',
    imageModelHint: 'HF 仓库 ID / 链接 / 内置名',
    comfyPresetLabel: '组合方案',
    comfyPresetPlaceholder: '选择组合方案',
    comfySummary: 'ComfyUI 模型与采样器',
    videoModelLabel: '视频模型',
    videoModelHint: '内置名或 HF 仓库 ID',
    autoChainLastFrame: '自动续接上一段末帧',
    autoChainLastFrameHint: '从上游参考视频节点自动抽末帧作为本段首帧',
    replaceTailFrame: (id: string) => `更换尾帧 ${id}`,
    replaceVideoRef: (id: string) => `更换视频 ${id}`,
    pickTailFrame: '从作品库选尾帧',
    pickVideoRef: '从作品库选视频',
    remove: '移除',
    videoTaskLabel: '参考视频用途',
    videoTaskEdit: '翻修原片',
    videoTaskContinue: '续拍下一段',
    videoTaskMotion: '白模 + 人设',
    promptTemplateLabel: '提示词模板',
    frameSizeLabel: '画幅',
    widthLabel: '宽',
    heightLabel: '高',
    seedLabel: '种子',
    negativePromptLabel: '负面提示词',
    promptPrefixLabel: '提示词前缀',
    customFramesLabel: '自定义帧数',
    assetRoleLabel: '资产角色',
    assetRoles: { character: '角色人设', style: '风格参考', scene: '场景参考' },
    assetNoteLabel: '素材备注',
    pickByRoundId: '按作品编号选择',
    galleryRoundIdsLabel: '画廊作品编号',
    outputFormatLabel: '输出格式',
    outputFormats: { storyboard: '结构化分镜', text: '纯文本' },
    sceneCountLabel: '镜头数',
    directorInstructionLabel: '导演指令',
    maxImagesLabel: '最多张数',
    imagePickInstructionLabel: '选图要求',
    motionAudioInstructionLabel: '运镜与声音指令',
    clipRoundIdsLabel: '指定片段编号',
    transitionLabel: '转场',
    transitions: { cut: '硬切', fade: '淡入淡出' },
    transitionSecondsLabel: '转场秒数',
    finalSizeLabel: '成片画幅',
    targetWidthLabel: '成片宽',
    targetHeightLabel: '成片高',
    fpsLabel: '帧率',
    stepParamsAria: (name: string) => `${name}参数`,
    nodeInputsAria: '节点输入',
    noClipNodes: '还没有视频片段节点',
    noRefNodes: '还没有参考图节点',
    sourceLabel: (label: string) => `${label}来源`,
    unconnected: '未连接',
    sourceUnavailable: (id: string) => `${id}（来源不可用）`,
  },

  graph: {
    stepStatus: {
      pending: '等待',
      running: '执行中',
      done: '完成',
      error: '失败',
      skipped: '跳过',
      canceled: '终止',
    },
    ports: {
      scenes_from: '分镜',
      keyframe_from: '关键帧',
      prompts_from: '视频提示词',
      clips_from: '视频片段',
      video_from: '参考视频',
      ref_sources: '参考图',
      extra_ref_sources: '补充参考图',
    },
    templateFields: {
      url: '网址模板',
      search_query: '检索模板',
      instruction: '指令模板',
      prompt_template: '提示词模板',
    },
    outputs: {
      asset_input: '素材',
      llm_script: '脚本',
      web_asset_fetch: '参考图',
      image_gen: '关键帧',
      h3_prompt: '提示词',
      video_gen: '片段',
      video_stitch: '成片',
    },
    validation: {
      invalidStepId: (id: string) => `步骤 ID 无效：${id}`,
      duplicateStepId: (id: string) => `步骤 ID 重复：${id}`,
      unknownPort: (sid: string, type: string, field: string) => `${sid}（${type}）没有输入端口 ${field}`,
      needUpstreamOrList: (sid: string, field: string) => `${sid}.${field} 需要上游步骤 ID 或步骤 ID 列表`,
      needUpstreamList: (sid: string, field: string) => `${sid}.${field} 需要上游步骤 ID 列表`,
      needValidUpstream: (sid: string, field: string) => `${sid}.${field} 需要有效的上游步骤 ID`,
      missingUpstream: (sid: string, field: string, source: string, isVideo: boolean) =>
        `${sid}.${field} 引用的${isVideo ? '上游视频步骤' : '上游步骤'} ${source} 不存在或类型不符`,
      missingTemplateStep: (sid: string, field: string, root: string) => `${sid}.${field} 引用的步骤 ${root} 不存在`,
      cycle: (chain: string) => `工作流存在循环依赖：${chain}`,
    },
    canvas: {
      portMismatch: '请选择匹配的输入和输出端口',
      portAria: (nodeLabel: string, portLabel: string, output: boolean) =>
        `${nodeLabel} · ${portLabel}${output ? '输出' : '输入'}`,
      addStepAria: (label: string) => `添加${label}`,
      unplugAria: (source: string, stepName: string, portLabel: string) =>
        `断开 ${source} → ${stepName} · ${portLabel}`,
      connectPickInput: '点选输入端口，或用方向键切换后按 Enter',
      connectPickOutput: '点选输出端口，或用方向键切换后按 Enter',
      cancelConnect: '取消连线',
    },
  },

  workspace: {
    unsavedTag: '未保存',
    stepCount: (n: number) => `${n} 步`,
    stepProgress: (done: number, total: number) => `${done}/${total} 步`,
    saving: '正在保存',
    starting: '正在启动',
    resave: '重新保存',
    saveChanges: '保存修改',
    logsCount: (n: number) => `日志 ${n}`,
    saveAsTemplate: '存为模板',
    templateSaved: '已存为模板',
    saveFailed: '保存失败',
    cancelRun: '终止',
    canceledToast: '已终止',
    resumeRun: '继续',
    startToast: '开始执行',
    rerun: '重新运行',
    run: '运行',
    addStep: '添加步骤',
    finalCutTitle: (id: string) => `成片 ${id}`,
    finalCutMeta: (width?: number, height?: number, durationS?: number | null) =>
      `${durationS ? `${durationS} 秒 · ` : ''}${width ?? 0}×${height ?? 0}`,
    viewOnStage: '在舞台查看',
    pauseAfterTag: '完成后暂停',
    stepNameAria: '步骤名',
    enabled: '启用',
    runOnlyThisStep: '只跑这一步',
    runFromHere: '从这里往后跑',
    runFromHereToast: '从这一步往后跑',
    moveUpAria: '上移',
    moveDownAria: '下移',
    deleteStepAria: '删除步骤',
    templatesHeading: '模板',
    ffmpegReady: 'FFmpeg 就绪',
    ffmpegMissing: 'FFmpeg 未安装',
    builtinTag: '内置',
    deleteTemplateAria: '删除模板',
    runsHeading: '运行记录',
    deleteRunAria: '删除记录',
    deleteRunTitle: '删除这条运行记录？',
    deleteRunBody: '已生成的作品仍保留在作品库。',
    deleteTemplateTitle: '删除这个模板？',
    deleteOk: '删除',
    deleteFailed: '删除失败',
    finalRoundSuffix: (id: string) => ` · 成片 ${id}`,
    removeFileAria: (name: string) => `移除 ${name}`,
    removeRoundAria: (id: string) => `移除作品 ${id}`,
    addClipFromLibrary: '添加片段',
    pickFromLibrary: '从作品库',
    uploadLimitError: (maxMB: number) => `请使用 ${maxMB} MB 以内的 PNG、JPEG 或 WebP 图片`,
    uploadFailed: '上传失败',
    upload: '上传',
    draftStartedToast: (name: string) => `「${name}」已开始运行`,
    draftStartFailed: '启动工作流失败',
    draftSaveFailed: '保存草稿失败',
    actionFailed: '操作失败',
    openRunFailed: '打开记录失败',
  },

  runStatus: {
    draft: '草稿',
    running: '运行中',
    paused: '待审核',
    done: '已完成',
    error: '失败',
    canceled: '已终止',
  },

  toast: {
    applied: '已应用',
    appliedShots: (nums: readonly number[]) => glue('已应用到', shotList(nums)),
    appliedProposals: (n: number) => `已应用 ${n} 项提案`,
    undo: '撤销',
    undone: '已撤销',
    undoBlocked: '内容已更新，无法撤销',
    queued: '已加入队列',
    operationDone: (n: number, kind: OperationKind) => (kind === 'image' ? `${n} 张图已生成` : `${n} 段视频已生成`),
    operationFailed: (n: number) => `${n} 项生成失败`,
    refSet: '已设为参考图',
    workflowUpdated: '已更新工作流',
    runDone: '工作流完成，成片已存入作品库',
    runPaused: '已暂停，检查后继续',
    runError: '工作流运行失败',
    runReadFailed: '读取工作流失败',
    saved: '已保存',
    historyFailed: '对话记录加载失败',
    copied: '已复制',
    refCopied: '已复制引用',
    copyFailed: '复制失败',
    stopFailed: '停止失败，再试一次',
    chooseCompute: '先选择算力',
    composerConflict: '草稿已手动修改，已保留你的内容',
  },
} as const

/* ── 禁用词（CDP 终验脚本按 ui-motion-spec.md §5.4 的范围扫描；命中即不通过） ── */

/** 防御性、免责式话术。适用于界面文字与模型回复。 */
export const BANNED_PHRASES = [
  '无法证明', '没有证据', '估算', '剪辑前', '仅在', '仅供参考', '版本匹配', '本轮', '本次',
  '工具调用', '调用', '已暂存', '由编辑器采用', '按工具定义', '请按', '可能会产生费用', '可能产生', '费用',
  '无法确认', '请注意', '温馨提示', '抱歉', '作为 AI', '作为AI', '我将', '为您', '您', '根据您的', '以下是',
  '需要注意的是', '理论上', '不保证', '尽力', '系统检测到', '是否确认', '成功地', '操作已完成',
] as const

/** 句式黑名单：「不是…而是…」等对照式辩解。适用于界面文字与模型回复。 */
export const BANNED_PATTERNS: readonly RegExp[] = [
  /不是[^。！？\n]{0,40}而是/,
  /并非[^。！？\n]{0,40}而是/,
  /(?:由于|因为)[^。！？\n]{0,40}(?:无法|不能)保证/,
]

/** 内部契约与实现细节。只扫界面固定文字（不含用户输入、提示词正文与模型回复）。 */
export const BANNED_INTERNAL_TERMS = [
  'dsh', 'DSH', 'PID', 'pid', 'CAS', 'idempotency', 'proposal_id', 'operation_id', 'undo_id', 'mask_id', 'shot_id',
  'turn_id', 'run_id', 'step_id', 'round_id', 'job_id', 'schema', 'Schema', 'native', 'session', 'Harness', 'harness',
  'revision', 'readset', 'writeset', 'generation', 'token', 'Token', 'JSON', 'NDJSON', 'API', 'DeepSeek', 'pnpm',
  'node_modules', 'profile', 'studio_', '{{', '}}', 'vars.', 'LLM', 'Prompt', 'prompt',
] as const

/** 模型回复里同样不得出现的内部词（回复可以合理提到变量写法等，所以范围更窄）。 */
export const BANNED_IN_ANSWERS = [
  'dsh', 'PID', 'CAS', 'idempotency', 'schema', 'native session', 'studio_', '_id', 'proposal', 'operation', 'Harness',
] as const

export type CopySurface = 'chrome' | 'answer'

/** 返回文本中命中的禁用词或句式，供终验脚本与开发期断言使用。 */
export function findBannedTerms(text: string, surface: CopySurface = 'chrome'): string[] {
  const terms: readonly string[] = surface === 'chrome'
    ? [...BANNED_PHRASES, ...BANNED_INTERNAL_TERMS]
    : [...BANNED_PHRASES, ...BANNED_IN_ANSWERS]
  const hits = terms.filter(term => text.includes(term))
  for (const pattern of BANNED_PATTERNS) {
    const match = pattern.exec(text)
    if (match) hits.push(match[0])
  }
  return hits
}

export const STEP_OUTPUT_COPY = {
  choose: '选用作品',
  adopted: '已采用',
  resetChoice: '取消采用',
  pendingChoice: (round: string) => `已为分镜选择作品 ${round}，当前结果中还没有这一镜。`,
  cancelPendingChoice: (round: string) => `取消采用作品 ${round}`,
  pickForShot: (n: number) => `为第 ${n} 镜选用作品`,
  clearChoice: (n: number) => `取消第 ${n} 镜的采用`,
  choiceSaved: '已采用所选作品',
  choiceCleared: '已取消采用，继续运行时将恢复或生成这一镜',
  label: '产出',
  acceptReview: '采用这版分镜',
  acceptedReview: '已采用这版分镜，继续时将保留你的编辑',
  reviewInputChanged: '刚保存的修改会让分镜重新生成。可先采用这版分镜，也可以再次继续来重新生成。',
  staleTag: '旧产出待重跑',
  staleWarning: '配置已变更，下方为旧产出；继续运行将重跑并覆盖',
  partialRunning: (completed: number, total: number) => `已完成 ${completed}/${total} 镜`,
  partialPaused: (completed: number, total: number) => `已完成 ${completed}/${total} 镜，继续将从第 ${completed + 1} 镜续跑`,
  webQueryDirect: '检索方式：抓取目标网页',
  webQueryScenes: (queries: string) => `检索方式：按分镜检索 · ${queries}`,
  webQueryFallback: (queries: string) => `检索方式：分镜无命中，已降级用兜底搜索词 · ${queries}`,
  webQueryCustom: (queries: string) => `检索方式：按搜索词检索 · ${queries}`,
  styleBible: (text: string) => `风格基调：${text}`,
  stitched: (count: number, seconds: number, id: string) => `已合成 ${count} 段，约 ${seconds} 秒，成片 ${id}。`,
  assets: '已登记素材，供后续步骤引用。',
  previewRound: (kind: 'image' | 'video', id: string) => (kind === 'video' ? `放大查看视频 ${id}` : `放大查看图片 ${id}`),
  previewAsset: (n: number) => `放大查看第 ${n} 张参考图`,
} as const

export interface BuiltinCommandDef {
  readonly name: string
  readonly aliases?: readonly string[]
  readonly argsHint?: string
  readonly description: string
}

export const BUILTIN_COMMANDS: readonly BuiltinCommandDef[] = [
  { name: 'new', description: '开一段新对话' },
  { name: 'clear', description: '清空当前对话' },
  { name: 'history', aliases: ['h'], description: '看最近的对话' },
  { name: 'model', aliases: ['m'], argsHint: '模型名', description: '换对话模型' },
  { name: 'settings', description: '看助手设置和能力' },
  { name: 'stop', description: '停下当前回复' },
  { name: 'help', aliases: ['?'], description: '看所有命令' },
]

export const COMMAND_SOURCE_LABELS: Readonly<Record<string, string>> = {
  app: '快捷',
  host: '助手端',
  command: '助手端',
  skill: '技能',
  plugin: '扩展',
  project: '项目',
  user: '自定义',
}

export function commandSourceLabel(source: string): string {
  if (Object.hasOwn(COMMAND_SOURCE_LABELS, source)) return COMMAND_SOURCE_LABELS[source]
  const prefix = source.split(':', 1)[0]
  if (Object.hasOwn(COMMAND_SOURCE_LABELS, prefix)) return COMMAND_SOURCE_LABELS[prefix]
  return COMMAND_SOURCE_LABELS.host
}

function sameCalendarDay(a: Date, b: Date): boolean {
  return a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate()
}

export function relativeTime(iso: string, nowMs = Date.now()): string {
  const ts = Date.parse(iso)
  if (!Number.isFinite(ts)) return ''
  const diff = Math.max(0, nowMs - ts)
  if (diff < 60_000) return '刚刚'
  if (diff < 3_600_000) return `${Math.floor(diff / 60_000)} 分钟前`
  const date = new Date(ts)
  const nowDate = new Date(nowMs)
  if (sameCalendarDay(date, nowDate)) return `${Math.floor(diff / 3_600_000)} 小时前`
  const yesterday = new Date(nowDate)
  yesterday.setDate(nowDate.getDate() - 1)
  if (sameCalendarDay(date, yesterday)) {
    const hh = String(date.getHours()).padStart(2, '0')
    const mm = String(date.getMinutes()).padStart(2, '0')
    return `昨天 ${hh}:${mm}`
  }
  if (date.getFullYear() === nowDate.getFullYear()) {
    return `${date.getMonth() + 1}月${date.getDate()}日`
  }
  return `${date.getFullYear()}年${date.getMonth() + 1}月${date.getDate()}日`
}

export type SessionGroupKey = 'today' | 'yesterday' | 'week' | 'older'

export function sessionGroup(iso: string, nowMs = Date.now()): SessionGroupKey {
  const ts = Date.parse(iso)
  if (!Number.isFinite(ts)) return 'older'
  const date = new Date(ts)
  const nowDate = new Date(nowMs)
  if (sameCalendarDay(date, nowDate)) return 'today'
  const yesterday = new Date(nowDate)
  yesterday.setDate(nowDate.getDate() - 1)
  if (sameCalendarDay(date, yesterday)) return 'yesterday'
  if (nowMs - ts < 7 * 86_400_000) return 'week'
  return 'older'
}
