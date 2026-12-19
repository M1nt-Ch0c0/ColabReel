# Workflow & Creative Harness 实施总纲（M1 → M2 → M3）

- **当前状态（v0.14.0 / 插件建议 v1.6.0 已落地架构）**：助手端完全由外部宿主机反向 WebSocket 桥接（`DshBridge`，`WS /api/workflows/agent/dsh/bridge`，建议 `min_plugin_version = 1.6.0`，`1.5.0` 仍可平滑连接并降级运行）承接，全站统一由单通道重负载 SSE（`GET /api/events`，9 大域推送 + `Last-Event-ID` 环回 + `reset` 校准）承载所有实时状态与对话流；交互会话升级为全局一等不可变会话（`as_<32 hex>`、`dsh_session_id === key`、显式持久化 `SessionTarget`，彻底解耦工作区导航，移除 `/activate`、per-session `cr_*` composer 与 DSH 会话分叉）；`POST /api/workflows/agent/turn` 采用 CQRS `202 Accepted`（`AgentTurnAccepted`），首轮对 `target=none` 自动钉住目标，已钉住会话严格沿用持久化目标执行；`PATCH /api/workflows/agent/sessions/{key}/target` 显式改绑目标并在非空已钉住会话离线时 fail-closed 返回 `503 host_disconnected`；`DELETE /api/workflows/runs/{run_id}` 通过 `run_deletion_guard` 保护并发回合，仅删除 `background=1` 后台步骤会话，交互会话自动解绑为 `target=none` 并完整保留对话历史与图片；`SessionSyncCoordinator` 负责离线补录、重连暖扫与 `pending_dsh_forgets` 防幽灵复活；`WorkflowEngine` 支持并行 DAG（`STEPS_MAX = 32`）；A07 对整个 `web/src/features/workflow/**` 实现零豁免文案守卫。
- **产品红线（硬边界）**：
  1. **Harness 只负责创作与界面操作，运维/基础设施工具全部不进 Harness**（不暴露 Colab 抢卡/释放/OAuth/HF Token、空闲超时、LLM 服务商密钥 CRUD/探测、代理线路 CRUD/切换、永久删除/批量空间清理）。
  2. **静态注册 26 个创作域工具**（通过 `hello_ack.tools_payload()` 下发给宿主机，取消日常两跳发现），所有 `tool` 事件透传 `op`、`summary`、`error` 字段以便前端通过 `toolLabel(name, op)` 渲染中文标签与可展开轻量详情。
  3. **UI 与文案由规格文件约束**：所有前端可见中文文案、按钮、状态、错误码提示、动效参数与 CSS Token 严格遵守 `docs/harness/ui-motion-spec.md` 与 `web/src/features/workflow/agentCopy.ts`（工作流全目录零豁免，杜绝防御性免责话术与内部术语泄漏）。
  4. **精简运行时容器**：`Dockerfile` 仅在 `AS web` 构建阶段使用 Node 22 编译前端，最终 Python 3.13 运行时镜像不包含 Node 或任何前端包管理器。

---

## 一、模块与文件所有权划分

| 模块 | 路径 | 职责 |
|---|---|---|
| 统一错误契约 | `draw_studio/api/error_models.py`、`draw_studio/api/errors.py`、`draw_studio/workflows/harness_errors.py` | 全站统一 `ErrorEnvelope` (`{error, code, details}`)，20 个结构化错误码，不向 UI 拼防御性长句 |
| 实时 SSE 事件总线 | `draw_studio/events.py`、`draw_studio/api/events.py`、`web/src/api/events.ts` | 单一 `GET /api/events` 通道，单调 `seq` 环缓冲、`Last-Event-ID` 续读与 `reset` 校准，锁外发布、前端单例 `EventSource` 分发 9 大域 |
| 持久化状态层 | `draw_studio/workflows/harness_store.py`、`draw_studio/workflows/harness_paths.py` | `$QP_ROOT/private/workflow-harness/state.sqlite3`（WAL、`0o600`），承载 `shots`、`proposals`、`undo_records`、`masks`、`operations`、`operation_items`、`tool_telemetry`、`agent_sessions`（全局不可变会话 + `target_kind`/`target_id` + 游标 `dsh_created_at`/`last_dsh_seq` + 兼容只读 `dsh_session_id`）、`pending_dsh_forgets`、`agent_composers`（`composer:image`/`composer:video` 舞台单键），`prune_expired()` 与热路径读写解耦 |
| 反向 WS 桥接与离线补录 | `draw_studio/workflows/dsh_daemon.py`、`draw_studio/workflows/agent_bridge.py`、`draw_studio/workflows/session_sync.py` | `DshBridge` 承接宿主机 `colabreel` 插件反向 WebSocket 隧道（配对码鉴权、`tools_payload()`、双向富事件流与 `host_turn` 投影、重连重绑 `active_host_turns`、`sync_session` RPC、宿主审批/提问等待与事件循环防死锁守卫）；`SessionSyncCoordinator` 负责无锁 3 阶段离线补录与重连暖扫；`ToolBridge` 绑定本轮快照 |
| 会话与回合控制 | `draw_studio/workflows/copilot.py` | `HarnessSessions`（`TurnLease` 含 `target_run_id`、`wait_for_turn_slot` 跨轮交接定序、未保存草稿跨轮缓存、`deletion_guard` 与 `run_deletion_guard` 并发删除守卫）、`start_studio_turn` 与 `run_projected_host_turn` 统一管线、`_TurnRecorder` 有序 `blocks[]`/`origin`/`target` 与 `pending_question` 持久化、`asyncio.to_thread` 异步落库边界 |
| 静态创作工具集 | `draw_studio/workflows/agent_tools.py`、`tool_schema.py`、`editor_mutations.py`、`watch.py` | 26 个静态创作工具的 schema 定义、严格校验、两段式改写、上下文装配与领域服务调度（`studio_create_draft` 原地升级会话目标，零分叉） |
| HTTP 控制面 | `draw_studio/api/workflows.py` + `draw_studio/api/requests/workflows.py` | `202 Accepted` 对话提交与首轮自动钉目标、停止（含 `/goal` 轮次间隙暂停）、提问回答、全局会话列表与创建、`PATCH /sessions/{key}/target` 显式改绑、主动 `POST /sessions/{key}/sync`、舞台单键 `POST /agent/composer`、助手设置（`auto_confirm`）、逐镜查询/改写、提案采用/拒绝、撤销、蒙版句柄、操作账本审批/重试/取消、本地 Telemetry 摘要 |
| 前端文案硬字典 | `web/src/features/workflow/agentCopy.ts` | 唯一用户可见中文文案与错误码映射来源（工作流全目录零豁免、零内部术语泄漏） |
| 前端画布与助手 UI | `web/src/features/workflow/{WorkflowBoard,WorkflowAgent,AgentSettingsPanel,ProposalCard,ProposalGroup,OperationCard,ChatMarkdown}.tsx` + `agent/*` + `workspace/*` + `workbench.css` | 严格实现 `docs/harness/ui-motion-spec.md` 与 `agentCopy.ts`，接通并行 DAG 节点图、有序过程块（思考/计划/工具/宿主确认/追问/正文/提案组/内联产出操作卡）、`remark-gfm` 安全 Markdown 与受控 `RunCoordinator` |
| 跨工作区联动 | `web/src/features/workflow/Workflow.tsx`、`web/src/store/store.ts`、`web/src/api/{client,types,schema.d.ts,generatedCatalog.ts}` | 深链、表单/草稿 SSE 实时同步、OpenAPI 完整 `paths` 类型与工作流/模型 SSOT 目录代码生成 |
| 容器与文档 | `Dockerfile`、`requirements.txt`、`docs/API.md`、`AGENTS.md` | 精简 Python 3.13 + FFmpeg 运行时镜像，同步强类型 HTTP API 文档与工程守卫 |

---

## 二、结构化错误码契约（`harness_errors.py`，共 20 个）

后端返回给前端或工具层的错误必须带标准 `code`（HTTP 错误体格式：`{"error": "<简短回退文案>", "code": "<code>", "details": {...}}`；NDJSON `error` 事件格式：`{"type": "error", "code": "<code>", "message": "<简短回退文案>"}`）。前端优先按 `code` 查 `agentCopy.ts` 渲染自然中文：

- `invalid_argument`（400）
- `not_found`（404）
- `revision_conflict`（409，附 `current_revision`）
- `shot_conflict`（409，附 `conflicts[]`）
- `busy`（409，同会话已有进行中轮次或会话池全忙）
- `session_busy`（409，当前会话正在运行，暂不可删除或切换销毁）
- `running_locked`（409，工作流正在运行，当前不可修改）
- `draft_already_saved`（409，草稿已保存为运行记录，附 `run_id`）
- `model_unconfigured`（400，未配置改写/对话模型）
- `model_error`（502，模型响应异常或未能完成本轮）
- `turn_stopped`（正常中止，用户取消本轮）
- `turn_timeout`（504，超时未完成）
- `host_disconnected`（409，宿主机助手端未连接）
- `plugin_unavailable`（409，保留用于宿主扩展能力不匹配）
- `approval_required`（409，需先在界面确认操作）
- `queue_full`（409，生成队列已满）
- `colab_unauthed`（400，尚未连接算力）
- `media_invalid`（400，素材不存在/尺寸或时长不符）
- `tool_limit_reached`（400，单轮工具调用达上限）
- `internal_error`（500）

---

## 三、26 个静态创作工具目录（固定启动注入，零运维工具）

所有工具在 `hello_ack` 握手时按固定顺序静态下发，不依赖两跳动态发现：

### A. 上下文与目录（2）
1. `studio_read_context` — 读取当前工作区（`workflow | image | video`）、活动运行/草稿、工作流步骤摘要与 `held_gpus`、`agent_settings`、选中步骤/镜头、独立创作台草稿摘要、参考槽摘要与当前修订号。
2. `studio_get_catalog` — 支持 `section`（含 `all`）或 `sections[]` 批量查询 `image | video | comfy | limits | nodes`，暴露合法模型、`size_presets`、视频模式、卸载模式、`h3_precisions`、`frame_alignment`/`frame_presets`、`video_tasks` 与工作流上下界。

### B. 工作流、模板与运行（9）
3. `studio_list_templates` — 列出内置与自定义工作流模板摘要及各模板的 `steps` 拓扑摘要。
4. `studio_manage_template` — `op: "save" | "delete"`，保存（支持覆盖 `name`/`description`）或删除自定义模板（自动剔除运行专属 `asset_files`，保护内置模板）。
5. `studio_list_runs` — 列出工作流运行与草稿摘要（含进度、状态、成片 ID）。
6. `studio_create_draft` — 从模板、工作流定义或当前草稿创建持久化运行记录（支持 `request_id` 幂等；未保存草稿页自动复用 `draft_id` 并承接会话与活动编辑视图）。
7. `studio_read_workflow` — 读取当前工作流主题、变量、步骤列表、选中步骤状态与有界产出摘要。
8. `studio_list_nodes` — 空参数 `{}` 一次返回全部 7 类节点的完整定义（含 `name`、`default_config`、`input_ports`、`config_options`、`config_notes`），也支持 `step_type`、`step_types` 筛选或 `detail="summary"` 仅看摘要。
9. `studio_edit_workflow` — 原子编辑 `operations[]`（最多 64 项：`set_topic` / `set_description` / `rename_workflow` / `add_step` / `update_step` / `move_step` / `remove_step` / `set_variable` / `remove_variable`），已保存运行立即落盘持久化，完整支持 `video_from`、`video_round_id`、`video_task`、`last_frame_round_id`、`offload_mode`、`h3_precision`、`position`、H3 `num_frames` `17*n+5` 对齐与严格类型/范围校验。
10. `studio_validate_workflow` — 运行前干跑预检：上游连线（含 `video_from`）、缺失素材、未定义 `{{vars.*}}` 引用、MiniMax-H3 `num_frames` `17*n+5` 对齐、`h3_prompt`/`video_gen` 帧数一致性警告与受影响步骤。
11. `studio_manage_run_assets` — `op: "list" | "bind_rounds" | "remove"`，查询/绑定画廊作品编号到 `asset_input` 或 `image_gen` 步骤，或移除运行素材。

### C. 逐镜读写、改写与执行控制（6）
12. `studio_read_shots` — 读取 `llm_script`（`scenes`）与 `h3_prompt`（`items`）的镜头列表，每镜含稳定 `shot_id`、`generation`、字段版本、关联关键帧/片段编号。
13. `studio_rewrite_prompt` — 两段式提示词改写：先传 `instruction`（及可选 `target`/`run_id`/`step_id`/`shot_ids`/`field`/`reference_round_ids`）读取当前素材、附图与官方写作规范并拿到 `plan_id`，再提交 `plan_id` 与有序 `texts` 生成持久化 `proposal` 候选卡（与节点内「AI 改写」共享同一提案与 CAS 服务）。
14. `studio_apply_shot_edits` — 按 `proposal_id` 或显式逐镜字段补丁写回镜头输出，支持 `atomicity: "all" | "per_shot"` 与字段级 CAS，返回 `applied`、`conflicts`、`undo_id`。
15. `studio_undo_change` — 按 `undo_id` 撤销最近一次字段写回（校验目标字段当前版本未再被修改）。
16. `studio_request_run` — 向界面提交启动/继续/单步重试运行请求（交付前按最终草稿复检目标步骤与启用状态；若助手界面开启 `auto_confirm` 且满足 `auto_confirm_held_only`，传 `auto_confirm=true` 可直接启动）。
17. `studio_run_status` — `op: "watch" | "cancel"`，查询运行进度与增量日志，支持 `wait_until`（`terminal | paused_or_terminal | changed`）与 `timeout_ms` 阻塞等待状态变化，或停止指定运行（由 `studio_watch_run` 与 `studio_cancel_run` 归并，总计 **26 个**静态创作工具）。

### D. 作品库、参考图与媒体编辑（5）
18. `studio_find_assets` — 按 `query`、`kind`、`starred`、`round_ids`、`created_after`、`created_before`、`offset`、`limit`（最多 50）检索作品库，返回有界摘要。
19. `studio_inspect_asset` — 按 `round_id`（保留前导零）读取单件作品白名单元数据、尺寸/时长、来源关系与生成参数。
20. `studio_edit_media` — `op: "crop" | "extract_frame" | "clip_video"`，复用 `draw_studio.media` 执行裁图、取帧、裁段（`end_s > 0`）并返回新作品 `round_id`。
21. `studio_prepare_mask` — 校验并持久化局部重绘蒙版句柄 `mask_id`（`source_id` + 归一化笔迹），或返回打开画笔选区弹层的 UI 引导。
22. `studio_references` — `op: "read" | "use_round" | "remove" | "clear"`，读取/绑定/移除/清空首帧、尾帧、视频参考与有序参考图（保持白模动作人设图顺序语义）。

### E. 作品整理、预设、独立生成与任务队列（4）
23. `studio_library_actions` — `op: "star" | "trash" | "list_trash" | "restore"`，仅包含界面级收藏、移入回收站、查看回收站与恢复（**严禁永久清除**）。
24. `studio_presets` — `op: "list" | "save" | "delete" | "parse_comfy_link"`，管理 `studio` 与 `comfy` 参数预设及解析 Comfy 模型链接。
25. `studio_generation` — `op: "edit_composer" | "prepare" | "submit_image" | "submit_video"`：
    - `edit_composer`：向前端独立创作台提交参数修改提案（由前端应用到 Zustand `draft`）；
    - `prepare`：调用 `normalize_job` 做参数归一化与输入校验；
    - `submit_image` / `submit_video`：冻结参考图/尾帧/视频/蒙版快照，按 `idempotency_key`（已取消同键可重提）创建 `Operation`，支持 `retry_once=true`（失败后自动重试一次）及在助手开启自动确认时传 `auto_confirm=true` 直接入队，否则返回 `awaiting_approval` 确认卡。
26. `studio_jobs` — `op: "list" | "read" | "cancel" | "retry" | "watch"`，支持按 `limit`/`offset`/`status` 分页筛选队列与操作账本、支持 `watch`（`wait_until` + `timeout_ms`）阻塞等待任务变化（用户取消返回 `turn_stopped`）、按精确 `job_id` 取消排队或运行中任务（在 `Studio._lock` 内校验目标 `job_id`）、按冻结快照重试失败/已取消操作（助手开启自动确认时支持 `auto_confirm=true` 直接重试）。

> 注：连同上面拆分共 **26 个静态创作工具**，零运维工具，与 `draw_studio/workflows/tool_schema.py:TOOLS`（经 `draw_studio/workflows/agent_tools.py` 导出）一一对应。

---

## 四、SQLite 持久层 Schema（`harness_store.py`）

文件位于 `$QP_ROOT/private/workflow-harness/state.sqlite3`（父目录 `0o700`，文件 `0o600`，`PRAGMA journal_mode=WAL`）：

1. **`shots`**：`(run_id, step_id, shot_id PRIMARY KEY, generation INTEGER, seq INTEGER, title TEXT, fields_json TEXT, field_versions_json TEXT, updated_at INTEGER)`
   - 读取/同步规则：每次从 `WorkflowEngine` 读取 `llm_script` 的 `scenes[]` 或 `h3_prompt` 的 `items[]` 时，为缺少 `shot_id` 的条目分配稳定 `sh_<hex12>` 并写回输出；当步骤重跑导致输出整批替换时递增 `generation` 并重置 `field_versions`，使旧提案自动失效（返回 `shot_conflict`）。
2. **`proposals`**：`(proposal_id PRIMARY KEY, scope_key TEXT, kind TEXT, run_id TEXT, step_id TEXT, target_json TEXT, readset_json TEXT, writeset_json TEXT, before_json TEXT, after_json TEXT, refs_json TEXT, model TEXT, status TEXT, undo_id TEXT, created_at INTEGER, expires_at INTEGER)`
3. **`undo_records`**：`(undo_id PRIMARY KEY, scope_key TEXT, run_id TEXT, step_id TEXT, inverse_json TEXT, expected_versions_json TEXT, consumed INTEGER DEFAULT 0, created_at INTEGER)`
4. **`masks`**：`(mask_id PRIMARY KEY, source_id TEXT, strokes_json TEXT, created_at INTEGER, expires_at INTEGER)`
5. **`operations`**：`(operation_id PRIMARY KEY, scope_key TEXT, tool TEXT, idempotency_key TEXT, spec_hash TEXT, state TEXT, spec_json TEXT, frozen_refs_json TEXT, executor_ids_json TEXT, result_json TEXT, error_code TEXT, error_detail TEXT, created_at INTEGER, updated_at INTEGER)` + `UNIQUE(scope_key, tool, idempotency_key)`
6. **`operation_items`**：`(operation_id TEXT, item_key TEXT, seq INTEGER, frozen_input_json TEXT, job_id TEXT, state TEXT, round_id TEXT, error TEXT, updated_at INTEGER, PRIMARY KEY(operation_id, item_key))`
7. **`tool_telemetry`**：`(id INTEGER PRIMARY KEY AUTOINCREMENT, turn_id TEXT, conversation_key TEXT, call_seq INTEGER, model TEXT, tool_name TEXT, op TEXT, ok INTEGER, error_code TEXT, retry_in_turn INTEGER, latency_ms INTEGER, cache_hit_tokens INTEGER, cache_miss_tokens INTEGER, proposal_outcome TEXT, created_at INTEGER)`
   - 脱敏保证：绝不存 `api_key`、`token`、`cookie`、完整用户提示词或媒体二进制；随 `Runtime` 定期清理超过 30 天或超出 20,000 条的旧记录。

---

## 五、分里程碑实施与验收清单（归档记录）

> **归档说明**：M1–M3 全部代码能力已在 `v0.11.0` 落地并由自动化测试套件与架构守卫覆盖；以下清单作为历史实施记录保留。

### Milestone 1（基础重构、反向 WS 桥接、并发与容器精简）
- [x] 通过反向 WebSocket `DshBridge` 连接宿主机 `colabreel` 扩展；移除本地子进程池、旧插件安装器及 `/api/workflows/agent/plugins*`。
- [x] 清零并发与校验缺陷：
  - `add_step` 过滤继承的默认 `ref_sources`/`extra_ref_sources`，完整支持 `video_from`、`video_round_id`、`last_frame_round_id`、`video_task`、`offload_mode` 与严格数值校验；编辑后复检失效 `run_request`。
  - `HarnessSessions` 使用 `TurnLease` 与 `deletion_guard` 防止删除复活；`DshBridge` 增加事件循环防死锁守卫；`turn_events()` 通过 `asyncio.to_thread` 异步暂存草稿。
  - 彻底移除 host 侧 `os.environ` 代理写入，全面改用逐请求 `RouteSnapshot` / `ProxyTransport`。
  - `Dockerfile` 运行时阶段仅保留 Python 3.13 + FFmpeg + `web/dist`（无 Node 工具链），`image_smoke.py` 自动验收。
  - 前端按 `ui-motion-spec.md` 与 `agentCopy.ts` 实现 `AgentSettingsPanel.tsx`（`设置` Tab，保留 `auto_confirm` / `auto_confirm_held_only`），统一 `--ease` 与 CSS Token，修复拖拽留白与 `mock/server.ts` 契约对齐。
  - 单元测试与架构守卫全覆盖：`tests/test_architecture_guards.py`、`tests/test_harness_tools.py`、`tests/test_harness_runtime.py`、`tests/test_web_api.py`。

### Milestone 2（静态创作工具包、逐镜 `shot_id` + 字段 CAS、共享提案卡与 Telemetry）
- [x] 实现 `harness_store.py`（`shots`、`proposals`、`undo_records`、`tool_telemetry`）。
- [x] `tool_schema.py` / `agent_tools.py` 扩展工作流/模板/运行/逐镜/改写/采用/撤销/作品查询工具并静态注册；工作台 Skill 提供高频创作范例。
- [x] 开放提案与逐镜 HTTP 路由，使浮窗与节点内「AI 改写」按钮共用同一 `rewrite_prompt` → `proposal` → `apply_shot_edits`（CAS）→ `undo` 服务；开放 `GET /api/workflows/agent/telemetry` 脱敏聚合接口。
- [x] 前端按视觉规格实现共享的 `ProposalCard`（Diff + 参考图缩略图 + 采用/放弃/撤销）、`ConflictBar`（冲突提示 + 重新生成/保留现稿）以及节点内 `llm_script`/`h3_prompt` 逐镜「AI 改写」入口。
- [x] 补齐 M2 单元测试与 API 契约测试（并发改不同镜合并成功、同镜冲突返回 `shot_conflict`、撤销成功与过期撤销拒绝、Telemetry 聚合验证）。

### Milestone 3（媒体编辑工具、生成操作账本、跨工作区适配与回归验证）
- [x] 扩展 `harness_store.py` 增加 `masks`、`operations`、`operation_items` 表。
- [x] 实现剩余静态创作工具：`studio_edit_media`、`studio_prepare_mask`、`studio_references`、`studio_library_actions`、`studio_presets`、`studio_generation`、`studio_jobs`（含 `watch` 与 `Studio._lock` 内精确 `job_id` 取消）。
- [x] 开放 `/api/workflows/agent/operations*` 与 `/api/workflows/agent/masks` 接口，实现带 `idempotency_key` 与冻结素材快照的操作审批、状态回读（跨刷新/断连恢复）与失败项局部重试。
- [x] 前端按视觉规格实现 `OperationCard`（确认执行、进度展示、部分失败单项重试）、Composer 补丁应用与 MediaEditor 蒙版句柄同步。
- [x] 更新 `docs/API.md`，纳入 `npm run api:check`、`catalog:check`、`verify_contracts.py`、架构守卫与全套 Python / 浏览器回归。
- [x] 独立完成无头 Chrome 与真实 DSH 宿主机联调抽检（记录见 [workbench-model-checks.md](./workbench-model-checks.md)）。
