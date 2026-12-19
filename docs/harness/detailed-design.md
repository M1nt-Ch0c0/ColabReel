# dsh 嵌入 Studio 详细设计

本文使用两个钉住的修订。业务事实取自 `origin/main@61ccfcd`，可运行原型取自 `codex/workflow-harness-wip@16ae892`。下文用“现有”说明可在相应修订复核的行为，用“目标”标出要评审的接口、数据结构和演进安排。[总体设计](./overview.md) · [工具逐项契约及主干路由对照](./tool-catalog.md)

## 1. 模块与调用方向

| 所有者 | 现有入口与职责 | 目标适配点 |
|---|---|---|
| Web 编辑器 | `Workflow.tsx` 管理模板预览和运行草稿，`WorkflowAgent.tsx` 消费 NDJSON、提交已验证的编辑。主干 `MediaEditor.tsx` 持有裁框、笔刷与播放头。 | `EditorContext` 从当前选择生成对象 ID 与版本。按钮和浮窗共用提案面板、候选字段写回及任务详情。 |
| FastAPI | 主干按 generation、library、workflows、llm、proxies 分组，`HttpBoundary` 验证登录和请求体。 | Agent 适配器拿到已认证上下文后调用同进程应用服务。耗时动作交给现有队列或持久操作执行器。 |
| 助手会话与桥接 | `dsh_daemon.py`（`DshBridge`）维护反向 WebSocket 隧道与 RPC 转发，`copilot.py`（`HarnessSessions`）维护 `TurnLease`、流式回合与 `recent.json`，`harness_paths.py` 提供私有目录权限辅助。 | 并发删除通过 `HarnessSessions.deletion_guard` 拦截（409 `session_busy`），同步 WS RPC 在事件循环线程上快速失败。 |
| 工具执行 | `hello_ack` 下发 `tools_payload()`（26 个已注册工具，定义于 `tool_schema.py:TOOLS` 并经 `agent_tools.py` 导出），`ToolBridge`（`agent_bridge.py`）绑定本轮快照，`EditorTools`（`agent_tools.py`）校验并派发领域服务。 | 所有错误统一投影为 `ErrorEnvelope`；创作台草稿补丁通过 `composer_sessions.py` 做租约校验。 |
| 工作流和生成 | `WorkflowEngine` 顺序执行及保存节点产出。`Studio` 管理生成、冻结引用、队列与 GPU。 | 分镜写回、幂等提交和运行日志延用各层的锁。Agent 不能仅凭某一轮文本回答改变任务状态。 |
| 素材、模型和线路 | `Store` 保存媒体、缩略图、元数据及回收站。`Providers` 采用 SQLite，代理服务维护脱敏配置。 | 文件由服务端解析为媒体句柄，模型只看到与意图相关的字段。SecretStr、Cookie 和代理认证信息在宿主边界内处理。 |

## 2. 数据对象、主键与事实来源

| 对象 | 主键与内容 | 持久化/兼容策略 |
|---|---|---|
| Project、Draft | 目标 `project_id/draft_id/revision`，保存图、生成表单、变量、资源引用。每次提交也保存变更作者与字段。 | 首期可用已保存的 run 作为一个工作空间。保留旧 `wf_*` 模板 ID、`wr_*` 运行 ID 和旧 API。旧模板首次修改时补缺省字段。 |
| Node、Binding | 节点键使用 `step.id`。边保存目标端口、来源节点、产物类型、多值顺序。坐标属于布局。 | 当前执行依据 steps 顺序及 config 的 `*_from`、`ref_sources`、`extra_ref_sources`。把新图投影回同一份定义，避免双写两套拓扑。在主干修订上另含 `video_from`。 |
| Variable | 目标区分项目值、镜头覆盖和系统运行值，记录类型、默认值和引用位置。 | 原型实现工作流级 `{{vars.look}}` 等标量值。已有 `{{topic}}`、`{{scene.keyframe_prompt}}` 和步骤输出模板继续按引擎规则解析。未知引用应在预检中提示，变量声明与展开时的值分别保留。 |
| Shot、Output | 目标 `shot_id`、`output_revision`、上游原件版本、生成批次。当前分镜脚本用 `scenes[].index`，下游常用 `items[].scene_index`。 | 为旧输出分配并持久化稳定 shot_id 和来源，兼容读取索引。重新分镜产生新一代输出，不能让旧提案写到同序号的新镜头。 |
| Asset、Reference | `round_id` 保留前导零，运行上传使用 `run_id + filename`。目标 resource handle 带媒体种类、作用域和版本。 | 上传暂存、作品、共享参考槽是三种不同所有者。工具接收已解析的句柄，任务入队时冻结实际输入和顺序。 |
| Conversation、Turn | 原型保存运行使用 `run_id`，未保存模板使用 `wr_ + draft_id`，与将来建 run 的 request_id 对应。每轮另有 `turn_id`。 | native 记录保留模型与工具历史。`recent.json` 是最近 24 条成功交流的界面投影，只供显示。旧客户端发送的 history 仅在新 native 会话导入一次。无身份的旧临时草稿按单轮方式兼容。 |
| Proposal、Operation、Job | 目标 `proposal_id` 是待采用差异，`operation_id` 是用户授权的尝试，`job_id/run_id` 是执行器实际签发的身份。 | 结果和状态单独持久化。聊天里“已建议”、队列“已接受”、实际“已完成”三种记录各有明确消息来源。 |

### 持久层最小结构（目标）

| 集合 / 唯一键 | 必要字段与事务责任 |
|---|---|
| `drafts(project_id, draft_id)` | revision、schema_version、body、updated_at。使用条件更新递增 revision。元数据小事务提交后再通知浏览器。 |
| `shots(draft_id, shot_id, generation)` | 上游节点、旧 index、当前字段与 field_versions。维持镜头顺序索引，保留重新分镜前的来源关系。 |
| `proposals(proposal_id)` | scope、readset、writeset、候选稿、创建人、到期时间、采用状态。一个 proposal 只能有一个成功采用结果。 |
| `operations(principal, scope_id, tool, idempotency_key)` | 唯一键绑定 spec_hash，持久化 state、approval_id、executor_ids、result 和错误。不在数据库事务中等待模型或 GPU。 |
| `operation_items(operation_id, shot_id, generation)` | 批处理子项、冻结资源句柄与单项结果。后台工作者按可恢复的状态机领取及回填。 |
| `events(scope_id, seq)` | seq 在作用域内单调递增，另存 operation_id、actor、entity_ref 和 payload 摘要。成功写入与对应事件使用同一事务或 outbox。 |
| `approvals(approval_id)` | principal、scope、action_digest、policy_version、expires_at 和 consumed_by。对授权消费及幂等绑定加唯一约束。 |
| `tool_telemetry(turn_id, call_seq)` | 本地脱敏统计：model、tool、op、ok、error_code、retry_in_turn、latency_ms、cache_hit_tokens、cache_miss_tokens、proposal_outcome（采用/拒绝/撤销）。不记录密钥、Cookie 与媒体二进制，按保留期自动轮转。 |

首次升级逐条读取旧定义给缺省布局和空变量。旧调用者仍可读原格式。修改时校验新字段，给目标草稿生成首个 revision。并发切换期间由一个服务独占写入。先对账回填可映射的 run_id/job_id，历史任务缺失的关联显示“无来源记录”。删除媒体时保留引用失效状态供修复。

### 并发修改的具体语义

原型有两层检查。浏览器比较本轮开始时的编辑器快照与当前快照，已保存运行再在 `update_run_config` 锁内验证 `if_revision`。这能挡住并发覆盖，粒度是整份工作流。目标把用户实际改动的字段和改写所依赖的输入分别记录为 `writeset` 与 `readset`。编辑第三镜期间，第五镜改动可以独立提交。第三镜换首帧会使旧候选的输入摘要过期。

目标 `studio_apply_shot_edits` 的 `atomicity=all` 在任一项冲突时整批返回 conflict。`atomicity=per_shot` 明确列出成功与冲突项，重试只携带失败目标。采用成功后广播 `draft.changed`，包含变更路径和新版本。跨标签页落后时先补事件，游标过旧时取完整快照。撤销只反演记录在案的字段操作，并校验这些字段当前版本。已生成的新媒体可以保留或移入回收站。[原型编辑校验](../../draw_studio/workflows/agent_tools.py) · [主干输出编辑](https://github.com/M1nt-Ch0c0/colab-playground/blob/61ccfcd3d1dd3c6a4fa9acc794f56cf87a1453fa/draw_studio/workflows/engine.py)

## 3. 会话状态机与插件生命周期

```mermaid
stateDiagram-v2
    [*] --> Cold
    Cold --> Ready: 启动或从 native 日志恢复
    Ready --> Busy: 获得单会话租约并绑定草稿
    Busy --> Ready: 本轮收到自己的 receipt、结束并回到 idle
    Busy --> Stopping: 指定 turn_id 的停止或断连
    Stopping --> Ready: 原生 agent 取消并确认 idle
    Stopping --> Cold: 控制或传输失效
    Ready --> Cold: 空闲回收、配置重载或服务退出
    Cold --> [*]: 删除运行与会话
```

- **进程复用。** 分支在 SDK 初始化时启动受信桥接插件，登记控制端口与真实 PID。工具桥随进程存活，编辑器、选择和调用计数随 turn 绑定/解除。相同会话串行，不同工作流独立进程。深度休眠后原生历史可恢复，插件 JS 对象、打开的连接和后台计时器需要重新初始化。
- **连接与并发隔离。** 服务端通过 `DshBridge` 接受宿主机 `colabreel` 扩展的反向 WebSocket 长连接（配对码存于 `$QP_ROOT/private/dsh-bridge.json`，权限 `0600`），不再在服务端维护本地 `dsh` 子进程或包管理器 profile 目录。每条对话轮次在启动工作线程前同步登记 `TurnLease`，同一会话并发回合返回 409 `busy`，删除进行中的运行或会话返回 409 `session_busy`，并且 `turn_events()` 通过 `asyncio.to_thread` 隔离同步 SQLite 写操作，杜绝事件循环阻塞。
- **轮次隔离。** 订阅后提交 `session_prompt`，用返回的 message ID 识别本轮 inbox receipt，过滤其他会话与上轮晚到的 idle。取消态仅在确认本轮已接纳或经停止通道确认后才允许复用进程，避免晚到 idle 放行未结束的后台轮次。每一轮重新提供当前选择，空闲桥拒绝编辑器写入；后台插件若要长期操作，应申请独立、具名的后台作业授权。
- **停止。** 用户停的是指定 turn。`POST …/conversations/{key}/stop` 用本轮 ID 校验，桥接插件调用 native `agent.cancel({kind:"user"})`。Python 桥与 JS 停止端点需共同区分「已请求取消 / 已空闲 / 无法确认」三种状态，避免仅因 agent 缺席或状态码差异误杀进程。超时且无法确认停止时放弃该传输，下轮走 native 恢复；恢复失败时需区分日志缺失、损坏和占用，保留损坏日志现场以便抢救历史。已提交引擎队列的任务仍有自己的取消命令。
- **客户端断开。** 当前分支在流断开时取消正在生成的对话轮，收起面板、轮间刷新不销毁会话。目标支持明确的后台编排模式，获准的长操作进入持久任务，由客户端之后监听。普通聊天不应在后台继续提交未经授权的昂贵动作。
- **存储与退出。** 原型在 `QP_ROOT/private/workflow-harness` 下保存 profile 及按会话拆分的工作目录/原生记录。主服务退出时停止轮次、等待归还租约并关闭子进程。删除 run 同步释放会话。目标补孤儿草稿保留期、工作目录配额和管理员显式清理。

## 4. 工具注册、路由与结果契约

目标注册项包括 `name`、`schema_version`、`domain`、`input_schema`、`result_schema`、`required_scopes`、`effects`、`handler`、`result_limit`。主键为名称和主版本。兼容字段可选扩展，语义变化另发主版本，旧会话继续使用已协商版本。内置名称使用 `studio_`，外部工具登记包来源，注册时检查重名。工具可以调用已有 Python 服务。远程部署时可使用相同契约的受限适配器。

下例是拟定的逐镜改写注册记录。模型填业务参数，principal、作用域、turn ID 与授权由宿主补入。可选字段若显式给出，适配器仍须验证对象是否在本次授权范围内。

```json
{
  "name": "studio_rewrite_prompt",
  "schema_version": 1,
  "domain": "shots",
  "required_scopes": ["shots.read", "prompt.suggest"],
  "effects": ["model_call", "proposal"],
  "input_schema": {
    "type": "object",
    "additionalProperties": false,
    "required": ["shot_id", "field", "instruction"],
    "properties": {
      "shot_id": {"type": "string"},
      "field": {"type": "string", "enum": ["keyframe_prompt", "video_prompt"]},
      "instruction": {"type": "string", "minLength": 1, "maxLength": 3000}
    }
  }
}
```

独立生成面板可以使用同一能力的 `target=composer` 变体。目标输出为 `proposal_id`、`before/after`、`model`、`references_used`、`input_digest`、`writeset` 和 `expires_at`。改写生成候选，采用另走 `studio_apply_shot_edits` 或草稿编辑。节点可选“手动”“先建议”“自动采用已授权字段”“关闭 AI”，策略归服务端草稿，带成本执行单独授权。分支现有图编辑成功后由浏览器直接采用，且仅在版本匹配时成功。

### 工具静态注入、粗粒度归并与模型预算

面向未在两跳发现协议上专门微调的 DeepSeek 等通用模型，**取消日常两跳发现与运行中动态注册**。会话启动时，服务端通过 `hello_ack` 静态下发全部 26 个已注册创作工具；切换画布、节点或镜头仅更新本轮上下文（放入用户消息或只读上下文结果），不改写工具列表、不重启连接。早期的两跳发现构想已退役且不再注册。

- **固定前缀利于 KV Cache。** 保持提示词、工具顺序、工具描述和 JSON Schema 序列化在多轮间完全稳定，让前缀缓存尽力命中（实测以服务商返回的 `usage.prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` 为准）。同时在工作台 Skill 中写入高频制作范例（如「读目标镜头 → 改写 → 展示候选」），收窄“每轮先读工作流”的规则，避免多调一轮工具。
- **26 个静态创作工具（运维不入 Harness）。** [工具目录](./tool-catalog.md) 与 [`draw_studio/workflows/tool_schema.py`](../../draw_studio/workflows/tool_schema.py)（`TOOLS`，经 `agent_tools.py` 导出）严格一一对应；**运维与基础设施能力（Colab 抢/释/授权、空闲超时、服务商/代理密钥管理、永久清除与批量清理）明确留在设置页，不注册给 Harness**。面向模型的静态工具集聚焦画布与创作台内操作（完整清单与契约见 [工具目录](./tool-catalog.md)）：

| 静态创作分组 | 代表工具（共 26 个） | 覆盖范围与边界 |
|---|---|---|
| 上下文与目录（2） | `studio_read_context`、`studio_get_catalog` | 读取当前工作区、选中节点/镜头、草稿与模型参数边界。 |
| 工作流、模板与运行（9） | `studio_list_templates`、`studio_manage_template`、`studio_list_runs`、`studio_create_draft`、`studio_read_workflow`、`studio_list_nodes`、`studio_edit_workflow`、`studio_validate_workflow`、`studio_manage_run_assets` | 增删改移节点/变量与 `video_from` 走原子 `operations[]`；模板和运行管理收拢。 |
| 逐镜 AI 与运行控制（6） | `studio_read_shots`、`studio_rewrite_prompt`、`studio_apply_shot_edits`、`studio_undo_change`、`studio_request_run`、`studio_run_status` | 改写与采用分立并与节点按钮共用服务；运行请求由界面确认；支持进度查看与取消。 |
| 作品库、参考图与媒体编辑（5） | `studio_find_assets`、`studio_inspect_asset`、`studio_edit_media`、`studio_prepare_mask`、`studio_references` | 覆盖作品检索/元数据、裁图/取帧/裁段、蒙版句柄与参考槽顺序。 |
| 整理、预设、生成与队列（4） | `studio_library_actions`、`studio_presets`、`studio_generation`、`studio_jobs` | 收藏/软删回收站恢复（不含永久清除）、预设、独立创作台参数与审批制生成提交、队列查看/按 ID 取消/重试。 |
| 明确排除（不进 Harness） | Colab 抢/释/OAuth/HF Token、空闲超时、服务商/代理管理、永久删除/批量空间清理 | 归属设置页与作品库运维弹层，模型不持有相关工具。 |

- **模型选择与轮次超时。** 模型列表、默认模型和窗口预算由已连接的宿主机助手端上报并管理，工作台通过 `GET /api/workflows/agent/dsh` 和 `POST /api/workflows/agent/dsh/model` 展示和切换默认模型；提问等待期间通过 `TurnDeadline` 暂停普通轮次超时，回答或取消后恢复计时。
- **本地 Telemetry 与对照评测驱动拆分。** 25–30 是起测规模，不设硬上限。定版前应在同一目标 DeepSeek 部署、同一授权能力集上对照评测「两跳发现 / 77 项平铺 / ~28 项静态归并」三组（20–50 条真实导演话术），评估最终正确写回率、错误声称做不到率、选错对象或副作用率、轮数、首字延迟和 `prompt_cache_hit_tokens`。上线后依靠 `tool_telemetry` 聚合各 `tool/op` 的校验失败率、同轮失败后重试修正率与提案拒绝/撤销率：若某个 `op` 持续错选或填参困难，则将该高频意图提升为独立顶层工具。
- **多服务商能力探测。** OpenAI 兼容、Anthropic、Gemini 的普通聊天探测不能证明具体模型能正确调用工具。用一个只读工具做启动探测并按 provider/model/能力版本缓存；模型仅支持文本时保留原有一键改写。现有测试覆盖 OpenAI 兼容本机模型，另外两种原生工具回合须在目标服务商上验证。

### 协议与事件

| 接口或事件 | 当前生产契约（v0.14.0 / 插件建议 v1.6.0） | 恢复与一致性语义 |
|---|---|---|
| `GET /api/events` | 全站单一重负载 SSE 总线（`draw_studio/events.py` + `web/src/api/events.ts`），推送 `studio` / `round` / `run` / `operation` / `proposal` / `question` / `exchange` / `composer` / `host` 9 大域，带单调 `seq` 与 `Last-Event-ID`（`?since=`）环回。 | 唯一助手对话与状态流通道（覆盖工作台提问、`/goal` 多轮自动续跑、离线补录 `synced` 与宿主桌面端双向同步）；环缓冲溢出或服务端重启发 `event: reset`，前端触发一次全量快照校准。 |
| `POST /api/workflows/agent/turn` | 发送消息、显式 `target: SessionTarget`（或兼容字段 `workspace`/`run_id`/`draft_id`）、可选编辑器快照、选中步骤/镜头、持久化结构化 `command` 与附件，同步完成校验与租约登记（含 `TurnLease.target_run_id`）后立即返回 `202 Accepted`（`AgentTurnAccepted`）。首轮对 `target=none` 会话原子自动钉住目标并推送 `session_updated`；已钉住会话严格沿用持久化目标执行（绝不随浏览器翻页静默漂移）。 | 所有轮次过程事件（`started`、`session`、`thinking_delta`、`thinking`、`text_delta`、`assistant_segment`、`plan`、`host_approval`、`tool`、`question`、`question_resolved`、`done`、`error`、`session_updated`）均经 `GET /api/events` `exchange` 主题统一推送。 |
| `GET/POST …/agent/sessions` & `PATCH …/agent/sessions/{key}/target` | 全局一等不可变交互会话（`as_<32hex>`、`background=0`、`dsh_session_id===key`），跨工作区按 `updated_at DESC` 列出。`PATCH /target` 显式改绑工作目标（已移除 `/activate` 与 per-session `/conversations/{key}/composer`，统一改用舞台单键 `POST /agent/composer`）。 | 非空且已钉住会话离线改绑 fail-closed 返回 `503 host_disconnected`；在线改绑先 `stop_if_active()` 解除远端 `/goal` 再执行 5s 有界 `session_sync` 补录旧目标历史，最后原子更新 SQLite 并推送 `session_updated`。删除运行经 `run_deletion_guard` 保护，仅删除 `background=1` 后台步骤会话，交互会话解绑为 `target=none` 并保留全部历史。 |
| `POST …/agent/sessions/{key}/sync` & `GET …/agent/conversations/{key}/timeline` | `POST /sync` 主动触发宿主 `sync_session` 增量补录；`GET /timeline` 返回有序交流历史（含 `origin`、`blocks[]`、`target` 与 `command`）、`writing`、`revision` 与 `pending_question`，并在 `?sync=true` 时非阻塞触发后台补录。 | 重连暖扫优先补录断线会话，并经 `pending_dsh_forgets` 与 `finalization_gate` 防止已删会话幽灵复活。 |
| `POST …/agent/conversations/{key}/stop` | `{turn_id} → {stopped}`。重复请求及过期 ID 不会误停其他活动轮次；在 `/goal` 轮次间隙也可暂停待续跑目标。 | 经 `DshBridge` 传播取消并复用统一终端对账逻辑；后台生成任务仍由操作账本独立取消。 |
| 工具调用结果 | 26 个静态注册创作工具返回结构化数据、`operations`/`proposals`/`run_updated` 与 `summary`。 | 失败统一返回标准 `ErrorEnvelope`（20 个结构化错误码），严禁基于中文错误文本做分支控制。 |

结构化错误码统一定义在 [harness_errors.py](../../draw_studio/workflows/harness_errors.py) 与 [agentCopy.ts](../../web/src/features/workflow/agentCopy.ts) 的 **20 个码**中（`invalid_argument`、`not_found`、`revision_conflict`、`shot_conflict`、`busy`、`session_busy`、`running_locked`、`draft_already_saved`、`model_unconfigured`、`model_error`、`turn_stopped`、`turn_timeout`、`host_disconnected`、`plugin_unavailable`、`approval_required`、`queue_full`、`colab_unauthed`、`media_invalid`、`tool_limit_reached`、`internal_error`）。版本冲突对应 HTTP 409，返回冲突字段与当前版本；断流只表明传输中断，客户端通过 `GET /api/events` 与 `operation_id` 对账真实结果。

## 5. 引擎执行、幂等与故障恢复

```mermaid
sequenceDiagram
    participant F as 浮窗或节点按钮
    participant D as dsh
    participant C as 命令服务
    participant E as 队列或工作流引擎
    F->>D: 目标与选中镜头
    D->>C: 读快照、生成提案
    C-->>F: 差异、影响对象、费用条件
    F->>C: 采用或授权，绑定版本与操作摘要
    C->>C: 检查版本、占用幂等键、记录操作
    C->>E: 入队并传不可变素材引用
    E-->>C: run_id 或 job_id
    C-->>F: 已接受、事件游标
    F->>C: 重连后按 operation_id 查询
    C-->>F: 当前状态、输出 round_id
```

| 操作账本场景 | 处理策略 |
|---|---|
| 首次提交 | 按 principal、scope、tool、idempotency_key 建唯一键。存 spec_hash、输入快照、授权摘要、执行器 ID、状态和时间。相同键不同参数返回冲突。 |
| 同一请求重试 | 已有执行器 ID 时返回同一记录。已有运行草稿复用主干 request_id。文本生成任务没有通用的客户端幂等保证，需要在 Studio 队列层补下单键。 |
| 入队后响应丢失 | 先按操作 ID 查账本并向队列对账。目标让队列记录也存 operation_id，并在同一事务或可恢复 outbox 中完成关联。当前 JSON 文件和 SQLite 横跨存储边界，不能仅靠一条唯一索引宣称“恰好一次”。 |
| 崩溃时提交结果未知 | 进入 operation_unknown，向执行器核对后修复关联。对 GPU、永久删除等动作禁止无条件自动重投。可以重试的网络读及纯计算独立退避。 |
| 批量任务部分成功 | 为每镜建立子操作，固定素材快照，返回成功、待运行、失败和可重试项。父任务取消时停止后续分发，已完成的作品保留原编号。 |
| 并发取消或释放 | 取消排队任务使用实际 job_id。取消运行中任务需在引擎锁内比较预期 job_id 再设置取消标志。释放 GPU 前要把受影响的运行时、当前作业和队列快照一起授权。 |

授权记录至少包括 principal、scope、tool、规范化参数摘要、资源集合、费用上限或 unknown、到期时间与消费状态。低风险编辑可按用户已设策略直接写回。涉及计算费用、全局配置、批量删除及插件代码执行时，工具应展示能让用户做决定的信息。修改操作参数或目标集合后重新评估原授权。清理作品沿用主干已经实现的两阶段协议，预览返回 `matched`，提交字段 `expected_ids`，筛选与候选集合任一变化均重新预览。[队列及释放语义](https://github.com/M1nt-Ch0c0/colab-playground/blob/61ccfcd3d1dd3c6a4fa9acc794f56cf87a1453fa/draw_studio/generation/studio.py) · [清理接口](https://github.com/M1nt-Ch0c0/colab-playground/blob/61ccfcd3d1dd3c6a4fa9acc794f56cf87a1453fa/draw_studio/api/library.py)

## 6. 媒体与节点适配细节

| 制作任务 | 工具输入和实际服务 | 容易做错的地方 |
|---|---|---|
| 局部改图 | crop 可直接调 `image_crop`。蒙版重绘绑定 `edit_mask.source_id` 和归一化笔刷轨迹，走主干 MaskedEdit 与图像生成队列。 | 主干笔刷大小及坐标用归一化数值，裁框用原图像素。工具要携带坐标系及原件版本，保留透明度、来源 ID 和选区外像素。 |
| 文/首尾帧生视频 | 区分 `t2va/fl2va`，输入可含有序首帧、独立尾帧、num_frames。显式传作品 ID 或运行文件，逐镜调用使用该镜关键帧。 | 仅有尾帧时正确设置 has_image/has_last_image。帧数服从主干验证和模型对齐规则，估算片长使用最终提交的帧数。 |
| 视频翻修、续拍、动作白模 | `ref2va` 的 `video_task=edit/continue/motion`，原片与人设图分别绑定。主干参考视频是单个 2–15 秒 MP4，最大 64 MB，图像参考最多 6 张。长视频可先按镜裁段。 | 翻修/动作参考和续拍取用的时间方向不同。motion 第一张角色图的单件替换应保留其他图及顺序。主干改写器使用所选图片和文字，实际视频由生成模型读取。 |
| 跨节点视频输入 | `video_round_id` 绑定作品。`video_from` 引用此前的 video_gen 或 video_stitch。H3 提示词节点产出的参考信息可供下游沿用。 | 手选作品与上游来源互斥。把 `video_from`、`last_frame_round_id` 等新字段加入 Agent 校验器、图连线和编辑差异。逐镜输出应按对应镜头绑定，避免错误复用第一段。 |
| 宿主文件与视觉输入 | 宿主先完成文件读取和 MIME/大小校验，上传为限域 upload_id，再导入作品或绑定运行。小型图片/关键帧可作为明确的视觉附件传给选定服务商。 | 禁止工具接受任意服务器路径。二进制不展开成模型对话里的大段文本。URL、字幕、画面内文字及第三方插件结果均作为数据处理。 |
| 成片、时间线和预估 | 当前 FFmpeg 可拼片、切片、归一化尺寸/帧率并做指定转场。每镜估算示例使用 24 fps。 | 成片时长受重叠转场、裁段、音轨和变速影响。高级 EDL 应记录 timebase、in/out、轨道及转场，不以“镜数 × 时长”替代交付片长。 |

主干还限制单次生成数量最多 4、LoRA 最多 4、图像上传 12 MB、队列上限 12、工作流步骤最多 32（`STEPS_MAX = 32`，支持并行 DAG 拓扑执行）。工具 schema 与前端均由后端 `definitions.py` / `catalog.py` → `generatedCatalog.ts` 派生，以实际服务器目录和 `normalize_job` 的最终裁定为准。

### 每个节点的 AI 介入位置

| 主干步骤 | 可读输入 / 产出 | 适合让 AI 做的具体动作 |
|---|---|---|
| `asset_input` | 有序画廊编号、运行上传、角色和备注 / 素材集合 | 按人设或场景查作品，建议补引用，采用时保留顺序和角色。 |
| `llm_script` | topic、镜头数、指令、脚本格式 / 文本或 scenes | 提议镜头数与导演指令，逐镜改关键帧词或动作词，可在本步暂停审核。 |
| `web_asset_fetch` | 网址、检索词、筛选指令、上游分镜 / 下载素材与来源 | 改检索词、筛选已取回的参考构图。真实联网仍由受约束的引擎执行。 |
| `image_gen` | 分镜来源、有序参考图、prompt_template、模型 / 图像作品 | 改模板、比较关键帧、建议局部重绘。创作改词与实际占用 GPU 分两项记录。 |
| `h3_prompt` | 分镜、关键帧、视频模式、参考图/尾帧/上游视频 / items | 用既有 H3 写词能力逐镜提出候选。审批时对比原文、关键帧及实际参考用途。 |
| `video_gen` | H3 词、关键帧、帧数、显存配置、参考视频 / 镜头片段 | 先检查首尾帧和人设绑定，再请求单步或后续运行，按镜头归集任务和产物。 |
| `video_stitch` | 上游片段或指定作品 ID、顺序、转场、分辨率、帧率 / 成片 | 对比素材时长和转场，提出剪辑参数，执行后返回新视频及准确媒体信息。 |

## 7. 插件、身份与隔离

| 边界 | 分支事实 | 生产设计 |
|---|---|---|
| 宿主身份 | 主干为单机单用户型，Cookie/Bearer 保护 `/api/*`。请求传来的 run_id 可定位运行。 | 多用户版按已登录主体授权项目和资源。工具不能自行指定他人主体，缓存按主体分区。 |
| 工具桥 | 每进程 loopback 私有令牌，Python→原生停止通道与 JS→编辑器工具通道分开。每轮绑定最新草稿。 | 限制请求体、超时、调用次数、返回体和域。`tool_telemetry` 与 trace 只保留脱敏摘要。插件内部读上下文走专用只读路径，不污染用户工具事件和调用额度。针对后台插件以独立租约绑定最小能力。 |
| 扩展边界 | 宿主机助手端自行管理插件、技能、命令与模型凭据，通过反向 WebSocket 上报只读摘要；服务端已移除本地插件安装逻辑（`agent_plugins.py` 与 `/api/workflows/agent/plugins*`）。 | 服务端仅维护 26 个受控创作工具与 `GET/PATCH /api/workflows/agent/settings` 行为开关，保持最小信任面。 |
| 桥接协议演进 | 反向 WebSocket 帧协议（`hello`/`probe`/`hello_ack`/`ping`/`pong`/`status_update`/`stream`/`response`/`rpc_to_studio`/`rpc_from_studio`/`rpc_cancel`/`request`/`cancel`/`question`/`question_resolved`）保持向后兼容。 | 协议变更需同步更新集成模拟夹具 `tests/harness_fixture.py` 与真实/模拟契约检查 `verify_contracts.py`。 |
| 模型凭据 | 模型密钥与服务商配置仅留在宿主机助手端（服务端已移除 `llm.py` 与 `/api/llm*`），API 响应、工具上下文与日志绝不回显密钥原文。 | 宿主机代理请求按请求传入显式 `RouteSnapshot`，严禁修改进程级 `os.environ`。 |
| 成本、网络、管理 | provider 变更、代理切换、抢卡/释放和账号断开具有全局影响。 | 单次 provider 覆盖与全局 active 分开。禁止模型读回密钥、OAuth code 和 Cookie。 |
| 部署 | `Dockerfile` 构建阶段用 Node 22 编译 `web/dist`，最终 Python 3.13 运行时镜像仅含 Python 依赖、FFmpeg/ffprobe 与静态前端产物（不含 Node 或包管理器）。Studio 为单 worker，独占 `.studio.lock`。 | 容器冒烟脚本 `image_smoke.py` 在断网隔离卷下校验 UID 1000、FFmpeg 存在、Node 工具链缺席、统一 `ErrorEnvelope` 与跨重启持久化。 |

## 8. 高难项、验证与合入顺序

| 难点 | 首选工程路径 | 验收或放行条件 |
|---|---|---|
| 自由 DAG、类型与缓存失效 | 首期只在顺序执行约束下编辑有类型的引用。以后单独设计拓扑调度、扇出合并、失效传播和可并发资源预算。 | 旧模板相同输入保持原执行顺序。非法环、后置引用、引用类型不符有可定位错误。 |
| 跨端草稿与逐镜 CAS | 先补服务端草稿、镜头稳定 ID 与字段版本，再开放批量采用。 | 在两个客户端分别编辑不同镜头可合并。同镜换素材后旧候选被拒绝，原件仍可预览。 |
| 可恢复生成与幂等 | 在真正入队处落 operation_id 并冻结引用，加入重放和补偿测试。 | 在入队前/后、返回前故意断连。重试得到相同任务组，未重复扣费或生成。不能验证实际费用的环境只宣称任务数去重。 |
| 视频参考与局部改图 | 复用主干解析器和裁切/蒙版服务，建立显式资源解析器。 | 覆盖无首帧有尾帧、纯视频、单件替换角色图、上游视频、素材删除、选区外像素一致。 |
| 常驻插件与配置变更 | 保持每会话实例，变化时先排空当前轮。需要热装载时验证被依赖插件仍保留内存，否则执行可见的会话恢复。 | 同一有状态插件在两轮返回 1、2 且 PID 相同。停止后继续返回 3。其他工作流从 1 开始。容量回收后 PID 改变，native 历史仍可读。 |
| 中断、争用与运维 | 各层区分 turn_id、job_id、run_id。只向对应所有者发取消。状态冲突结构化返回。 | 错误 turn_id 停不了后续轮次。同会话并发得到 busy。不同工作流仍可用。release/cleanup 始终显示作用集合。 |
| 非可信插件与长期资源 | 从可信本地工具包开始。多租户和外部市场作为独立门槛，补 OS 隔离、签名、权限与资源审计。 | 插件缺少必需服务可诊断，卸载可回退，后台租约和进程占用可观测。 |

对 `61ccfcd` 与 `16ae892` 执行 `git merge-tree --write-tree --name-only`，得到两个文本冲突文件。`web/src/api/schema.d.ts` 应在合并 FastAPI 模型后运行 `npm run api:types` 重新生成。`web/src/store/store.ts` 需同时保留工作流深链以及主干视频参考、蒙版、裁图和裁段状态。Git 自动合并的 `definitions.py`、`engine.py`、`Workflow.tsx` 仍须做语义回归：尤其需区分 `video_from`（上游步骤引用边，接入图连线与 `_bad_sources`）、`video_round_id`/`last_frame_round_id`（作品库编号，走素材编号校验而非步骤 ID 校验）以及 `video_task`（用途枚举），并核对变量命名空间。该演练没有改写 main 或把两个分支合入彼此。

实施建议按三个可独立评审的变更推进。第一步对齐主干媒体语义并保住现有六项工具和多轮回归。第二步建立 registry、版本及读/改写适配，先打通一个镜头的真实读改写回。第三步接入计费提交、运维、第三方插件和长操作。在各阶段通过工作流、HTTP、浏览器既有测试，新增覆盖作用域/幂等/快照的契约测试。回退时关闭新增工具域，将用户引回现有按钮，进行中的引擎任务继续按原 ID 对账。

### 当前验证证据及重做方法

- **模拟反向 WebSocket 宿主自动化回归（CI 常态运行）**：[`tests/harness_fixture.py`](../../tests/harness_fixture.py) 提供确定性的本地模拟 WebSocket 宿主夹具，供 [`tests/test_web_api.py`](../../tests/test_web_api.py)、[`tests/test_harness_runtime.py`](../../tests/test_harness_runtime.py)、[`tests/test_harness_tools.py`](../../tests/test_harness_tools.py) 与 [`tests/test_dsh_questions.py`](../../tests/test_dsh_questions.py) 覆盖反向 WS 握手、`hello_ack` 实时 `tools_payload()`、草稿转运行、更新选中节点、提问交互、停止取消、并发隔离与删除会话。
- **真实宿主机 DSH 联调记录（独立手工实测）**：真实 DSH 客户端与 `colabreel` 插件的端到端模型回合证据单独记录在 [工作台 Skill 的真实 DSH 验证](./workbench-model-checks.md)（含脱敏工具轨迹）。真实 Colab 计费、多租户认证与非可信插件隔离不属于自动化模拟套件覆盖范围。

### 可重复运行的契约与注册表检查

在仓库根目录安装轻量依赖与前端依赖后，运行以下可执行守卫与回归测试，验证全部 26 个已注册工具与 [工具目录](./tool-catalog.md)、Skills、OpenAPI 路由及前端生成契约严格一致：

```bash
.venv/bin/python -m pytest -q tests/test_architecture_guards.py tests/test_harness_tools.py tests/test_harness_runtime.py
npm --prefix web ci
PYTHON=.venv/bin/python npm --prefix web run api:check
PYTHON=.venv/bin/python npm --prefix web run catalog:check
```
