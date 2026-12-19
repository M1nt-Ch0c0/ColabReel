# ColabReel 助手工具目录（26 个已注册工具）

本文档与后端唯一事实源 [`draw_studio/workflows/tool_schema.py`](../../draw_studio/workflows/tool_schema.py)（`TOOLS`，经 [`draw_studio/workflows/agent_tools.py`](../../draw_studio/workflows/agent_tools.py) 导出）严格对齐。

- **交付方式**：宿主机 `colabreel` 插件通过反向 WebSocket 隧道 `WS /api/workflows/agent/dsh/bridge` 连接 ColabReel，服务端在 `hello_ack` 帧中通过 `tools_payload()` 动态下发全部 26 个工具的 JSON Schema；不再依赖本地 `dsh` 子进程、`pnpm` 安装器或已退役的旧插件端点。
- **能力边界**：助手只负责画布与创作台内的创作与编排动作。运维与基础设施能力（Colab 抢卡/释放/OAuth/HF Token、空闲超时、LLM 服务商密钥 CRUD、出口代理 CRUD、永久清除与批量空间清理）留在设置页和作品库弹窗，不向模型暴露。
- **已退役项**：原原型示例插件 `shot-timing`、`agent_plugins.py`、`/api/workflows/agent/plugins*` 及 `/legacy`、`/login`、`/logout` 已永久移除。

---

## A. 上下文与目录（2）

| 工具 | 作用 | 关键参数 | 说明 |
|---|---|---|---|
| `studio_read_context` | 读取当前工作区、工作目标、工作流摘要、选中节点/镜头、创作台草稿与参考槽 | 无 | 始终返回 `held_gpus`、`target`、`agent_settings` 与当前修订号（创作台模式 `workflow` 为 `null`） |
| `studio_get_catalog` | 查询合法模型、视频工作流、卸载模式、H3 精度/帧数对齐、ComfyUI、上下界与节点目录 | `section`, `sections` | 支持 `section="all"`、`sections[]` 批量查询或省略参数取全部分区；投影 `size_presets`、`h3_precisions`、`frame_alignment`、`frame_presets`、`video_tasks` 与工作流上限 |

## B. 工作流、模板与运行（9）

| 工具 | 作用 | 关键参数 | 说明 |
|---|---|---|---|
| `studio_list_templates` | 列出内置与自定义工作流模板 | 无 | 返回模板 ID、名称、简介与 `steps` 步骤拓扑摘要 |
| `studio_manage_template` | 保存或删除自定义模板 | `op` (`save`\|`delete`), `template_id`, `name`, `description` | 支持覆盖 `name`/`description`，自动剥离运行局部 `asset_files`，保护内置模板 |
| `studio_list_runs` | 查看工作流运行记录与草稿 | `limit` | 返回状态、进度与成片摘要 |
| `studio_create_draft` | 从模板、工作流定义或当前草稿创建运行记录 | `template_id`, `definition`, `topic`, `request_id` | 支持 `request_id` 幂等创建；未保存草稿省略 `request_id` 时复用 `draft_id` 并承接当前会话与活动编辑视图 |
| `studio_read_workflow` | 读取当前工作流（或指定 `run_id`）的主题、变量、步骤、选中节点与运行状态 | `run_id` | 有界返回步骤配置与状态；传入 `run_id` 支持跨工作区只读查看 |
| `studio_list_nodes` | 列出可编排节点的默认配置、端口与合法选项 | `step_type`, `step_types`, `detail` | 空参数 `{}` 一次返回全部 7 类节点完整定义（含 `name`/`config_options`/`config_notes`）；支持单选/多选及 `detail="summary"` |
| `studio_edit_workflow` | 用 `operations[]` 原子编辑草稿（最多 64 项） | `operations` | 已保存运行立即落盘（`state="saved"`）；支持 `set_description`/`rename_workflow.description` 同步副标题；`name`/`enabled`/`pause_after`/`position` 放顶层；校验 H3 `num_frames` `17*n+5` 对齐 |
| `studio_validate_workflow` | 预检当前草稿（或指定 `run_id`）的连线、素材、变量引用与 H3 帧数对齐 | `run_id` | 检查上游端口类型、环、未解析变量、`num_frames_unaligned` 及 `h3_prompt`/`video_gen` 帧数不一致警告；传入 `run_id` 支持跨工作区只读预检 |
| `studio_manage_run_assets` | 查看、绑定或移除素材，按镜头采用和取消作品，采用已审核的分镜 | `op`, `run_id`, `step_id`, `round_ids`, `filename`, `shot_id`, `round_id`, `if_output_version`, `if_review_version` | 逐镜采用前用 `list` 读取身份和版本，仅可选用同类作品。明确保留旧分镜时以 `accept_review` 提交审核版本 |

## C. 逐镜读写、改写与运行控制（6）

| 工具 | 作用 | 关键参数 | 说明 |
|---|---|---|---|
| `studio_read_shots` | 读取 `llm_script` 或 `h3_prompt` 步骤的分镜与字段版本 | `run_id`, `step_id` | 返回稳定 `shot_id`、`generation`、`field_versions` 与关联素材 |
| `studio_rewrite_prompt` | 读取素材/写作要求并提交逐镜或创作台改写候选 | `target`, `run_id`, `step_id`, `shot_ids`, `field`, `instruction`, `reference_round_ids`, `plan_id`, `texts` | 两段调用：先读写作素材拿到 `plan_id`，再提交改写稿生成持久化提案卡 |
| `studio_apply_shot_edits` | 按提案或镜头字段版本写回修改 | `proposal_id`, `run_id`, `step_id`, `atomicity`, `edits` | 字段级 CAS 并发保护，返回 `undo_id` 与冲突详情 |
| `studio_undo_change` | 撤销指定的镜头改动 | `undo_id` | 校验当前字段版本后执行单次撤销 |
| `studio_request_run` | 请求启动、继续或单步重试工作流 | `step_id`, `single_step`, `auto_confirm` | 若用户在助手设置开启 `auto_confirm`（且满足 `auto_confirm_held_only`），可直接启动 |
| `studio_run_status` | 查看运行进度/日志、阻塞等待变化或取消指定运行 | `op`, `run_id`, `log_offset`, `wait_until`, `timeout_ms` | `watch` 支持阻塞等待变化并在用户取消时返回 `turn_stopped` |

## D. 作品库、参考图与媒体编辑（5）

| 工具 | 作用 | 关键参数 | 说明 |
|---|---|---|---|
| `studio_find_assets` | 按关键词、编号、时间、类型或收藏检索作品库 | `query`, `kind`, `starred`, `round_ids`, `created_after`, `created_before`, `offset`, `limit` | 返回有界作品摘要 |
| `studio_inspect_asset` | 读取单件作品的尺寸、时长、来源和生成参数 | `round_id` | 保留编号前导零与白名单元数据 |
| `studio_edit_media` | 裁图、视频取帧或视频裁段 | `op`, `round_id`, `x`, `y`, `width`, `height`, `position`, `time_s`, `start_s`, `end_s`, `mute` | 复用宿主机 Pillow / FFmpeg 媒体服务 |
| `studio_prepare_mask` | 保存归一化蒙版笔迹或打开画笔选区 | `source_id`, `strokes` | 返回 7 天有效的 `mask_id` |
| `studio_references` | 读取或调整首帧、尾帧、视频与有序参考图槽 | `op`, `slot`, `round_id`, `reference_id`, `append` | 支持末尾追加与按 `reference_id` 原位替换 |

## E. 整理、预设、独立生成与任务队列（4）

| 工具 | 作用 | 关键参数 | 说明 |
|---|---|---|---|
| `studio_library_actions` | 收藏、移入回收站、查看回收站或恢复作品 | `op`, `round_id`, `starred`, `offset`, `limit` | 不开放永久删除或批量空间清理 |
| `studio_presets` | 列出、保存、删除参数预设或解析 ComfyUI 链接 | `op`, `kind`, `preset_id`, `url`, `preset` | 复用唯一后端 `hf_links.py` 解析器 |
| `studio_generation` | 编辑创作台草稿、预检参数或创建生图/生视频操作卡 | `op`, `idempotency_key`, `auto_confirm`, `retry_once`, `spec` | `spec` 覆盖 `GenerationSpec` 全部字段（含 `negative`、`h3_precision`、`video_task` 含 `images`）；按 `idempotency_key` 去重并冻结参考素材快照；支持审批制、自动确认与失败重试一次 |
| `studio_jobs` | 查看、筛选、等待、取消或重开/重试任务与操作 | `op`, `job_id`, `operation_id`, `limit`, `offset`, `status`, `wait_until`, `timeout_ms`, `auto_confirm` | `retry` 支持在助手开启自动确认时传 `auto_confirm=true` 直接重试（未开启时返回结构化拒绝原因）；`cancel` / `retry` 遵守无锁阻塞 I/O 纪律 |

---

## 控制面、实时通道与错误契约

- **助手控制面**：位于 `/api/workflows/agent/*`（完整路由见 [`docs/API.md`](../API.md#创作助手接口)），包括对话流 `/turn`（支持 v1.4.0 有序过程块 `thinking_delta`/`thinking`/`assistant_segment`/`plan`/`host_approval`/`blocks[]`）、会话管理 `/sessions`、对话与时间线 `/conversations/{key}*`（含 `pending_question` 恢复）、助手设置 `GET/PATCH /settings`（`auto_confirm` / `auto_confirm_held_only`）、反向 WebSocket 桥接 `WS /dsh/bridge` 与状态 `GET /dsh`（含 `capabilities` 与 `host_approval`）、提案与撤销 `/proposals/*` `/undo/*`、操作账本 `/operations/*`、蒙版 `/masks/*` 及遥测 `/telemetry`。
- **单通道实时推送**：全站由 `GET /api/events` SSE 统一广播 `studio` / `round` / `run` / `operation` / `proposal` / `question` / `exchange` / `composer` / `host` 9 大域，支持单调 `seq`、`Last-Event-ID`（`?since=`）环回与 `event: reset` 全量校准。
- **错误契约**：所有 `/api/*` 非 2xx JSON 响应统一返回 `ErrorEnvelope`（`{"error": "...", "code": "...", "details": {}}`，共 20 个结构化错误码）；宿主机未连接时返回 HTTP 409 `host_disconnected`，活跃会话并发删除返回 HTTP 409 `session_busy`。
