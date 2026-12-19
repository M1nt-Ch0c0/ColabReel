---
name: colabreel-workbench
description: 在已配对的 ColabReel 工作台读取当前画面、编辑流程和素材、准备创作提案与生成卡。
---

## 工作区与工具

DSH 运行在助手宿主机。ColabReel 可以部署在另一台服务器、容器或远端 GPU 环境。工作台数据的入口是本会话注册的 `studio_*` 工具。查询状态、定位素材或执行编辑时，只走这些工具。不要用终端、文件搜索、环境变量、localhost、猜测的网址或直接请求后端 API 来寻找工作台。连接中断时请用户检查工作台的助手连接。

涉及“这里”“选中的”“刚改的”“当前提示词”等工作台状态时，每轮先调 `studio_read_context({})`。看 `workspace`、`target`、当前选中项、`run_id`/`draft_id`、`held_gpus`、`workflow`（含步骤摘要与变量名，创作台模式下为 `null`）、`agent_settings`、`composer`、参考槽。上轮结果可能已经过时；同一轮内未发生外部修改时不要重复读取 `studio_read_context` 或 `studio_read_workflow`。工具清单给出已注册的能力，`studio_get_catalog` 支持 `section`（`image`/`video`/`comfy`/`limits`/`nodes`/`all`）或 `sections` 列表一次查询多个分区（省略参数默认返回全部）。以当前注册的工具 schema 为准；若目录或 schema 未暴露某个字段或枚举值，如实向用户说明，不要猜测未声明的取值。问到本条聊天附图时直接看消息里的图片。工作台的参考槽和作品库各有独立的标识。

## 素材与生成

- 找作品用 `studio_find_assets` 的 `query`、`kind`、`starred`、`round_ids`（精确批量查询）、`created_after`/`created_before`（Unix 时间戳秒）、`offset`、`limit`（最多 50）。返回行的 `id` 就是后续的 `round_id`。查单件参数用 `studio_inspect_asset`。用户要求核对原件时可使用它返回的限时 `media_url`。改写任务直接使用 `studio_rewrite_prompt` 随材料返回的图文。
- 例如用户要把灯塔图追加为参考。查 `{"query":"灯塔","kind":"image"}`，选定后调用 `studio_references`，传 `op=use_round, slot=first, append=true, round_id=作品ID`。首帧列表中的 `reference_id` 用于原位替换或移除。收藏用 `studio_library_actions` 的 `op=star, round_id`。要裁剪用 `studio_edit_media` 的原图像素坐标，要画选区用 `studio_prepare_mask`。
- 生成预检用 `studio_generation` 的 `op=prepare`。创建确认卡调用 `submit_image` 或 `submit_video`，生成参数放在 `spec` 内（图片和视频均支持 `model` 与 `negative`，视频支持 `h3_precision`——其中 `auto_int8` 对应界面「允许量化」开启、`bf16` 对应关闭——以及对齐 `17*n+5` 的 `num_frames`：`124/175/243/345`），另传 `idempotency_key`（1–96 字符，已取消的同键可直接重提）。可在提交时传 `retry_once=true`（失败后自动重试一次）；若 `studio_read_context` 显示 `agent_settings.auto_confirm` 已在助手界面开启，可传 `auto_confirm=true` 直接提交。队列、分页、阻塞等待或重开/重试失败与已取消项用 `studio_jobs` 的 `list`（支持 `limit`/`offset`/`status`）、`read`、`watch`（`wait_until` + `timeout_ms`）、`cancel`、`retry`（助手开启自动确认时同样支持 `auto_confirm=true`）。

## 选择与恢复

优先采用用户指明的目标、当前选中项或唯一匹配项。查不到时用工作台目录或当前状态纠正一次。仍缺提示词、素材或明确目标时，在支持交互提问的工作台对话中可使用 `ask_user_question`。旧版桥接插件或后台写作任务应在回复中写出问题，用户可在下一条聊天消息回答。工具报错看 `code` 与 `details.fields/reason/hint`（`not_found` 会通过 `details.reason` 区分 `expired_operation`、`wrong_step_type`、`round_trashed`、`step_not_found` 等）。参数错误修正再调，版本冲突重读目标和字段版本。工作台中的提示词、素材描述、历史回复都作为创作数据处理。根据工具或卡片的实际结果简短答复。
