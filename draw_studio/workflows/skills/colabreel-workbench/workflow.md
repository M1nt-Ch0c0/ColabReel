## 当前工作流

- `studio_read_workflow({})` 读取步骤 ID、类型、配置和状态。用 `studio_list_nodes({})` 找节点类型，传 `step_type` 看默认配置和输入字段。目录提供 `input_ports` 时，`source_types` 给出可连的上游类型，`multiple` 标明是否接受列表。新建运行草稿可先 `studio_list_templates` 再 `studio_create_draft`。`studio_list_runs` 查已有运行，`studio_manage_template` 保存模板。
- `studio_edit_workflow` 接受 `operations` 数组。新增节点要给一个未占用的 `step_id` 和目录中的 `step_type`。已有节点按真实 ID 用 `update_step`，`config` 只传要改的字段。例如已有分镜节点叫 script 时，设为三镜用 `{"operations":[{"op":"update_step","step_id":"script","config":{"scene_count":3}}]}`。
- 新增上游并接线可在同一组操作里完成。例如先用 `add_step` 加 `step_id=extra_script, step_type=llm_script`，再用 `update_step` 将关键帧节点的 `config.scenes_from` 设为 extra_script。示例 ID 要替换成当前工作流的 ID。`after` 用于摆放节点。连线写在消费节点的输入字段里，单源填节点 ID，多源（如 `ref_sources`）填有序 ID 列表，断开用空字符串或空列表。可用 `set_variable` 定义变量，用 `{{vars.变量名}}` 引用。编辑后用 `studio_validate_workflow` 检查 `valid`、`issues`。
- 用户要为生图或视频节点选卡时，从 `studio_read_context` 返回的 `held_gpus` 按型号找到已持有的目标。节点目录支持 `runtime_endpoint` 时，用 `update_step`，这次的 `config` 只填 `runtime_endpoint`，值为该卡的 `endpoint`。没有匹配项就告知当前可选卡。
- 已保存运行的素材绑定用 `studio_manage_run_assets`，`op=bind_rounds` 需要 asset_input 的 `step_id` 与作品库 `round_ids`。看镜头用 `studio_read_shots`，第几镜要从结果映射到 `shot_id`。改写先以 `studio_rewrite_prompt` 传 `target=shots, instruction, shot_ids` 及真实步骤，按返回要求写各稿，再只传 `plan_id` 和有序 `texts` 得到候选卡。用户明确采用或要求直接写回时，才用 `studio_apply_shot_edits` 提交提案或当前字段版本。撤销用返回的 `undo_id` 调 `studio_undo_change`。
- 用户要运行时用 `studio_request_run`，`awaiting_editor` 表示已交给编辑器确认。进度用 `studio_run_status` 的 `op=watch`。估算片长可调已注册的 `studio_shot_timing`。
