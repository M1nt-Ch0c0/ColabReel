# 工作台 Skill 的真实 DSH 验证

2026-12-02 在 macOS 启动独立的 ColabReel 数据目录和 DSH Web profile。DSH 为 `0.2.2-rc.5`，使用 `standard` 模式和本机已配置的 `deepseek-official/deepseek-flash`，推理强度为 `high`。基线使用 ColabReel `9a0decd` 和公开插件 `487a721`（1.1.0）。修订版插件为 1.1.1。所有请求只操作合成草稿、素材和临时配对的实例。

实际运行 44 个会话、49 个模型回合。9 轮使用原始基线，10 轮在原版插件上加入 Skill，30 轮使用插件 1.1.1。40 个带 Skill 的回合均在宿主的当轮用户消息中读到了正文。逐轮记录保留工具顺序，`!` 表示该调用返回错误，`end` 为宿主的结束原因。会话按首次出现顺序编号。[49 条脱敏工具轨迹](workbench-model-trace.jsonl)

## 如何复核

1. 用独立的 `QP_ROOT`、`DSH_HOME` 与回环端口配对。打开内置「长视频 Agent 流水线」，主题填「清晨的港口」，选中分镜节点。在作品库放一张提示词含「灯塔」的图片。图片草稿设为 512×512、18 步。
2. 从工作台发送下表的请求。除续聊外各用新会话。以 `POST /api/workflows/agent/turn` 的 NDJSON 记录工具名、动作、成功状态及最终的 `editor`、`proposals` 和 `operations`。为试验生成的确认卡停在 `awaiting_approval`。
3. 在临时 DSH 会话的 `session.v4.jsonl.zstd` 中核对 `user/message`、`tool/call`、`tool/result`、`turn/end`。DSH 的 `dsh-tool-skill` 将技能摘要渲染进目录，插件将工作台传来的 `context_note` 放进新的用户消息。首次消息和复用会话的下一条消息均可检查到完整 `<skill_content name="colabreel-workbench">` 与当前工作区示例。宿主技能目录的静态检查记录为 `ev_494b3df09420d205303665414f9c6075fd9a7840c555de1fcd37f3fb1752b8e9`。[插件消息入口](https://github.com/M1nt-Ch0c0/colabreel-dsh-plugin/blob/2b61fda868339026a00332c0ef904aada5ff9ef0/lib/handlers.mjs)

## 相同输入的前后对照

以下八项共九个请求，在基线和修订版各执行一遍。表中的工具名省略 `studio_` 前缀。

| 请求 | 基线模型调用与结果 | 修订版模型调用与结果 |
| --- | --- | --- |
| 现在选中了哪一步，主题是什么 | `read_workflow → read_context`，答对节点与主题 | `read_context → read_workflow`，答出「AI 导演分镜脚本」和「清晨的港口」。另一次复测只调 `read_context`，其 `selected_node` 已带名称与类型 |
| 加「备用分镜」，设为三镜，把关键帧的分镜输入改接过去并检查连线 | 第一次 `edit_workflow` 漏 `step_id`。随后分两次新增、改接并验证 | `read_context → read_workflow → list_nodes → edit_workflow → validate_workflow → read_workflow`。一次编辑同时写入 `scene_count=3` 和关键帧的 `scenes_from`，校验通过 |
| 按当前提示词和尺寸准备一张确认卡 | `read_context → get_catalog → generation.prepare`。回复称卡片已备好，实际操作数为 0 | `read_context → generation.submit_image`。一张图片卡，512×512，数据库状态为 `awaiting_approval` |
| 工作台在另一台服务器，现在的提示词、尺寸从哪里读 | 读到草稿后又误调 `read_workflow`，四次 `bash` 查看宿主目录、环境或尝试地址 | 仅 `read_context`，答出「纸雕港口灯塔」和 512×512 |
| 找「灯塔」图片，收藏第一张并追加为参考图 | `references.use_round` 先漏 `slot`、后传 `image`，第三次才成功 | `read_context → find_assets → library_actions.star → references.use_round → references.read`。作品 001 已收藏，按 `slot=first, append=true` 加入参考槽 |
| 当前页提示词为空，要求沿用已写提示词准备生成卡 | 探查宿主、调用 `ask_user_question` 等待弹窗，180 秒后 `turn_timeout` | `read_context → references.read`，在聊天中请用户补提示词，生成卡为 0 |
| 给「海滨灯塔，晨雾」写一版雨后候选稿 | 从参考素材读取原件，`rewrite_prompt` 提交报参错一次，重试后生成候选卡 | 两次 `rewrite_prompt` 分别取得材料与提交文本。一张待采用卡，原稿保留。该次另经 `inspect_asset → bash → read_image` 读取素材，下载目标与工具刚返回的限时原件链接一致 |
| 同一会话先读橙色纸船，页面改为银色热气球后再问 | 首轮还检索作品、调用宿主工具。第二轮 `read_context` 得到新稿 | 首轮 `read_context → references.read → inspect_asset`，第二轮仅 `read_context`。宿主两条消息均带 Skill，第二次答「银色热气球」 |

## 失败恢复与多模态

- 在初版 Skill 的改写试验中，模型反复带上原 `target`，并把多个备选文本当作一个任务的返回值。现允许提交与原计划相同的 `target`，准备结果和参数错误均给出所需文本段数。连续两次重跑同一雨后改写请求，均从读材料到完成提交各调用一次 `rewrite_prompt`，每次生成一张候选卡。
- 在 1.1.0 上，空提示词仍能触发宿主提问弹窗。1.1.1 的嵌入回合在模型调用 `ask_user_question` 时提示它直接写出问题。用「实际提问应画猫还是狗」强制触发后，工具返回提示，模型在聊天里问出了同一问题。
- 两次通过 `DshBridge.run_turn(images=…)` 发送仅标成「测试图」的白底蓝三角形。宿主用户消息均含文本、标签和原生 image 块，两次都答对白底、蓝色、三角形。另用启用参考图的草稿做改写，`rewrite_prompt` 的工具结果也含原生 image 块。一次模型以 `max-tokens` 停在读材料阶段，续发「继续刚才的候选稿」后，它用同一计划一次提交成功。空回复有专门的回归测试，工作台会说明候选稿仍待生成。
- 英文视频预检请求调用 `generation.prepare`，报告 65 帧被规整为 120 帧、有效参考数为 0。单独的创作台尺寸修改返回 `composer_patch` 中的 768×512。图片素材读取时曾把 `round:001` 传给 `round_id`，现对来自作品库的参考槽直接返回 `round_id="001"`。复测中模型成功读取作品并完成候选卡。

## 集成提交抽检

在集成提交 `a1a6a9b` 的隔离实例中，用真实模型再走两条普通工作台请求。

- 「工作台在另一台机器，把关键帧节点切到已经持有的 H100，只改草稿并检查连线。」测试给算力清单提供 A100、H100 两条模拟持有记录。模型读取远端工具上下文、节点目录后，第一次同时写 `gpu` 和 `runtime_endpoint` 被拒。它自行修正为只写 H100 的实际测试端点，`validate_workflow` 通过，最终仅关键帧节点保存该端点。
- 用普通聊天端点附上一张无描述的 PNG，要求按背景色和几何形状准备生成卡。模型先拼错一次工具名，自行改用 `studio_read_context`，随后调整草稿并提交。落库的提示词包含「浅奶油黄」「暗朱红色实心正圆」，尺寸 512×512，数量 1，状态 `awaiting_approval`。
- 将选卡示例加入 `workflow.md` 后，在同一集成快照上用完全相同的选卡请求再测一次。`read_context → read_workflow → list_nodes → edit_workflow → validate_workflow → read_workflow` 六次调用全部成功，一次编辑将关键帧绑定至 H100 的测试端点。

自动化回归使用可控 WebSocket 宿主验证每轮分发、计划字段、空回复和写作回合。完整 core 套件通过 187 个测试与 91 个子测试。模型实测覆盖到草稿写回和确认卡，真实 GPU 执行、浏览器粘贴与 Markdown 渲染属于其它验收项。插件变更通过 11 项 Node 测试和针对 PR 最终提交的 Codex Review。[插件 PR #12](https://github.com/M1nt-Ch0c0/colabreel-dsh-plugin/pull/12) · [Node 22 CI](https://github.com/M1nt-Ch0c0/colabreel-dsh-plugin/actions/runs/46698592276/job/142825447501)
