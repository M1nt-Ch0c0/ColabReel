# Workflow Harness 早期原型 Review 归档与落地决议

> **归档说明**：本文整理自早期原型分支 `codex/workflow-harness-wip` 的代码评审结论，并记录其在当前架构（反向 WebSocket `DshBridge` + 统一 `ErrorEnvelope` + 精简 Python 容器）中的最终落地方式。

## 关键评审项与最终决议

| 编号 | 早期原型发现 | 最终架构决议 |
|---|---|---|
| 1 | `add_step` 继承默认 `ref_sources` 导致空白工作流报错 | `add_step` 对继承默认值按上游类型过滤，显式传入非法引用继续报错；全面支持 `video_from` 与多输入 `clips_from: []` |
| 2 | 本地子进程取消、晚到 `idle` 与异常挂死 | 废除服务端本地子进程池，改由宿主机扩展经反向 WebSocket `DshBridge` 通信，并用 `TurnLease`、`TurnDeadline` 与单调时钟控制超时与取消 |
| 3 | 会话删除与活跃回合竞态（`forget()` 复活） | `HarnessSessions.deletion_guard()` 在锁内拦截新回合并返回 409 `session_busy`，延迟回调无法重建已删除的 `recent.json` 或 SQLite 行 |
| 4 | 共享本地 profile 目录被包管理器原地热改 | 彻底移除服务端本地插件安装逻辑与旧插件接口，模型与扩展能力统一由宿主机助手端维护；服务端路径工具收口至 `harness_paths.py` |
| 5 | 容器运行镜像携带 Node 工具链与全局代理环境变量漂移 | `Dockerfile` 仅在构建阶段使用 Node 22，最终 Python 3.13 运行时镜像无 Node 工具链；后端全面改用逐请求 `RouteSnapshot`（零 `os.environ` 写入） |
| 6 | 工具参数校验漏检 `NaN`/`Infinity`、列表元素类型与失效 `run_request` | `agent_tools.py` 与 Pydantic 请求模型统一拒绝 `NaN`/`Infinity` 与非法类型，编辑后自动复检 `run_request` |
| 7 | 示例计时插件回调污染工具徽章与配额 | 已永久移除旧示例计时插件与对应幽灵工具名，注册表由 `tool_schema.py:TOOLS`（26 项，经 `agent_tools.py` 导出）作为唯一事实源，并由 `tests/test_architecture_guards.py` 强制校验 |
| 8 | 浮窗历史倒序、Portal 绕过 `inert`、插件 Tab 设置耦合 | 历史按服务端时间线合并；拆解 `WorkflowAgent.tsx` 并将 `auto_confirm` / `auto_confirm_held_only` 保留在独立 `AgentSettingsPanel.tsx`（`设置` Tab） |
| 9 | 孤儿草稿目录与 SQLite 历史记录无 TTL 清理 | `Runtime` 小时级清理任务调用解耦后的 `HarnessStore.prune_expired()` 按保留期回收过期操作输入、提案、撤销记录、孤儿草稿与登录失败计数 |
| 10 | 7 路独立轮询并发开销、过程块扁平、手写 Markdown 表格与 15 文件 A07 文案豁免 | 统一收口为单通道重负载 SSE（`GET /api/events`，9 域 + `Last-Event-ID` + `reset`）；受控 `RunCoordinator` 杜绝单帧闪回；前端渲染有序富过程块（思考/计划/工具详情/宿主确认/追问/提案组/内联产出缩略图）并迁移至 `remark-gfm` 与站内同源图片白名单；清空全部 15 个工作流 TS/TSX 的 A07 豁免 |

## 持续守卫

所有上述不变量（请求模型强类型、统一 `ErrorEnvelope`、零 `os.environ` 写入、零本地化字符串控制流、事件循环与锁纪律、26 工具注册表一致、工作流全目录零豁免 A07 文案与 Token 约束、精简容器与文档红线）已固化进快速架构守卫套件 [`tests/test_architecture_guards.py`](../../tests/test_architecture_guards.py)。
