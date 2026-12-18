# dsh 嵌入 Studio 总体设计

**设计决定**　让浏览器和 dsh 成为同一个 Studio 创作引擎的两个客户端。**Harness 只负责界面内的创作与编排操作，运维与基础设施管理（抢/释 GPU、代理与服务商密钥、永久清理等）全部留在设置页，不进入 Harness。** 节点详情里的「AI 改写」直接调用领域服务，浮窗通过同一服务协作。服务端保管草稿、任务、会话和插件配置。dsh 专注理解意图、选择工具、组织多步创作。

> **当前生产架构（v1.4.0）**：所有助手/LLM 流量纯粹经宿主机 `colabreel` 插件的反向 WebSocket 隧道（`WS /api/workflows/agent/dsh/bridge`，实现见 `draw_studio/workflows/dsh_daemon.py`）连接工作台，服务端在 `hello_ack` 下发 26 个静态注册的创作工具（定义于 `draw_studio/workflows/tool_schema.py:TOOLS`，经 `draw_studio/workflows/agent_tools.py` 导出），并在全站以单通道重负载 SSE（`GET /api/events`，支持 9 大域推送、`Last-Event-ID` 环回与 `reset` 校准）取代 7 路独立轮询。配对方法见[部署说明](../deployment.md#连接-deepseek-harness)，工具清单见[26 项工具目录](./tool-catalog.md)。

本篇记录助手系统的能力边界、数据事实来源与演进决策。[26 项工具目录](./tool-catalog.md) · [详细设计](./detailed-design.md)

## 一次真实的制作过程

导演选中「月面行走」这一镜，请助手保留首帧和人物，改为低机位跟拍。浮窗把选中的项目、运行、镜头和字段一起发送。助手调用两段式 `studio_rewrite_prompt` 读取这一镜的关键帧、旧词和官方写作规范，再提交改写稿生成持久化候选提案卡。导演可以直接在界面采用（多张提案可一键全部采用），也可以先改两字。采用后，节点检查器经 SSE 实时同步同一字段的新版本。

接着导演说“其余月面镜头也这样处理，先给我预览一镜”。助手查出匹配镜头，实时输出可折叠思考块、执行计划卡与工具执行胶囊，对目标镜头批量提出改写，再按明确镜头提交一次生成。GPU 队列拥有任务，操作进度与产出缩略图通过 `GET /api/events` SSE 实时推送；关掉页面后已提交任务继续执行，重开时按操作 ID 与事件游标自动续接。

## 能力边界和现状

| 层 | 当前生产实现（v1.4.0） | 关键不变量与边界 |
|---|---|---|
| 界面与实时同步 | 实色/鸢尾紫创作工作台；单一共享 `EventSource`（`web/src/api/events.ts`）订阅 `studio`/`round`/`run`/`operation`/`proposal`/`question`/`exchange`/`composer`/`host` 9 大域，彻底取代 7 路独立轮询；有序过程块（思考/计划/工具/宿主确认/追问/Markdown 正文/提案组/内联产出操作卡）；`remark-gfm` + 站内同源安全图片白名单 + 舞台引用芯片。 | A07 对整个 `web/src/features/workflow/**` 实现零豁免全覆盖；可见中文全部归口 `agentCopy.ts`；绝不泄漏内部术语。 |
| 媒体与模型 | 图片导入/裁切/局部改图、MP4 导入/取帧/裁段、视频翻修/续拍/白模动作、首尾帧和逐镜上游视频。全栈模型/尺寸/帧率/卸载目录由 `model_registry.py` → `generatedCatalog.ts` 单一源派生。 | 向工具提供显式资源句柄、来源角色与顺序；任务入队时冻结素材快照。 |
| 编排与执行 | 并行 DAG 拓扑调度（`STEPS_MAX = 32`）、运行快照、七类步骤、审核暂停、继续/单步重试、逐镜稳定 `shot_id` + 字段级 CAS、幂等提交、FFmpeg 拼接。 | `WorkflowEngine` 与前端受控 `RunCoordinator`（`applyRunCoordinatorOverlays`）防止 SSE/刷新覆盖未保存或冲突中的本地编辑。 |
| 助手会话与富流协议 | 反向 WebSocket `DshBridge`（`dsh_daemon.py`）与 `HarnessSessions` 租约（`copilot.py`），支持 v1.4.0 富事件流（`thinking_delta`/`thinking`/`assistant_segment`/`plan`/`host_approval`/`blocks[]`）、`pending_question` 刷新恢复与 `prune_expired` 独立清理任务。 | 同上下文复用会话、并发冲突返回 409 `busy` / `session_busy`（统一 20 个 `ErrorEnvelope` 错误码）；同步 WS RPC 与 SQLite 均与事件循环隔离。 |
| 助手设置与扩展 | 宿主机插件上报 `skills`/`commands`/`builtin_tools`/`capabilities`/`host_approval`，服务端提供 `GET/PATCH /api/workflows/agent/settings` | 浮窗「设置」页（`AgentSettingsPanel.tsx`）管理 `auto_confirm` / `auto_confirm_held_only`；生产 Docker 镜像仅含 Python 3.13 + FFmpeg（零 Node/包管理器）。 |

应用 OpenAPI 完整路由见 [HTTP API](../API.md)，已注册的 26 个创作工具定义见 [`draw_studio/workflows/tool_schema.py`](../../draw_studio/workflows/tool_schema.py)（经 [`draw_studio/workflows/agent_tools.py`](../../draw_studio/workflows/agent_tools.py) 导出）与 [工具目录](./tool-catalog.md)。

## 引擎的主路径

当前静态工具目录按 5 个创作领域组织，共计 26 个工具（上下文与目录 2、工作流与运行 9、逐镜改写与运行控制 6、作品与媒体编辑 5、整理/预设/生成与队列 4），全部复用服务端草稿与逐镜字段版本（CAS）、冻结素材操作账本与反向 WebSocket 宿主桥接。[26 项工具目录](./tool-catalog.md)

```mermaid
flowchart LR
    UI["浏览器 · 画布 / 节点 AI / 浮窗"]
    DSH["dsh 会话 · 模型与插件"]
    Bridge["工具目录与调用适配"]
    Cmd["Studio 应用服务 · 校验、版本、授权、命令"]
    WF["WorkflowEngine · 步骤和审核"]
    Gen["Studio / Colab · 队列与算力"]
    Media["Store / 媒体服务 · 作品、参考图、FFmpeg"]
    Model["Providers / 改写服务"]
    State["持久状态 · 草稿、操作、运行、事件"]
    UI -->|"编辑、采用、发起工作"| Cmd
    UI -->|"会话与选中对象"| DSH
    DSH -->|"有类型的工具调用"| Bridge
    Bridge --> Cmd
    Cmd --> WF
    Cmd --> Gen
    Cmd --> Media
    Cmd --> Model
    WF --> Gen
    Cmd --> State
    WF --> State
    Gen --> State
    State -->|"快照与增量"| UI
```

保留单进程 FastAPI 与数据卷单写者。HTTP 路由和 dsh 适配器调用相同的 Python 应用服务，再由现有 `WorkflowEngine`、`Studio`、`Store`、`Providers`、代理与 Colab 服务执行。绕过应用服务直接碰底层文件会遗漏锁、取消状态或快照语义。新增的操作账本与事件表可以复用 SQLite。现有运行 JSON、媒体文件及工作队列在其原有所有者下渐进迁移。[运行时生命周期](https://github.com/M1nt-Ch0c0/colab-playground/blob/61ccfcd3d1dd3c6a4fa9acc794f56cf87a1453fa/draw_studio/runtime.py) · [运行引擎](https://github.com/M1nt-Ch0c0/colab-playground/blob/61ccfcd3d1dd3c6a4fa9acc794f56cf87a1453fa/draw_studio/workflows/engine.py)

### 工具怎样进入模型

1. **启动静态注入，不做日常两跳发现。** 面向 DeepSeek 等通用模型，工作台在反向 WebSocket `hello_ack` 握手时一次性下发全部 26 个静态注册创作工具，模型第一轮即可直接调用；不再使用两跳动态工具发现。切换画布、节点或镜头时只更新本轮上下文，不重启连接，也不在会话中途改写工具表。
2. **26 个高内聚创作工具（零运维工具）。** 全部已注册工具仅覆盖界面内创作能力（工作流/节点/变量、逐镜改写与采用、素材/参考图/媒体加工、独立生成与队列控制、预设管理），与 `tool_schema.py:TOOLS` 及 [工具目录](./tool-catalog.md) 严格一致。固定工具顺序、描述和 schema 序列化，以稳定命中前缀 KV Cache。
3. **高成本动作确认执行，运维能力不入 Harness。** 抢/释 GPU、代理与服务商密钥 CRUD、Colab OAuth、永久清除等运维动作不向模型开放。涉及 GPU 生成或工作流运行的创作动作，通过操作账本冻结参数与素材快照后由用户在界面一键确认执行（或在助手设置显式开启 `auto_confirm` / `auto_confirm_held_only`）。
4. **本地轻量 Telemetry 与离线 Eval 闭环。** 25–30 只是起测规模，不设死红线。发版前用离线用例集在目标 DeepSeek 部署上对照评测，上线后在本地记录脱敏的工具/`op` 失败率、同轮重试修正、提案拒绝/撤销及缓存命中数，据此决定是否将高错率 `op` 拆成独立顶层工具或补充 Prompt 范例。
5. **单步按钮和 Agent 共用领域服务。** 已有图像、视频改写、本地媒体加工、H3 参考角色、队列重试均保留原调用契约。二进制内容走附件通道，工具返回资源 ID、简述、版本及必要的已授权视觉输入。

### 谁保存什么

| 数据 | 事实来源 | 断开页面后的语义 |
|---|---|---|
| 草稿、变量、节点位置、输入边、镜头及字段版本 | 目标为服务端草稿仓库。分支已保存的运行草稿在服务器，首次保存前的模板预览仍在 React。 | UI 显示保存中/已保存。已保存的状态可由 Agent 使用，未上传本地文件仍需原浏览器完成上传。 |
| 光标、缩放、当前镜头、蒙版笔触、播放头 | 当前标签页提供的选择，附项目、原件 ID 和版本。需要作为工具输入时转换为不可变句柄。 | 只沿用用户最后确认的选择。签名、版本或来源不匹配时提示重新选择。 |
| 运行、作业、上传件、作品、引用快照 | WorkflowEngine、Studio 队列和 Store。生成引用绑定到提交时的文件及顺序。 | 已提交任务由后台继续。生成状态与对话连接的生死独立。 |
| 已装插件、配置、原生会话、简短对话显示记录 | 每个 Studio 数据卷的私有 dsh 目录。原型持久化 native session，界面可回读最近 24 条成功交流。 | 刷新能接回会话。正常轮次保持插件内存。换进程时恢复历史，进程内对象由插件重建。 |
| 授权、操作账本、事件游标 | 目标为服务端持久层。主干已有单用户 Cookie 或 Bearer 登录。 | 过期授权需重新取得。多用户场景需增加 principal、workspace 与 ACL 三者的绑定。 |

## 会话和插件的产品约定

一个已保存工作流默认关联一个编排会话。未保存草稿有独立 request_id，保存后使用同一 ID 派生的 run_id。不同镜头只是同一会话的新上下文。普通发消息、收起浮窗和刷新页面都会继续使用活动实例。点停止取消当前轮，轮次结束后解除工具对编辑器的绑定。对话级停止、终止工作流和释放 GPU 分别显示各自作用对象。

服务端不再在本地维护 `dsh` 子进程池或包管理器 profile 目录；模型会话由已配对的宿主机 `colabreel` 扩展经反向 WebSocket 隧道 `WS /api/workflows/agent/dsh/bridge` 承接。服务端通过 `HarnessSessions` 的 `TurnLease`（`copilot.py`）和 `DshBridge`（`dsh_daemon.py`）负责每轮注册、并发冲突检测（`409 busy` / `409 session_busy`）、取消传播与事件流持久化；私有路径辅助函数位于 [`draw_studio/workflows/harness_paths.py`](../../draw_studio/workflows/harness_paths.py)。[会话实现](../../draw_studio/workflows/copilot.py) · [桥接实现](../../draw_studio/workflows/dsh_daemon.py) · [编辑器桥](../../draw_studio/workflows/agent_bridge.py)

服务端只暴露 26 个静态注册的创作工具与结构化 HTTP 设置接口（`GET/PATCH /api/workflows/agent/settings`），不在容器或服务端运行任何 Node 工具链；插件安装与模型密钥管理完全留在宿主机助手端，与 ColabReel 服务端保持清晰的信任边界。

## 实施决策与验收门槛

| 阶段 | 交付物 | 最小验收与退路 |
|---|---|---|
| P0 基础与同一份草稿 | 主干对齐、会话池、静态粗粒度工具包、可配置窗口与输出预算、服务端保存、版本条件、本地轻量 Telemetry、浮窗与节点 AI 共用改写。 | 同一插件连续两轮计数递增，刷新后可继续。目标 DeepSeek 实测对照（两跳 / 平铺 / 归并）验证写回正确率与缓存命中。手改一镜与 Agent 编辑另一镜均保留，同镜输入已变时出现可操作冲突。可单独关闭 Agent 入口，手动编辑仍使用主干服务。 |
| P1 媒体与真实提交 | 逐镜 ID、引用快照、蒙版句柄、提案采用、渲染命令幂等与任务回读。 | 一次授权只创建一组 job_id。重连查回原任务。翻修、续拍、白模模式各用正确的原视频及参考图。局部改图保留选区外像素。 |
| P2 运营和插件 | 清理与释放预览、账号/密钥交接、能力授权、版本化插件目录、依赖检查、可信包回退。 | 预览集合变化拒绝批量清理。日志、Telemetry 与模型上下文不含凭据。停用或升级插件不踩坏活跃进程依赖，支持回到已知可用版本。 |
| P3 剪辑内核 | 持久时间线与依赖失效。条件分支、并行调度在有明确制作任务时单独立项。 | 单镜变化可定位受影响输出。裁段和转场的总长可用 FFprobe 对照。重复合成可追溯到相同输入修订。 |

进入实现评审前，需要产品明确三个默认值。其一是项目是否允许有配额上限的自动预览，其二是长期运行插件是否可占用保留进程，其三是可供安装的插件来源。建议先沿用当前用户点击运行、同卷独立配置和可信包目录。设计细化了每项选择的授权、资源及恢复成本。[详细设计与验证矩阵](./detailed-design.md)
