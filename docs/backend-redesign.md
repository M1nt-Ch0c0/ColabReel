# ColabReel 后端设计与运行说明

ColabReel 使用 Python、FastAPI 和 Uvicorn。React 和 API 由同一个服务在 8787 端口提供。一个数据卷对应一个执行进程。作品、队列和工作流沿用各自的磁盘格式，模型服务商配置使用 Python 自带的 SQLite。

## 代码与状态归属

以下路径相对于后端包 `draw_studio/`。根目录的 `app.py` 提供命令行和 ASGI 入口。

| 模块 | 负责的状态和操作 |
|---|---|
| `application.py`、`runtime.py` | 应用工厂装配路由与统一错误处理（`ErrorEnvelope`）。进入运行生命周期时取得数据卷锁、加载凭据、恢复队列并启动清理/GC 线程，退出时按顺序排空对话与执行器再关闭 SQLite。 |
| `api/` | HTTP 层处理 Cookie / Bearer 鉴权、登录限流、请求大小、FD 安全媒体响应及强类型请求/响应模型（`api/error_models.py`、`api/errors.py`、`api/requests/{generation,library,workflows}.py`、`api/responses.py`）。提交生成任务和启动工作流均返回 202。 |
| `network/` | `routes.py`、`transport.py` 与 `public_fetch.py` 提供无 `os.environ` 写入的逐请求代理路由和 DNS 固定防 SSRF 抓取。 |
| `generation/` | `catalog.py`（派生自 `colab/model_registry.py`）提供模型、预设与限制，`hf_links.py` 与 `parameters.py` 负责唯一的 HF 链接解析与参数归一化，`studio.py` 作为薄门面协调 `preferences`、`references`、`queue_state`、`allocation`、`job_execution`、`prompt_service`、`worker_bundle` 协作模块。 |
| `colab/` | `model_registry.py` 定义模型唯一事实源，`client.py`、`jupyter_transport.py`、`resources.py` 在宿主机通过显式代理通道申请 GPU、访问 Jupyter 和传输文件。`__init__.py:worker_modules_for()` 统一维护上传至远端的 `worker.py`、`worker_*.py`、H3 v2（`memory_planner`、`h3_execution`、`h3_runner`、`h3_telemetry`）与 `image_offload`/`qwen_image` 清单。 |
| `workflows/` | `definitions.py` 与 `graph.py` 定义步骤目录、端口与模板；`engine.py` 委托 `run_repository.py` 与 `steps/*` 负责运行、人工审核与恢复；`agent_tools.py` 委托 `tool_schema.py`、`editor_mutations.py`、`watch.py` 暴露注册工具；`dsh_daemon.py`、`copilot.py`、`operation_service.py`、`harness_store.py` 承载反向 WebSocket 助手端桥接与操作账本。H3 提示词指南随包放在 `draw_studio/workflows/prompts/h3/references/`。 |
| `gallery.py`、`llm.py` | `Store` 管理作品文件、回收站与 `latest.*` 原子替换。`llm.py` 负责 `$QP_ROOT/private/llm.sqlite3` 事务和原生协议请求，`api/llm.py` 定义允许对外返回的字段。 |

### 核心运行架构要点

| 项目 | 实现及验收入口 |
|---|---|
| G1 多服务商改写 | 设置中添加、编辑、测试服务商，拉取或手填模型。创作台下拉框选择模型，图像改写、分镜、候选图筛选、H3 提示词共用选择器。 |
| G2 静态页面 | `GET /` 公开提供 `web/dist/index.html`，HTML 使用 `no-store`，`/assets/` 下的指纹资源可缓存一年。静态目录限定在构建产物内。旧兼容页面（`/legacy`、`/login`、`/logout`）与 `legacy_ui.py` 已永久移除，全部返回 404。 |
| G3 JSON 会话 | 首页请求受保护配置得到 401 后显示 `#login`（保留 `?monitor=` 深链）。React 调用 `POST /api/login` 和 `POST /api/logout`，每 IP 10 分钟 8 次失败触发 429 限流。 |
| G4 暂停可见 | `GET /api/status` 的 `workflow_active` 优先显示执行中的实例，然后显示最近更新的暂停实例。顶栏显示“待审核”和完成步数。`/healthz` 的 `busy` 覆盖运行中任务、队列、工作流、释放中的算力与活跃助手回合。 |
| G5 改写凭据 | 服务商、密钥和模型选择使用设置页或认证 API 管理。全新数据卷从空列表开始。 |
| G6 素材缩略图 | 工作流素材格和网页选图结果请求原地址加 `?thumb=1`。服务端首次读取时生成最长边 480px 的 JPEG，返回私有缓存和 ETag。旧运行的图片也可按需生成。 |
| G7 草稿素材 | 选模板、改步骤和选本地图都留在浏览器。点运行后创建草稿记录、上传图片，全部成功才启动。上传失败可移除有问题的文件，直接重试同一份草稿。 |

实际联调同步统一了两处契约细节：参数预设保存和删除均返回 `custom` 列表，React 与演示模式共用同一字段；工作流素材上传返回 `{ok, filename, asset, assets}`，由服务端挂到步骤上。生图参数预设支持保存和套用 Diffusers 模型或 ComfyUI 三件套。

## 会话与 HTTP 契约

成功登录返回 `200 {"ok":true}`，同时设置 `qp_auth`，属性为 `HttpOnly`、`Secure`、`SameSite=Lax`、`Path=/` 和 30 天有效期。密码错误返回 401，超限返回 429。退出清除浏览器 Cookie。脚本使用原有的 Bearer token。反向代理部署采用 HTTPS，若由代理转发客户端 IP，Uvicorn 的 `FORWARDED_ALLOW_IPS` 应指向实际可信的入口代理。

所有 `/api/*` 非 2xx JSON 响应均使用统一错误信封 `{"error":"中文说明","code":"stable_error_code","details":{}}`（OpenAPI 中单一注册 `#/components/schemas/ErrorEnvelope`，无 HTTP `422` 泄漏）。输入校验失败返回 400（`invalid_argument`），未登录返回 401（`unauthorized`），资源不存在返回 404（`not_found`），状态冲突返回 409。HTTP 写请求体通用上限为 16 MiB，参考视频与作品导入（`POST /api/video-reference`、`POST /api/rounds/import`）放宽至 64 MiB；工作流图片限 PNG、JPEG、WebP 且每张至多 12 MiB（12–16 MiB 返回 400 `invalid_argument`，超过 16 MiB 返回 413 `payload_too_large`）。作品下载支持 HEAD、ETag、Range 和附件下载。客户端请求用相对地址，反向代理挂在子路径时，请从带结尾斜杠的入口访问并转发剥离前缀后的路径。

登录后访问 `GET /api/openapi.json` 可读取运行版本的完整强类型契约（包含完整 `paths` 与请求/响应模型）。变更 Python 模型或目录常量后，执行 `PYTHON=.venv/bin/python npm --prefix web run api:types` 与 `catalog:gen`；CI 通过 `npm run api:check` 与 `npm run catalog:check` 核对生成文件。完整接口见 [HTTP API](API.md)。

## 改写模型

| 方法与路径 | 输入 | 成功响应 |
|---|---|---|
| GET `/api/llm` | — | `{providers, active}` |
| POST `/api/llm/providers` | `{id?, kind, name, base_url, api_key?, models?, enhanced_rewrite?}` | 完整状态。省略 id 创建，指定 id 更新。 |
| DELETE `/api/llm/providers/{id}` | — | 删除后的完整状态 |
| POST `/api/llm/providers/{id}/models` | `{}` | 拉取完成后的完整状态 |
| POST `/api/llm/providers/{id}/test` | `{model?}` | `{ok, ms, model, error}`。发起一次真实短对话，服务商拒绝或超时会得到 `ok:false`。 |
| POST `/api/llm/active` | `{provider_id, model}` | 完整状态 |
| POST `/api/prompt` | 原改写参数，可加 `provider_id` 与 `model` | `{prompt, model, format, images_used}` |

服务商对象包含 `id, kind, name, base_url, key_set, key_masked, models, models_fetched_at, enhanced_rewrite, legacy_template`，拉取时间为 Unix 秒或 null。新增需要 Key，更新时空 Key 保留原值。省略 `models` 保留现有列表，传 `[]` 表示清空。当前选择始终指向一个有 Key 且有该模型的服务商。删除或清空当前模型后，按添加顺序选择第一家可用服务商的第一个模型，全部为空则返回 `active:null`。

增强改写按服务商保存，`enhanced_rewrite` 默认关闭。启用后，创作台和 H3 改写会额外描述画面细节并约束输出格式。旧服务商沿用已保存的增强开关，`legacy_template` 仅记录历史来源。工作台每次改写只向所选模型提交一次请求，拒绝或失败直接返回给调用方。

单次改写可同时指定服务商与模型，这只影响该请求。省略两者会在开始调用时读取当前选择，未配置返回 400。服务端从参考图槽位、最新作品或工作流的镜头素材获取图片，保留首尾帧和多图顺序。工作流每次调用时读取当前选择，审核期间切换模型会作用于后续调用。

| 协议 | 对话地址、鉴权、图片格式 | 模型列表 |
|---|---|---|
| OpenAI 兼容 | BASE 已含网关前缀和所需的 `/v1`，追加 `/chat/completions`。Bearer 鉴权，发送 `messages` 与 `image_url`。 | `/models` 的 `data[].id` |
| Anthropic | BASE 追加 `/v1/messages`。用 `x-api-key` 与版本头发送顶层 `system`、`max_tokens` 和 base64 image block。 | `/v1/models`，用 `after_id` 翻页 |
| Gemini | BASE 追加 `/v1beta/models/{model}:generateContent`。用 `x-goog-api-key` 发送 `systemInstruction`、`contents` 和 `inlineData`。 | `/v1beta/models`，跟随 `nextPageToken`，只保留支持 `generateContent` 的模型，去掉 `models/` 前缀。 |

本机和内网网关沿用直连策略，公网请求使用服务配置的出站环境。请求带超时，携带 Key 的请求禁止跟随重定向。上游错误只返回状态或可操作的错误说明。模型列表翻页全部成功才提交，拉取期间配置被修改会返回 409。上游认证失败在改写接口返回 502，浏览器会话继续有效。

## 工作流步骤参数

- 生图和视频节点用 `runtime_endpoint` 选择已持有的算力，空字符串自动选择持有卡。旧配置中的 `gpu_pool` 保留候选顺序，`gpu` 取第一项。旧表单的下拉值与内置默认池冲突时，按下拉值恢复单卡配置。这两个旧字段仍可随配置读写，实际调度依据持有算力。
- `poll_all_proxies` 和 `auto_offload` 使用 JSON 布尔值。旧记录中的字符串 `"false"` 按关闭处理。视频步骤指定 `offload_mode` 时以该模式为准。
- 拼接转场使用 `cut` 或 `fade`，旧表单的 `none` 按硬切读取。淡化模式下片段过短时，FFmpeg 拼接器仍会回退到硬切。

### 设计审查决策

- 工作流端口列表同时提供来源类型、数量和生效条件。DAG 和执行器共用条件，工作台按同一条件显示连接。切换视频模式和临时手选片段时保留原连接，恢复模式后再次校验。相关代码见[端口规则](../draw_studio/workflows/graph.py)和[执行器](../draw_studio/workflows/engine.py)。
- 模板保存和读取由服务端清空运行内上传文件名。图库编号和明确指定的算力端点随模板保存。端点失效后由用户重新选择，避免替旧模板猜另一张卡。相关代码见[模板读写](../draw_studio/workflows/engine.py)。
- 工作台审批和重试显式提交 `held_only`，使用实时已有的 GPU。预提交由 `wait_for_gpu` 或 `grab` 表达。队列复用同一套持有算力调度，旧调用可继续省略该选项。生成与抢卡共用候选池校验，各自的缺省轮数为 1 和 2。相关代码见[操作入队](../draw_studio/workflows/operation_service.py)和[参数归一化](../draw_studio/generation/parameters.py)。
- 一轮对话可关联多份操作账本，时间线按首次触及顺序保存，旧标量继续表达最后一次触及。宿主直接调用工具时用持久会话绑定找到工作流，对话键继续用于自己的操作和提案。相关代码见[对话记录](../draw_studio/workflows/copilot.py)和[宿主工具调用](../draw_studio/workflows/agent_bridge.py)。

| 设计问题 | 取舍与验收条件 |
|---|---|
| 运行产出缺少对应的执行输入版本，普通页面保存与助手写入使用不同的版本策略 | 优先记录生成时的输入。确定什么变化应让已有产出待重跑，区分布局、调度、创作参数和人工采用。为普通页面启用条件保存时，以服务端确认的版本为准，验证双标签冲突以及已审核产出的可继续性。 |
| 账号清单、可借用实例和可自动回收实例的边界重叠 | 自动回收需要从实际分配确立实例归属，并在重启后核对。旧缓存的归属按未知处理。显式释放全部继续按账号清单执行。分别验证借用、实例租约、内核归属和晚到的分配结果。 |
| 工作流和生成的开放请求，以及助手流式事件，各有一部分手写契约 | 从稳定的外层和公开的旧事件形状开始建模，保留开放的节点配置和旧输入形状。为图版本明确迁移规则。DSH 能力按功能和宿主版本协商，验证新旧组合和现有两种 `session` 帧。 |
| 队列、冻结操作、幂等指纹和远端 worker 复用同一个生成对象 | 先验证旧队列和冻结操作回放，再约束远端消息所需字段。相同幂等键仍能找到旧操作，参考图顺序、尾帧、遮罩、LoRA 和 H3 参数通过协议回归。 |
| 聊天、内联写作和宿主使用不同的会话解析及草稿交付时机 | 从真实会话绑定核对身份，并保留草稿转运行和并行写作。先定义停止后哪些编辑可见、如何确认投递以及怎样处理手工改稿，再统一浏览器回合和宿主直连的草稿协议。 |

## 持久化、重试和升级

- 服务商、密钥和当前选择一起保存在 `$QP_ROOT/private/llm.sqlite3`。私有目录创建权限 0700，文件权限 0600。SQLite 事务同时提交模型列表与当前选择，网络请求在事务外执行。升级时保留现有服务商 ID、密钥与当前选择。只在旧环境文件中填过网关的用户，需在设置页添加一次服务商。
- 出口线路和当前选择原子写入权限 0600 的 `$QP_ROOT/private/proxies.json`。第一次启动会读取已配的 `proxy_url`、`proxy_url_<id>`、旧自定义代理文件和队列里的线路选择。之后以设置页保存的数据为准，删除后重启也会保留这次删除。
- 已排队的生成任务和参考图快照仍保存在 `out/queue.json` 和 `out/queue_refs/`。启动时恢复排队任务，有 Colab 凭据即可继续消费。重启时正在执行的单个生成任务记为中断。工作流则保留已完成步骤，将中断步骤改回待执行，用户点击继续后从该步骤重新开始。浏览器刷新只重新读取这些状态。
- 运行中的摘要直接读取当前实例。暂停摘要在保存运行记录时更新，在启动恢复时重建。高频状态轮询只访问当前记录和内存中的暂停摘要。
- 草稿每次创建携带稳定的 32 位小写十六进制 `request_id`。重试相同请求返回同一实例。按步骤与图片内容生成素材文件名，重传会复用文件。首次启动带 `draft_only:true`，服务端在工作流锁内检查状态，防止重复启动。草稿中的 File 在当前页面内暂存。已上传的文件属于运行实例，删除素材或实例会清理相应缩略图。
- Docker 构建阶段用 Node 22 编译生产前端，最终 Python 3.13 镜像携带静态文件、远端执行脚本、H3 指南和 FFmpeg。Uvicorn 使用一个 worker，每个进程在启动恢复前独占数据卷的 `.studio.lock`。部署采用一个副本，先停旧进程再启动新镜像。
- 发布沿用标签触发 GitHub Actions、Artifact Registry 和 Dokploy 的流程。`/healthz` 保留 `busy, queue_len, workflow_running`，抢卡和释放期间也会报告忙碌。回退时在 Dokploy 选回上一个镜像并继续挂载原数据卷。私有模型和代理配置随数据卷保留。镜像目标与部署变量见 [自动发布说明](deployment.md#github-自动发布维护者)。

## 本地验证

在项目根目录、已激活的 Python 虚拟环境运行以下命令。真实视频拼接用到 FFmpeg 和 ffprobe，浏览器用例用到匹配版本的 Chrome / ChromeDriver 与 `requirements-ci-browser.txt`。核心测试使用临时数据卷与合成静态目录，不依赖构建产物，也不联网。

```bash
npm --prefix web ci
PYTHON=.venv/bin/python npm --prefix web run api:check
PYTHON=.venv/bin/python npm --prefix web run catalog:check
npm --prefix web run build
npm --prefix web run build:mock
.venv/bin/python .github/scripts/verify_contracts.py
.venv/bin/python -m pytest -q tests/test_architecture_guards.py
.venv/bin/python .github/scripts/run_tests.py core
.venv/bin/python .github/scripts/run_tests.py ml
.venv/bin/python .github/scripts/run_tests.py browser
```

浏览器用例从未登录的首页开始，覆盖密码报错、登录退出、设置服务商与代理、改写、生图工作台、工作流节点图与草稿批量选图、缩略图加载、审核继续、助手设置与对话流。
