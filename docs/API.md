# ColabReel HTTP 接口文档

服务地址：`https://your-domain.example.com`（服务器本机是 `http://127.0.0.1:8787`）

当前服务的机器可读契约为 `GET /api/openapi.json`（需要登录）。工作流素材上传、缩略图、草稿重试和全部改写服务商接口见[后端设计与运行说明](backend-redesign.md)。

---

## 1. 通用约定

| 项目 | 说明 |
|---|---|
| 认证 | 二选一：① 浏览器 Cookie `qp_auth`（通过 `POST /api/login` 获取）；② 请求头 `Authorization: Bearer <token>`，token 来自 `secret.env` 的 `token` 字段 |
| 请求体 | 图片和参考视频上传直接发送媒体二进制，其余 JSON 接口均使用强类型请求模型（`Content-Type: application/json`，拒绝未知字段与 NaN/Inf） |
| 成功 | `200`，异步任务（生成/工作流启动）返回 `202`，创建工作流运行记录或蒙版返回 `201`，媒体缓存命中返回 `304` |
| 失败 | 所有 `/api/*` 非 2xx JSON 响应统一返回 `ErrorEnvelope`：`{"error": "安全可读的中文说明", "code": "stable_error_code", "details": {}}`（OpenAPI 中单一注册 `#/components/schemas/ErrorEnvelope`，无 HTTP `422` 响应）。常见状态码：`400` 参数错误（`invalid_argument` / `media_invalid` / `model_unconfigured` / `colab_unauthed`），`401` 未登录（`unauthorized`），`404` 不存在（`not_found`），`409` 冲突（`state_conflict` / `revision_conflict` / `shot_conflict` / `busy` / `session_busy` / `running_locked` / `draft_already_saved` / `host_disconnected` / `queue_full`），`410` 已停用（`gone`），`413` 请求体超过上限（`payload_too_large`，`details.limit_bytes`；HTTP 中间件对 `/api/video-reference` 与 `/api/rounds/import` 放宽至 64 MiB、其余写接口上限 16 MiB；`/api/reference` 单图超 12 MiB 返回 `413 payload_too_large`，工作流运行图片 `/api/workflows/runs/{run_id}/assets` 在 12–16 MiB 区间由业务校验返回 `400 invalid_argument`、超 16 MiB 返回 `413 payload_too_large`），`416` Range 无效（`range_not_satisfiable`），`429` 登录限流（`rate_limited`，`details.retry_after_s`），`502` 上游失败（`upstream_error` / `model_error`），`503` 服务不可用（`service_unavailable`），`504` 回合超时（`turn_timeout`） |
| 作品编号 | `id` 是 3–7 位数字字符串，比如 `"007"`。编号只增不减，删掉的编号**不会再用**，所以媒体地址可以长期缓存 |
| 时间 | 都是 Unix 秒 |

```bash
# 后面的例子都用这两个变量
B=https://your-domain.example.com
H="Authorization: Bearer $QP_TOKEN"
```

---

## 2. 网页入口、登录和健康检查

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` | `{"ok":true,"backend":"colab","version":"v0.11.0","build_id":"12345-2","busy":false,"queue_len":0,"workflow_running":false}`。`busy` 涵盖运行任务、排队队列、执行中工作流、过渡阶段、释放中的端点及活跃助手回合 |
| GET | `/` | React 工作台静态入口（`Cache-Control: no-store`）；浏览器收到 API 的 401 后跳转到 `#login`（保留 `?monitor=` 查询参数） |
| GET | `/assets/{path}` | 带哈希指纹的前端静态资源（`Cache-Control: public, max-age=31536000, immutable`） |
| GET | `/api/openapi.json` | 已登录后读取完整强类型 OpenAPI 3.1 契约文档 |
| POST | `/api/login` | JSON `{"password":"…"}`，成功设置 `qp_auth` Cookie（`HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=2592000`）并返回 `{"ok":true}`。密码错返回 401 `unauthorized`，同一 IP 10 分钟失败 8 次返回 429 `rate_limited` |
| POST | `/api/logout` | 清除 `qp_auth` Cookie，返回 `{"ok":true}` |

> 旧版 HTML 兼容入口 `/legacy`、`/login`、`/logout` 已永久移除，统一返回 HTTP 404；旧插件接口 `/api/workflows/agent/plugins*` 亦已永久移除，经 `/api/*` 鉴权中间件拦截，未登录返回 HTTP 401 `unauthorized`，已登录返回 HTTP 404 `not_found`。

---

## 3. 配置、状态和存储

### `GET /api/config`

返回可选项和参数范围。客户端应该按这里的值生成界面，不要写死。

```json
{
  "version": "v1.2.3",
  "gpus": [{"id":"A100","label":"A100 · High-RAM","vram":40,"hint":"推荐，性价比最高"}],
  "image_models": [{"id":"qwen-2.1-bf16"},{"id":"qwen-2.1-q5"},{"id":"flux2-dev"}],
  "recent_models": ["black-forest-labs/FLUX.1-dev", "qwen-2.1-bf16"],
  "video_workflows": [{"id":"t2va","needs":[]},{"id":"fl2va","needs":["first_or_last"]},{"id":"ref2va","needs":["image_or_video"]}],
  "comfy": {
    "templates": [{"id":"qwen-image-2.1","label":"...","clip_type":"qwen_image","defaults":{...}}, {"id":"flux"}, {"id":"sd-generic"}],
    "samplers": ["euler","er_sde","dpmpp_2m","..."],
    "schedulers": ["simple","normal","karras","..."],
    "clip_types": ["qwen_image","flux","stable_diffusion","..."],
    "builtin_presets": [{"id":"builtin:omni-bf16-35","name":"Omni BF16 · 35步精细", ...}],
    "presets": []
  },
  "limits": {"size_min":512,"size_max":1536,"size_step":64,"steps_min":2,"steps_max":60,
             "cfg_min":1.0,"cfg_max":12.0,"frames_min":120,"frames_max":345,"count_max":4,
             "loras_max":4,"lora_scale_max":2.5,"idle_minutes_min":5,"idle_minutes_max":60,
             "prompt_max":12000,"negative_max":1200,"upload_max_mb":12,"video_upload_max_mb":64,"queue_max":12},
  "defaults": {"image":{},"video":{},"gpu":"A100","idle_minutes":10},
  "trash_retention_days": 7
}
```

### `GET /api/status?log_since=<seq>`

轮询用的总状态。`log_since` 填上一次返回的 `log_seq`，这样只拿新增的日志。

| 字段 | 说明 |
|---|---|
| `phase` | `idle` / `starting` / `ready` / `generating` / `stopping` / `error` |
| `error` | `phase=error` 时的错误信息 |
| `error_id` | 本次失败的唯一标识，同一次失败在轮询中保持一致。其他状态为 null。 |
| `active_gpu` | 本地上次使用的卡型。账号当前持有的实例见 `colab.sessions`。 |
| `grab` | 手动抢卡的进度，含当前卡型 `gpu`、当前轮次 `round`、总轮次 `rounds` 和线路名 `route`。轮次 0 表示正在查找可复用实例。失败时保留最后一次尝试，其他阶段为 `null`。 |
| `idle_minutes`, `idle_deadline` | 空闲自动释放的分钟数（`0` 为永不超期），以及预计释放的时间点（没在倒计时或永不超期就是 `null`） |
| `current` | 最早开始且仍在运行的任务，空闲时为 `null` |
| `running` | 所有运行任务，分别报告 `runtime_endpoint`、阶段和进度 |
| `releasing_endpoints` | 正在单独释放的端点列表 |
| `managed_endpoints` | 工作台在当前进程、当前登录下获得分配凭据的端点。只有这些实例有空闲自动释放权限 |
| `queue` | 排队中的任务数组（持久化在 `out/queue.json`，服务重启后自动恢复） |
| `history` | 最近 10 个已结束的任务（持久化在 `out/queue.json`） |
| `logs`, `log_seq` | 新增日志行、最新日志序号 |
| `gallery_rev` | 作品库版本号。每次增删、收藏都会变，变了再去拉 `/api/rounds` |
| `latest` | 最新一个作品（[作品对象](#作品对象)） |
| `references` | `first`、`last` 和 `items` 描述参考图。`video` 为空或包含 `id`、`bytes`、`source`、`duration_s`，视频来源为 `upload` 或 `round:<id>` |
| `recent_models` | 最近使用/保存的生图模型列表（最多 16 个，持久化在 `out/queue.json`） |
| `comfy_presets` | 用户保存的 ComfyUI 三件套组合方案列表（最多 32 个，持久化在 `out/queue.json`） |
| `proxy` | 当前出站代理状态：`active`（线路 ID，空字符串表示系统网络）、`profiles[]`（脱敏列表，不回显凭据）、`last_test` |
| `colab` | Colab 账号状态：`authed, ok, email, balance, rate_per_hour, sessions[], any_running, eligible_gpus[], eligible_tpus[], gpu_health{}, hf_token_set, refreshing, error`（后台异步刷新，不阻塞轮询；`gpu_health` 记录 30 分钟内各 GPU 最近一次分配实测结果 `ok/unavailable/error`） |
| `workflow_active` | 当前运行实例的摘要，或最近更新的暂停实例，均无时为 null。带 `status, done_steps, total_steps`。 |
| `server_time` | 服务器时间 |

### `GET /api/storage`

返回作品库、回收站和服务器磁盘剩余空间统计：

```json
{
  "rounds": {"count": 6, "images": 6, "videos": 0, "starred": 0, "bytes": 6120000},
  "trash": {"count": 0, "bytes": 0, "retention_days": 7},
  "total_bytes": 6120000,
  "disk_free_bytes": 25000000000,
  "disk_total_bytes": 50000000000
}
```

### `GET / POST /api/presets` 与 `DELETE /api/presets/{preset_id}`

管理创作台图片/视频预设方案（支持 Diffusers 与 ComfyUI 配置）：

- `GET /api/presets` → `{"builtin": [...], "custom": [...]}`
- `POST /api/presets` body `{"mode": "image"|"video", "name": "...", ...}` → 保存或更新自定义预设，返回 `{"ok": true, "preset": {...}, "custom": [...]}`
- `DELETE /api/presets/{preset_id}` → 删除自定义预设，返回 `{"ok": true, "custom": [...]}`

### `GET / POST / DELETE /api/models/recent`

管理「最近使用」生图模型列表（提交生图任务时也会自动写入队头，最多保留 16 个）：

- `GET /api/models/recent` → `{"recent_models": ["owner/repo", ...]}`
- `POST /api/models/recent` body `{"model": "owner/repo"}` → 校验并置顶保存，返回 `{"ok": true, "recent_models": [...]}`
- `DELETE /api/models/recent` body `{"model": "owner/repo"}`（或 `?model=...`）→ 移除该项，返回 `{"ok": true, "recent_models": [...]}`

### `GET / POST /api/comfy/presets`、`DELETE /api/comfy/presets/{preset_id}` 与 `POST /api/comfy/parse-link`

管理 ComfyUI 三件套组合方案与解析 Hugging Face 文件链接：

- `POST /api/comfy/parse-link` body `{"url": "https://huggingface.co/.../blob/main/...safetensors"}` → 返回 `{"ok": true, "spec": {source, repo_id, filename, revision, url, basename, ext, format}}`（支持 HF 网页链接、`resolve` 链接、`owner/repo :: path/file` 或直链）
- `GET /api/comfy/presets` → `{"presets": [...], "builtin_presets": [...]}`
- `POST /api/comfy/presets` body `{"name": "Omni BF16 + Turbo 8步", "template": "qwen-image-2.1", "diffusion": "...", "text_encoder": "...", "vae": "...", "sampler": "euler", "scheduler": "simple", "steps": 8, "cfg": 1.0, "width": 1024, "height": 1536, "loras": [...]}` → 返回 `{"ok": true, "preset": {...}, "presets": [...]}`
- `DELETE /api/comfy/presets/{preset_id}` → 删除自定义组合方案，返回 `{"ok": true, "presets": [...]}`

### 实时事件流（`GET /api/events`）

统一的 Server-Sent Events（`text/event-stream`）推送通道，覆盖工作流运行（`run`）、操作账本（`operation`）、提示词提案（`proposal`）、交互提问（`question`）、助手回合与会话（`exchange`）、创作台草稿同步（`composer`）、助手端连接与权限审批（`host`）、工作台与队列状态（`studio`）以及作品库增量变更（`round`）：

- 支持 `Last-Event-ID` 请求头或 `?since=<seq>` 断点补发；游标落后于环形缓冲或超前于当前服务端序号（服务重启）时发送 `event: reset`（`reason: "history_gap" | "queue_overflow" | "server_restarted"`），客户端据此执行一次全量快照拉取。
- 可选 `?topics=run,operation,...` 按主题过滤；空闲期间每 15 秒发送 `: keepalive` 注释心跳；OpenAPI 中以 `#/components/schemas/StudioSseEvent` 声明事件结构。

> 原直连大模型服务商接口 `/api/llm*` 已永久移除（已登录返回 HTTP 404 `not_found`）。提示词改写（`POST /api/prompt`）与工作台助手统一通过已连接的助手端（`GET /api/workflows/agent/dsh`、`POST /api/workflows/agent/dsh/model`）路由模型。

### 出口代理线路

| 方法与路径 | 请求与返回 |
|---|---|
| GET `/api/proxy` | 返回 `{active, profiles, last_test}`，每条线路包含 `id, label, configured, masked, hint`。接口只返回脱敏地址。 |
| POST `/api/proxy/profiles` | `{"label":"主线路","url":"socks5://proxy.example:1080"}`，返回完整状态。带 `id` 则更新，编辑时地址留空或省略会保留原地址及凭据。 |
| DELETE `/api/proxy/profiles/{profile_id}` | 删除线路并返回完整状态。删除当前线路后选择剩余的第一条，列表清空时恢复系统网络。 |
| POST `/api/proxy` | `{"active":"<线路 ID>"}` 选用已保存的线路，`{"active":""}` 使用系统网络。旧版请求体的 `custom_url` 仍可更新单条自定义线路。 |
| POST `/api/proxy/test` | `{"profile":"<线路 ID>"}`，省略时测试当前线路。返回 `{profile, ok, loc, colo, ms, at, error}`。 |

首次保存的线路自动启用。线路地址和当前选择保存在 `private/proxies.json`，权限 0600。使用系统网络时沿用进程的代理环境变量。模型请求访问本机及内网网关时直连。

### `POST /api/settings`

```json
{"idle_minutes": 20}
```
范围 5–60，会持久化到 `out/queue.json`。`0` 表示永不超期（保持持有，直到手动释放）。如果正在倒计时，会马上按新值重新计时；设为 `0` 会取消倒计时。返回 `{"ok":true,"idle_minutes":20}` 或 `{"ok":true,"idle_minutes":0}`。

### `POST /api/colab/grab`

在设置里抢一张卡并持有。队列中等待算力的任务会在抢卡成功后自动执行。需要已经完成 Colab 授权。

```json
{"gpu_pool": ["A100", "H100"], "poll_rounds": 2, "poll_all_proxies": false}
```

异步执行，抢卡进度可从 `/api/status` 的 `grab` 查询。正在执行任务或抢卡时返回 `409`。

`POST /api/colab/grab/cancel` 停止当前抢卡，保留等待算力的队列任务。

---

## 4. 生成

### `POST /api/prompt`：使用所选模型改写提示词

```json
{"text": "雨夜霓虹街头，回头微笑", "mode": "image", "editing": false}
```
- 浏览器可传可选 `conversation_key`（若当前对话为空或目标匹配该创作台，写入该会话；省略时服务端自动复用该创作台最近空闲的全局会话或新建 `as_<32 hex>` 会话）。通过 `GET /api/workflows/agent/conversations/{key}/timeline` 可读取请求及最终回复，进行中的记录为 `working`。
- `mode`：`image` 或 `video`
- `editing`：`true` 表示这是改已有图片的指令
- 尾帧单独改写时传 `workflow=fl2va, has_image=false, has_last_image=true`，首帧槽中已有的图片仍可供其他任务使用。
- 生图改写可传 `edit_source_id` 指定用作视觉参考的图片作品。
- `workflow=ref2va` 时，`video_task` 可指定 `edit`、`continue` 或 `motion`。改写器根据用途、文字描述和选用的参考图写提示词，原视频由生成模型读取。
- 返回 `{prompt, model, format, images_used}`。未连接助手端返回 409 `host_disconnected`，未配置模型返回 400 `model_unconfigured`，上游失败返回 502。

工作台每次改写向选中的对话提交一轮写作请求。旧版已弃用兼容路由 `GET/POST /api/purge`、`POST /api/purge/detect`、`POST /api/purge/probe`、`POST /api/purge/audit/clear` 仍保留用于历史归档保护（均标记 `deprecated=true`）：读取返回 `enabled: false`，尝试启用固定设置返回 410 `gone`，分类返回 `verdict: "disabled"`，探针返回 `ok: false` 和 `attempts: 0`。旧审计文件保留在 `$QP_ROOT/purge/audit.jsonl`。

### `POST /api/generate`：提交任务（进持久化队列，异步执行）

公共字段：

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `mode` | string | `image` | `image` 或 `video` |
| `prompt` | string | 必填 | ≤ 12000 字 |
| `negative` | string | `""` | 负面提示词，≤ 1200 字 |
| `gpu` | string | `A100` | `A100` / `H100` / `G4` / `L4` / `T4` |
| `gpu_pool` | array | `[gpu]` | 指定轮询的 GPU 列表（按顺序优先，如 `["G4","H100"]`） |
| `wait_for_gpu` | bool | false | 预提交任务，等待可用的已持有 GPU。可加入正在进行的抢卡 |
| `grab` | object | 可选 | 预提交并按 `/api/colab/grab` 的参数抢卡，已有可用算力时会复用 |
| `held_only` | bool | false | 为 true 或带有 `workflow_run_id` 时，只使用已持有 GPU。所有卡忙时排队，未持有 GPU 时任务报错 |
| `runtime_endpoint` | string | 空 | 可指定 `colab.sessions[].endpoint` 精确绑定一张卡。在已持有模式中留空会自动选择空闲 GPU |
| `poll_rounds` | int | 1 | 轮询轮数（1–10） |
| `poll_all_proxies` | bool | false | `true` 时每轮依次切换全部已配置的代理 |
| `auto_fallback` | bool | false | 兼容旧版：`gpu_pool` 仅 1 张卡且为 `true` 时自动顺延尝试其余有权限的 GPU |
| `width`, `height` | int | 看模式 | 512–1536，会自动对齐到 64 的倍数 |
| `steps` | int | 图 35 / 视频 30 | 2–60 |
| `cfg` | number | 5.0 | 1–12 |
| `seed` | int | `-1` | `-1` 或不填表示随机；支持 `0`。实际用的种子会写进作品元数据 |
| `count` | int | 1 | 1–4，一次排几个任务，种子依次加 1 |
| `loras` | array | `[]` | 最多 4 个 `{"repo_id":"owner/repo","weight_name":"x.safetensors","scale":1.0}`，`scale` 范围 0–2.5 |
| `reference_round_ids` | string[] | 可选 | 按顺序指定 1–6 张作品库图片，入队即保存快照。首帧模式只取第一张 |
| `has_image` | bool | false | 是否用当前参考图（见第 6 节） |
| `idle_minutes` | int | - | 可选，顺便改空闲释放时间（5–60，或 `0` 永不超期，持久化） |
| `idea` | string | - | 可选，原始想法，只用来记录 |

生图（`mode=image`）专用：

| 字段 | 说明 |
|---|---|
| `engine` | `diffusers`（默认，整机模式）或 `comfyui`（三件套单文件模式） |
| `model` | `engine=diffusers` 时使用：`qwen-2.1-bf16`（默认）/ `qwen-2.1-q5` / `flux2-dev`，或任意 Hugging Face Diffusers 仓库 ID（`owner/repo`） |
| `comfy` | `engine=comfyui` 时必填：`{"template": "qwen-image-2.1"\|"flux"\|"sd-generic", "diffusion": "<链接>", "text_encoder": "<链接>", "vae": "<链接>", "sampler": "euler", "scheduler": "simple", "denoise": 1.0}`（支持 `.safetensors` / `NVFP4` / `FP8` / `.gguf`） |
| `chain` | `true` 时自动用**任务开始那一刻**最新的图片作品当参考图（“接着改”）。会覆盖 `has_image` |
| `edit_mask` | 局部改图，如 `{"source_id":"007","strokes":[{"size":0.08,"points":[[0.4,0.5],[0.6,0.5]]}]}`。横纵坐标为原图范围 0–1，笔刷直径按短边比例指定。最多 256 笔、共 12000 点。原图按编号入队快照，与 `chain`、`reference_round_ids` 互斥 |
| `custom_transformer_repo`, `custom_transformer_file` | 只有 `engine=diffusers` 且 `qwen-2.1-q5` 用，自定义 GGUF |

生视频（`mode=video`，MiniMax-H3）专用：

| 字段 | 说明 |
|---|---|
| `workflow` | `t2va`（文生视频）/ `fl2va`（首帧、尾帧或首尾帧）/ `ref2va`（图片或视频参考）。首尾帧模式至少需要一帧，纯参考图模式至少需要一张图片 |
| `video_round_id` | 直接指定作品库 MP4 的编号，与 `video_reference_id` 二选一，参考视频须为 2–15 秒且不超过 64 MB |
| `last_frame_round_id` | 为 `fl2va` 指定一张作品库图片作为尾帧。可单传尾帧，也可同时传首帧。用全局尾帧单独生成时传 `has_image:false, has_last_image:true` |
| `video_reference_id` | 第 6 节返回的 `references.video.id`，仅 `ref2va` 可用。可以只传视频，也可用 `has_image: true` 附加当前参考图 |
| `video_task` | 已传视频时，`edit` 翻修原片（默认），`continue` 从片尾生成下一段，`motion` 用白模提供动作与运镜。`motion` 会一并读取当前人设图 |
| `num_frames` | 120–345 帧，24 fps。实际帧数向上对齐 `17*n+5`，最长 345 帧（约 14.4 秒） |
| `offload_mode` | 显存卸载策略：`auto`（默认，H3 v2 自动规划）/ `component` / `group` / `none`，显式指定时优先于 `auto_offload` |
| `h3_precision` | H3 权重精度：`bf16`（默认）/ `int8_encoder` / `int8_denoiser` / `int8_both` / `auto_int8` |
| `auto_offload` | 兼容布尔开关，默认 true（当省略 `offload_mode` 时，`true` 映射到 `auto`，`false` 映射到 `none`） |
| `has_last_image` | 只有 `fl2va` 有效，用当前设置的尾帧 |

任务入队时，参考图和视频会写入 `out/queue_refs/`。队列恢复后继续使用提交时的素材。如果提交的 `video_reference_id` 已被替换，接口返回 `409`。

返回 `202`：
```json
{"ok": true, "jobs": [ {"id": "j12345007", "status": "queued"} ]}
```
失败：`400`（参数错、没授权 Colab、需要参考图但没设置），`409`（队列满，最多 12 个）。

### 任务对象

```json
{
  "id": "j12345007", "task_id": "j12345007", "attempt_number": 1,
  "status": "queued|running|done|error|canceled",
  "mode": "image", "model": "qwen-2.1-bf16", "workflow": null, "gpu": "A100",
  "width": 1024, "height": 1024, "steps": 30, "seed": 1234567,
  "prompt": "前 160 字…", "created_at": 0, "started_at": 0, "finished_at": 0,
  "stage": "queued|waiting_for_gpu|provisioning|uploading|generating|downloading|done",
  "progress": {"label": "", "pct": 45, "detail": "16/35", "rate": "00:10<00:12, 1.52it/s"},
  "round_id": "007", "error": ""
}
```
`progress` 来自当前任务的进度事件，也兼容旧版 tqdm 文本。无进度时为 `null`。绑定设备后，`runtime_ownership` 为 `managed` 或 `borrowed`，前者还记录 `allocation_id`。历史记录中的归属不授予释放权限。

`task_id` 标识一次创作意图，`id` 标识一次尝试。重试生成新 `id`，保留原 `task_id`，设置 `retry_of` 并增加 `attempt_number`。若错误带有 `outcome_unknown=true`，先按原任务编号检查队列与作品库。要求用户明确确认后再重试。晚到的作品可以把原记录恢复为完成。

### 队列和运行时

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/queue` | `{"current":…, "running":[…], "queue":[…], "history":[…]}` |
| GET | `/api/queue/{job_id}/memory` | H3 v2 尝试记录，含计划、各阶段 GPU/主存、耗时、重试与终态；历史任务没有遥测时返回 404。 |
| DELETE | `/api/queue/{job_id}` | 移出排队中的任务，已开始运行时返回 404 |
| POST | `/api/queue/{job_id}/cancel` | 取消该 ID 的排队或运行任务 |
| POST | `/api/queue/{job_id}/retry` | 以该次提交的种子、参数和素材重试一条 `retryable=true` 的失败任务。返回 202 和 `{"id":"新任务编号"}`。重复调用返回同一编号。工作流按步骤重试 |
| DELETE | `/api/queue/history/{job_id}` | 删除一条仍可重试的失败任务及其素材快照，返回 `{"ok":true}`。找不到历史记录时返回 404，记录已重试或不可重试时返回 409 |
| POST | `/api/queue/clear` | 清空队列，返回 `{"ok":true,"removed":N}` |
| POST | `/api/stop` | 取消当前任务。body `{"clear_queue": true}` 会同时清空队列 |
| POST | `/api/release` | 传 `{"endpoint":"…"}` 同步释放单卡，返回 `{ok, endpoint, released}`。已释放时 `released=false`，有任务占用或排队指定此卡时返回 409，上游失败返回 502。空请求体或 `{}` 异步停止所有任务、清空队列并释放全部实例，可轮询 `phase` |

---

## 5. 作品库

### 作品对象

```json
{
  "id": "007", "kind": "image|video", "prompt": "…", "model": "qwen-2.1-bf16",
  "created_at": 0, "bytes": 1218890, "starred": false, "has_thumb": true, "mtime": 0,
  "negative": "…", "workflow": null, "gpu": "A100", "width": 1024, "height": 1024,
  "steps": 30, "cfg": 5.0, "seed": 1234567, "num_frames": null, "loras": [],
  "has_image": false, "chain": false, "duration_s": 74.2, "job_id": "j12345007", "idea": "…"
}
```
旧图片作品即使 `.json` 里没写尺寸，也会自动从图片头读取 `width` 和 `height`。

视频作品的 `media_duration_s` 是实际视频轨片长，生成任务的 `duration_s` 是任务耗时。旧 H3 作品按存储的帧数估算片长。导入、裁图、取帧、裁段及局部改图的 `media_operation` 分别为 `import`、`crop`、`frame`、`clip`、`masked_edit`，派生作品用 `source_rounds` 记录来源。局部改图的完整笔迹可从单个作品的 `meta.edit_mask` 读取。

### 导入、裁图、取帧和裁段

以下操作在工作台服务器上执行，成功时返回新作品的 `{"id":"008"}`，视频处理使用 FFmpeg 和 FFprobe。

| 方法 | 路径 | 输入 |
|---|---|---|
| POST | `/api/rounds/import?kind=image&name=portrait.png` | 原始 PNG、JPEG 或 WebP 字节，最大 12 MB，按 EXIF 方向转存为 PNG |
| POST | `/api/rounds/import?kind=video&name=shot.mp4` | 原始 MP4 字节，最大 64 MB，导入时可超过 15 秒 |
| POST | `/api/rounds/{rid}/crop` | `{"x":12,"y":8,"width":256,"height":384}`。从原图左上角起以整数像素裁剪，结果为 PNG，坐标可从新作品的 `meta.source_crop` 读取 |
| POST | `/api/rounds/{rid}/frame` | `{"position":"first"}`、`{"position":"last"}` 或 `{"position":"time","time_s":1.25}` |
| POST | `/api/rounds/{rid}/clip` | `{"start_s":1,"end_s":4.5,"mute":false}`。输出 H.264 MP4，默认保留第一条音轨并编码为 AAC |

### 查询

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/rounds` | 作品列表。参数：`kind=image|video`，`starred=1|0`，`q=关键词`（匹配提示词、模型或编号，支持 `006` 和 `6`），`order=desc|asc`，`offset`，`limit`（≤1000，0 表示全部） |
| GET | `/api/rounds/{rid}` | 原图 PNG 或视频 MP4。支持 `ETag` / `If-None-Match`（304）与 `Range`（206），可缓存一年。加 `?download=1` 会带 `Content-Disposition` 直接下载 |
| GET | `/api/rounds/{rid}/thumb` | 480px JPEG 缩略图（`has_thumb=true` 才有，不然 404），同样支持 `ETag` / `304` |
| GET | `/api/rounds/{rid}/meta` | 作品对象，外加完整的 `meta` 字段（含 `custom_transformer_repo` / `custom_transformer_file`） |
| GET | `/api/image` | 最新一张图片（FD 安全读取，原子替换不撕裂） |

`GET /api/rounds` 返回：
```json
{"rounds":[], "total":12, "rev":34,
 "stats":{"count":20,"images":18,"videos":2,"starred":3,"bytes":31457280}}
```
`total` 是筛选后的数量，`stats` 是整个作品库的统计。

### 收藏

| 方法 | 路径 | body |
|---|---|---|
| POST / PATCH | `/api/rounds/{rid}/star` | `{"starred": true}` |
| POST | `/api/rounds/star` | `{"ids":["001","002"], "starred": false}`，返回 `{"ok":true,"updated":[…],"starred":false}` |

收藏的作品在批量清理时默认会被跳过。

### 删除旧照片 / 作品

默认是**移入回收站**，保留 7 天后自动彻底删除，期间可以恢复。带 `permanent: true` 会跳过回收站直接删掉，**没法恢复**。

| 方法 | 路径 | 说明 |
|---|---|---|
| DELETE | `/api/rounds/{rid}` | 删一个。`?permanent=1` 表示永久删除。也可调用 `POST /api/rounds/{rid}/delete` |
| POST | `/api/rounds/delete` | 批量删除：`{"ids":["001","002"], "permanent": false}`，一次最多 2000 个 |
| POST | `/api/rounds/cleanup` | 按条件清理旧作品，见下面 |

#### `POST /api/rounds/cleanup`

| 字段 | 说明 |
|---|---|
| `older_than_days` | 删掉 N 天前生成的作品（可以是小数，支持 `0`） |
| `keep_latest` | 只保留最新的 N 个，其余的都删 |
| `max_mb` | 按空间上限（MB）清理：单独使用时，从最旧的未收藏作品开始删直到总占用不超过上限 |
| `kind` | `image` / `video`，不填就是全部 |
| `include_starred` | 默认 `false`，收藏的作品不动 |
| `dry_run` | `true` 只返回会删哪些，不真删 |
| `permanent` | `true` 跳过回收站 |
| `expected_ids` | 执行清理必填：同一组条件预览返回的 `matched` 数组 |

`older_than_days`、`keep_latest`、`max_mb` 至少要填一个。`older_than_days` 和 `keep_latest` 同时填时，要**同时满足**才删：不在最新 N 个里，而且早于 N 天。

`max_mb` 不能与日期或保留数量条件共用。先预览，再用同一组条件和预览的作品编号执行；如果命中的编号变化，服务端返回 HTTP 409，且不会删除任何作品。

### 回收站

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/trash` | `{"items":[作品对象 + deleted_at, purge_at], "count", "bytes", "retention_days", "now"}` |
| GET | `/api/trash/{rid}` | 预览回收站里的原文件 |
| GET | `/api/trash/{rid}/thumb` | 回收站里的缩略图 |
| POST | `/api/trash/restore` | `{"ids":[…]}` → `{"restored":[…],"missing":[…]}`，原编号恢复 |
| POST | `/api/trash/purge` | `{"ids":[…]}` 或 `{"all":true}` → `{"purged":[…],"bytes":N}`，彻底删除 |

服务启动时，以及之后每小时，会自动清掉回收站里超过 7 天的东西。

---

## 6. 参考图、首尾帧与参考视频

`first` 是图片参考列表的首张图，`last` 是独立的尾帧。工作台另设一个 Ref2VA 视频槽位，可与最多 6 张图片组合。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/video-reference` | 请求体为 MP4 二进制，2–15 秒，≤64 MB。返回 `references.video` |
| GET / DELETE | `/api/video-reference?id=<video_reference_id>` | 预览或移除指定参考视频，预览支持 Range |
| GET | `/api/reference?slot=first|last` | 当前槽位里的图片，没设置返回 404 |
| POST | `/api/reference?slot=first|last` | **请求体直接放图片二进制**（PNG / JPEG / WebP，≤ 12MB） |
| DELETE | `/api/reference?slot=first|last` | 清空槽位 |
| POST | `/api/rounds/{rid}/use` | 通过 `{"slot":"video"}` 选择视频作品，或通过 `first` / `last` 选择图片作品；支持 `prepend: true` 在保留已有参考图的同时置为首图 |
| GET / POST / DELETE | `/api/last-frame` | 兼容旧版，等价于 `/api/reference?slot=last` |
| POST | `/api/use-latest-image` | 兼容旧版，把最新图片放进 `first` |

---

## 7. Colab 账号和 Hugging Face

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/colab/status` | 强制同步刷新一次 Colab 状态（平时 `/api/status` 是后台异步刷新） |
| POST | `/api/colab/auth/start` | 返回 `{"auth_url":…}`，在浏览器里打开授权 |
| POST | `/api/colab/auth/complete` | `{"code":"4/0A…"}`，成功后返回 Colab 状态并自动唤醒待跑队列 |
| POST | `/api/colab/auth/logout` | 删掉服务器上保存的 Colab 凭据 |
| POST | `/api/colab/hf-token` | `{"token":"hf_…"}` 保存，空字符串表示清除。格式不对返回 400 |
| POST | `/api/offload/estimate` | 按需调用 [Auto Offload V2 扩散模型显存估算](#auto-offload-v2-扩散模型显存估算)。仅读取仓库元数据，不申请 GPU 或创建生成任务。 |
| POST | `/api/hf/list-loras` | `{"repo_id":"owner/repo","revision":"main"}` → `{"files":["a.safetensors",…]}`，省略分支使用 main |
| POST | `/api/loras/check` | 提交 `mode`、`engine`、`model`、`comfy` 与 `loras`。`checks` 按挂载顺序返回 `repo_id`、`weight_name`、`revision`、`status` 和 `reason`。状态为 `compatible`、`mismatch` 或 `unknown` |
| GET / POST | `/api/loras/recent` | 读取记录或保存一个 `{repo_id,weight_name,scale,revision?}` 挂载。返回 `recent_loras`，同一仓库、分支与文件更新强度并移到最前 |

### `GET /api/colab/resources?endpoint=<endpoint>`

读取当前 Colab 账号已分配的实例，遵循工作台的 Cookie / Bearer 认证。用 `sessions[].endpoint` 的原值进行 URL 编码，省略参数时选取列表中的第一台。响应的 `instances` 包含各台的 endpoint、GPU 型号和规格。状态 `held` 表示选中实例仍在列表中，`empty` 表示账号没有实例，`released` 表示指定 endpoint 已不在当前账号列表中。缺少 Colab 授权时返回 `not_connected`，查询列表失败时返回 `inventory_unavailable`。

- `reading.gpus[]` 提供设备名、利用率百分数和显存已用 / 总字节数。远端主机内存的已用值由 `memory.totalBytes - memory.freeBytes` 算出。缺失数值为 `null`，真实零值为 `0`。
- `reading.sampled_at` 是工作台收到最近一次有效指标的 Unix 秒数。缓存命中或读取失败时保留原时间。失败时当前指标清空，`reading.status` 区分指标缺失、访问受限和实例失联。
- `reading.kernel` 来自所选实例的 Jupyter 内核列表。空列表为 `not_started`，全部空闲为 `idle`，任一忙碌为 `busy`。工作台确认当前任务使用同一 endpoint 时附上 `job_stage`，其他实例上的内核活动独立显示。

工作台通过 OAuth 请求 Colab 后端获取已分配实例列表与运行时凭据，随后由服务端代理读取目标实例的资源指标和内核活动状态。实例列表和各卡采样分别缓存 5 秒，同一卡的并发请求共享采样。

## 8. 工作流节点与执行

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/workflows` | 返回内置模板、自定义模板与 `step_catalog`（含 `input_ports` 与 `template_fields`） |
| POST | `/api/workflows` | 保存自定义模板（自动清空运行局部 `asset_files`，保留 `round_ids` 与 `runtime_endpoint`） |
| DELETE | `/api/workflows/{workflow_id}` | 删除自定义模板 |
| GET | `/api/workflows/runs` | 列出工作流运行记录与草稿 |
| POST | `/api/workflows/runs` | 按 `request_id` 幂等创建运行草稿或从模板新建运行（返回 `201`）；同时将匹配 `request_id` 或可选 `draft_id` 的 `workflow_draft` 会话原子升级为 `workflow_run` 并推送 SSE `session_updated` |
| GET | `/api/workflows/runs/{run_id}` | 读取运行详情（含 `editor_revision`、`step_states`、`assets`、`logs`） |
| PATCH | `/api/workflows/runs/{run_id}` | 按 `if_revision` 条件更新主题或工作流定义（冲突 409 `revision_conflict`，运行中 409 `running_locked`） |
| DELETE | `/api/workflows/runs/{run_id}` | 删除运行、`background=1` 后台步骤会话与镜头/撤销记录、过期该运行的待确认提案，并将指向该运行的交互会话解绑为 `target.kind="none"`（保留全部对话历史与图片；若存在指向该运行的活跃助手回合返回 409 `session_busy`） |
| POST | `/api/workflows/runs/{run_id}/start` | 启动或恢复运行（返回 202；支持 `draft_only` / `from_step_id` / `single_step`） |
| POST | `/api/workflows/runs/{run_id}/resume` | 恢复已暂停或中断的运行（与 `/start` 共享调度器） |
| POST | `/api/workflows/runs/{run_id}/cancel` | 取消运行中的工作流 |
| POST | `/api/workflows/runs/{run_id}/steps/{step_id}/retry` | 重试指定步骤及其下游（`single_step: true` 仅重跑该步） |
| POST | `/api/workflows/runs/{run_id}/steps/{step_id}/adoption` | 按 `shot_id` 采用同类历史作品，传 `round_id`、`if_output_version` 与可选的 `if_revision`。显式 `round_id=null` 取消采用。版本冲突返回 409 |
| POST | `/api/workflows/runs/{run_id}/steps/{step_id}/review` | 传 `if_review_version` 明确将完整旧分镜用于新输入。采用本身不会启动生成，过期请求返回 409 |
| PATCH / POST | `/api/workflows/runs/{run_id}/steps/{step_id}/output` | 提交非空 `output` 补丁，建议同时传 `if_revision` 和 `if_output_version`。单独提交 `shot_edits` 时按镜头代次和字段版本核对。两种请求互斥 |
| POST | `/api/workflows/runs/{run_id}/assets` | 上传运行内图片素材（PNG/JPEG/WebP，≤12 MiB；12–16 MiB 返回 `400 invalid_argument`，超过 16 MiB 返回 `413 payload_too_large`） |
| GET / DELETE | `/api/workflows/runs/{run_id}/assets/{filename}` | 读取原图或 `?thumb=1` 缩略图，或删除素材 |

`step_states` 中的 `input_version`、`output_version` 对应上次提交的有效输入与产出。`stale=true` 表示旧产出仅供参考，`invalidated_by` 标识原因。完整且上游已就绪的旧分镜会带 `review_version`。带 `source_shot_id` 的产出按原镜头关联，重排时不要按位置覆盖。用 `pending_adoptions` 查找当前部分结果中尚未显示的选择。

`/start`、`/resume`、`/retry` 均支持 `if_revision` 和 `clear_checkpoint`。步骤的 `error_code=job_outcome_unknown` 时，先用 `unconfirmed_job_id` 查原任务。普通继续会重新核对，`clear_checkpoint=true` 可丢弃生成断点并重新生成，可能产生额外消耗。仍有任务执行或排队时不能清除断点。

`GET /api/workflows` 的 `step_catalog` 为每种节点返回 `input_ports` 和 `template_fields`。`input_ports` 以配置字段名为键，值包含允许的 `source_types`、表示多输入的 `multiple` 和端口生效条件 `active_when`。`null` 表示始终生效，`{field, equals}` 判断配置字段是否匹配，`{field, empty: true}` 判断配置字段是否为空。连线写在消费节点的 `config` 中。单输入填来源节点 ID，断开时写 `""`。多输入（`ref_sources`、`extra_ref_sources`、`clips_from`）填有序的 ID 数组，断开时写 `[]`（旧记录中的标量 `clips_from` 读取时仍兼容）。数组中的顺序决定参考图/片段顺序。画布位置与步骤列表顺序均可自由调整。

`POST /api/workflows` 保存模板时，服务端清空上传文件的 `asset_files`。旧模板读取时使用同一规则。从模板创建的新运行有自己的上传目录。图库作品 `round_ids` 和明确指定的 `runtime_endpoint` 可随模板复用。

| 输入字段 | 接收节点 | 来源节点 |
|---|---|---|
| `scenes_from` | 网页找图、生图、H3 提示词、生视频 | `llm_script` |
| `ref_sources` | 生图 | `asset_input`、`web_asset_fetch`、`image_gen` |
| `keyframe_from` | H3 提示词、生视频 | `image_gen`、`asset_input` |
| `extra_ref_sources` | H3 提示词、生视频 | `asset_input`、`web_asset_fetch`、`image_gen` |
| `prompts_from` | 生视频 | `h3_prompt` |
| `video_from` | H3 提示词、生视频 | `video_gen`、`video_stitch` |
| `clips_from` | 剪辑合成 | `video_gen` |

脚本与 H3 的 `instruction`、网页找图的 `url` / `search_query` / `instruction` 和生图的 `prompt_template` 会展开模板。允许用 `{{节点ID}}` 引用整个输出，用 `{{节点ID.字段}}` 读取字段。工作流变量使用 `{{vars.变量名}}`，主题使用 `{{topic}}`。生图中的 `scene` 和脚本中的 `scene_count` 优先读取当前步骤的局部值。保存时校验节点 ID、输入类型、失联引用和环。独立节点的输入默认为空。载入旧记录会清理旧目录自动填入且已失效的默认来源，同时保留已有输出。

生图和生视频支持 `config.runtime_endpoint`。具体值绑定一张已持有的 Colab GPU，空字符串表示自动选择已持有的 GPU。每个生成任务都携带 `held_only=true`、`workflow_run_id`、`workflow_step_id` 和 `runtime_endpoint`。Agent 可从 `studio_read_context.held_gpus` 读取 endpoint，用 `studio_edit_workflow` 更新节点的 `config`。

就绪节点并行执行，消费者等待所有上游写入输出。各节点的实时状态在 `run.step_states`，多个节点同时运行时，兼容字段 `current_step_id` 返回其中一个节点。某个节点失败时，其下游保持等待，其他可执行分支可以完成。禁用的节点记为 `skipped`，仍依赖其输出的步骤需要先断开输入或重新启用来源。触发 `pause_after` 后，已开始的分支会先完成，再进入可编辑的暂停状态。继续会使用已提交的输出。重试指定节点会重跑该节点及其传递下游，`single_step=true` 只重跑指定节点。局部重跑要求所选范围以外的上游已完成。单独分支的执行遇到检查点或服务重启时，继续仍遵循原有范围。

`h3_prompt` 与 `video_gen` 在 `config.workflow="ref2va"` 时读取 `video_from`、`extra_ref_sources`，可用作品库的 `video_round_id` 替代 `video_from`。`ref_sources` 与 `extra_ref_sources` 收集参考图时：`asset_input` 广播全部已绑定素材；`web_asset_fetch` 带 `scene_index` 时按镜头匹配（缺镜轮询），无 `scene_index` 时全局广播；`image_gen` 仅产出单张完整图片时（含无 `scenes_from`、`max_scenes=1`、`scene_index=k` 或单图 `bind_rounds`）广播给全部镜头，多镜产出优先匹配 `source_shot_id`，无关联信息的旧记录再按 `scene_index` 匹配。缺失时不以第 1 镜替补。`video_task` 支持 `edit`、`continue`、`motion`。白模模式用第一张参考图提供角色外观，明确选择的上游图片排在关键帧之前。单个完整视频供各镜头共用。多段视频优先匹配镜头身份，旧记录再按 `scene_index` 匹配。缺少相应片段时该步骤报错。H3 提示词步骤会在各镜头的输出里传递视频编号、用途和图片来源。下游参考模式可直接沿用，也可指定新素材。在 `fl2va` 模式下，两个节点也可传递 `last_frame_round_id`。剪辑合成填写了 `clip_round_ids` 时使用手选作品。`video_from`、`extra_ref_sources` 和 `clips_from` 仅在相应模式使用该输入时校验来源和参与调度。切换模式或临时指定手选片段时，暂停使用的连线仍存于配置。恢复相应模式或清空手选列表后，连线重新参与校验和调度。删除来源节点时也会清除暂停使用的连线。

## 创作助手接口

路径以下均相对于 `/api/workflows`，沿用工作台登录。结构化错误形如 `{"error":"简短说明","code":"shot_conflict","details":{}}`。界面按 `code` 选取文案。

助手流中的 `question` 事件携带 `request_id` 和 `questions: [{id, question, header?, detail?, options, multi_select}]`，等待用户选择或输入；`question_resolved` 事件携带同一 `request_id`、`outcome=answered|cancelled`，回答成功时还携带 `answers`。等待用户回答期间暂停普通轮次超时，停止或断线会结束等待。每个问题都需提交一条答案，`selected: []` 且无 `custom` 表示用户明确跳过；不会自动选择推荐项。

DSH 已归档或被阻止的会话沿用 `model_error`，流事件的 `reason` 分别为 `session_archived` 或 `session_blocked`。ColabReel 展示对应原因；用户可在 DSH 取消归档后重试，或在 ColabReel 新建对话。提问交互与这些状态码需要同时更新 ColabReel 和桥接插件，并重新加载插件。

| 方法 | 路径 | 输入与结果 |
|---|---|---|
| POST | `/agent/turn` | 发送 `message`、显式 `target: SessionTarget`（或兼容字段 `workspace`/`run_id`/`draft_id`）、可选 `workflow` 快照、`composer`、`images`、`conversation_key`、`command`、`selected_step` 和 `selected_shot`。若会话当前为 `target.kind="none"` 且调用方给出具体目标，首轮自动原子钉住 `session.target` 并推送 `session_updated`；已钉住会话严格沿用其持久化 `target` 执行（不随浏览器翻页静默漂移）。同步完成校验与租约登记后返回 `202 Accepted`（`{ok: true, turn_id, session_key, scope, model}`），完整生命周期（`started`、`delta`、`done`/`error`/`stopped`、`session_updated`）与宿主端自发轮次（DSH 桌面端及 `/goal` 自动续跑轮次，含 `origin` 与 `target` 字段）统一经 `GET /api/events` 实时推送并落盘。未连接宿主助手时返回 409 `host_disconnected`；同会话忙碌返回 409 `busy`。 |
| POST | `/agent/conversations/{key}/stop` | 用活动轮次的 `turn_id` 停止当前轮次，或在 `/goal` 轮次间隙暂停待续跑的目标。返回 `stopped`。 |
| POST | `/agent/conversations/{key}/answer` | 提交 `turn_id`、`request_id` 和 `answers: [{id, selected, custom?}]`，回答正在等待的助手提问。返回 `accepted`；问题已结束、重复提交或不属于当前轮次时返回 409 `revision_conflict`，`details.reason` 为 `question_expired`。 |
| GET | `/agent/conversations/{key}` | 读取已完成的对话、提案状态及关联操作，记录的 `state` 为 `done`。 |
| POST | `/agent/composer` | 唯一舞台级创作台同步接口（按 `workspace=image\|video` 映射至单键 `composer:image` / `composer:video`），同步草稿与客户端租约并拉取/确认服务端暂存参数补丁。 |
| GET | `/agent/conversations/{key}/timeline` | 按顺序读取当前聊天的请求、写作要求、参考图标签和回复（含 `revision`、`writing`、`pending_question` 及每条记录的 `target`/`editor_saved`/`editor_conflict`/`editor_error_code`）。`?sync=true`（默认）非阻塞触发后台离线补录。 |
| GET | `/agent/conversations/{key}/images/{image_id}` | 登录后读取该会话的聊天图片原件。删除会话或最后一条引用该图的消息退出最近 60 轮历史后，图片随之清理。 |
| DELETE | `/agent/conversations/{key}` | 删除会话并原子登记 `pending_dsh_forgets`，`next_active` 返回最近更新的剩余交互会话，删到最后一条时返回 `null`。回复进行中或宿主端存在活跃回合时返回 409 `session_busy`。 |
| GET | `/agent/sessions` | 跨工作区列出全局交互会话历史（按 `updated_at DESC` 排序，含显式 `target: SessionTarget`），支持 `limit` 与可选 `include_background=false`。 |
| POST | `/agent/sessions` | 创建一段新的全局不可变会话（`as_<32 hex>`、`dsh_session_id === key`），可选 `target: SessionTarget`（默认 `{"kind": "none"}`）与 `title`，不阻塞其他正在运行的会话。 |
| PATCH | `/agent/sessions/{key}/target` | 显式改绑会话的工作目标（请求体为 `SessionTarget`，返回更新后的 `AgentSession`）。会话活跃时返回 409 `session_busy`；非空且已钉住会话离线改绑 fail-closed 返回 503 `host_disconnected`；在线改绑先 `stop_if_active()` 停止远端 `/goal` 并执行 5s 有界 `session_sync` 补录旧目标历史，再原子更新 SQLite 并推送 SSE `session_updated`；空会话允许离线直接改绑。 |
| POST | `/agent/sessions/{key}/sync` | 主动触发该会话的宿主机 `sync_session` 增量补录并返回 `SessionSyncResult`（`synced`/`up_to_date`/`skipped_busy`/`unsupported`/`disconnected`/`not_found`/`epoch_reset`）。 |
| GET / PATCH | `/agent/settings` | 读取或更新助手行为设置：`auto_confirm`（自动确认生成/运行）与 `auto_confirm_held_only`（仅限已持有 GPU 时自动确认）。 |
| WS | `/agent/dsh/bridge` | 宿主机 `colabreel` 反向 WebSocket 隧道；首帧 `hello` 校验配对码（失败关闭 4401，重复接入取代旧连接 4001），`hello_ack` 下发实时 `tools_payload()`、`system_prompt`、`skills` 与建议版本 `min_plugin_version`（`1.7.0`，`1.5.0` 仍可平滑连接并自动降级）。 |
| GET | `/agent/dsh` | 读取宿主助手连接状态（`connected`、`host_profile`、`bridge_token`、`capabilities`、`min_plugin_version`、`plugin_outdated`、可用模型、技能、命令与内置工具清单）。预设排序的 `order` 是向下取整的整数。宿主提供小数排序时，`host_order` 保存原值。 |
| POST | `/agent/dsh/model` | 设置宿主助手的默认模型（`provider`、`model`、`reasoning_effort`）；未连接返回 409 `host_disconnected`。 |
| POST | `/agent/dsh/token/rotate` | 轮换配对码、原子落盘并断开现有连接（4001），返回最新 `DshStatus`。 |
| GET | `/runs/{run_id}/shots` | 按可选的 `step_id` 读取分镜、字段版本及关联作品。 |
| POST | `/runs/{run_id}/steps/{step_id}/shots/rewrite` | 为指定运行的分镜创建候选。可传 `conversation_key` 指定目标匹配或空会话（否则自动复用该运行最近空闲会话或新建 `as_<32 hex>`），以及 `instruction`、`shot_ids`、`field`、`reference_round_ids`。空镜头列表选择该步全部镜头，最多 8 镜。 |
| POST | `/agent/proposals/{proposal_id}/apply` | 分镜采用。默认 `atomicity=all`，`per_shot` 返回已写入项与冲突项。结果含 `undo_id`、`step_output` 和 `run_updated`。 |
| POST | `/agent/proposals/{proposal_id}/reject` | 放弃待采用候选，返回提案。 |
| POST | `/agent/undo/{undo_id}` | 校验分镜当前字段版本并撤销。凭据消费一次。 |
| POST | `/agent/proposals/{proposal_id}/composer-apply` | 按 `{workspace,prompt}` 校验创作台现稿，返回新提示词及可撤销提案。 |
| POST | `/agent/undo/{undo_id}/composer` | 按 `{workspace,prompt}` 校验已采用的提示词，返回恢复值。 |
| GET | `/agent/telemetry` | 返回 30 天内最近 20,000 条的脱敏聚合。 |
| GET | `/agent/operations` | 通过 `scope_key` 筛选账本，`limit` 可选。回读每项的队列、进度与作品。 |
| GET | `/agent/operations/{operation_id}` | 回读单个操作及其 `items`。 |
| POST | `/agent/operations/{operation_id}/approve` | 确认后按冻结素材入队。可传 `held_only` 使用实时已持有的 GPU，或传 `wait_for_gpu` 和 `grab` 执行预提交。重复确认返回当前操作。算力未连接为 400 `colab_unauthed`，队列满为 409 `queue_full`。 |
| POST | `/agent/operations/{operation_id}/retry-failed` | 仅重试失败项，可用 `item_keys` 指定子集，算力选项与批准接口相同。沿用冻结素材及种子，保留成功作品。 |
| POST | `/agent/operations/{operation_id}/cancel` | 取消候选或关联排队与运行中任务。完成项保留。 |
| GET | `/agent/operations/{operation_id}/refs/{slot}` | 读取操作冻结的参考图缩略图。 |
| POST | `/agent/masks` | 传入图片 `source_id` 和 `strokes`。返回 201 与七天有效的 `mask_id`。笔刷大小与坐标归一化。 |
| GET | `/agent/masks/{mask_id}` | 读取蒙版笔迹，供画笔编辑器恢复。 |

`tool` 事件保留 `op` 并可带操作或创作台补丁。`done` 可返回 `proposals`、`run_updated`、`operations`、`composer_patch` 和 `mask_editor`。创作台用发起时的修订号校验参数补丁。聊天记录的 `operation_ids` 按本轮首次触及顺序列出操作，重复 ID 只出现一次。旧字段 `operation_id` 表示最后一次触及的操作。读取只有旧字段的历史时，服务端用该 ID 填充列表。

新版工作台审批和重试会发送 `held_only: true`。实时列表为空时，普通提交按缺少已持有 GPU 处理。需要继续等卡或申请时使用显式的预提交操作。旧调用省略 `held_only` 时沿用原分配规则。回滚到旧镜像后，刷新已打开的工作台标签再批准或重试，使页面与后端使用同一版本。

同一工作流可由多段全局交互会话（`as_<32 hex>`）指向。宿主直接调用工具时按会话持久化 `target: SessionTarget` 加载对应工作流或创作台草稿；若所绑运行已被删除，自动降级为 `target.kind="none"` 并保留聊天记录。使用运行 ID 或 `cr_*` 作对话键的历史旧会话仍保持只读兼容。

普通聊天的 `images` 按数组顺序传给宿主模型。新图使用 `{name, data_url}`，其中 `data_url` 是静态 PNG、JPEG 或 WebP 的 base64 数据 URL。每轮最多 4 张，单张最多 4 MiB、1600 万像素，原图合计最多 8 MiB。只发图片时可传空字符串 `message`。有会话编号时，成功事件和历史消息的 `attachments` 返回 `{id, name, size}`，其中 `size` 为原图字节数。同一会话重试可将这些引用原样放回 `images`。模型返回错误时，时间线上的 `error_code` 和附件可供重试。写作请求原有的 `images` 标签仍位于写作要求中。

宿主提供增量文本时，客户端依次拼接 `{"type":"text_delta","text":"…"}`。终态 `done.message` 是完整 Markdown，单次返回全文的宿主也使用该字段。

`studio_generation` 的提交操作按会话范围、工具动作和 `idempotency_key` 去重。同键同参数返回已有候选，同键异参返回工具错误 `invalid_argument`（进程内 ToolBridge 为 400，对外 `/agent/turn` 返回 202 后在 `GET /api/events` `exchange` 流中推送失败 `tool` 事件）。批准前状态为 `awaiting_approval`。恢复时以预留任务编号向队列和作品核对，结果无法核实时显示 `unknown`，由账本保留记录。`studio_jobs` 的 `retry` 打开相应操作卡，用户可以确认重试单项或全部失败项。

已有步骤输出接口 `PATCH / POST /api/workflows/runs/{run_id}/steps/{step_id}/output` 接受 `shot_edits` 进行字段级版本校验。

## Auto Offload V2 扩散模型显存估算

经工作台身份验证后，调用 `POST /api/offload/estimate`。只有显式调用才读取 Hugging Face 元数据。查询不会创建任务、修改预设或改动现有模型的卸载策略。

```json
{
  "model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "mode": "video",
  "width": 1280,
  "height": 768,
  "frames": 81,
  "guidance": true,
  "available_gib": 24
}
```

- `model` 接受内置生图模型 ID 或 Hugging Face Diffusers 仓库名 `owner/repo`。`mode` 为 `image` 或 `video`，视频必须带 `frames`。宽高单位为像素。`guidance` 默认开启。选择 `qwen-2.1-q5` 时可指定 `gguf_repo` 和 `gguf_file`。
- `repo`、`revision`、`pipeline` 标识本次模型和实际提交。AOv2 按权重索引核对组件、分片和张量名称，浮点参数按每个 2 字节折算。Q5 去噪器按选定 GGUF 的文件大小近似。独立语言模型、单文件仓库和 ComfyUI 工作流不在范围内。
- `components_gib` 和 `weights_gib` 分别为组件权重和总量。`resident_gib` 按总权重加最大工作空间估算，`component_gib` 取逐一载入组件时权重与对应工作空间之和的最大值。若提供可用显存 `available_gib`，两个 `*_headroom_gib` 字段分别返回可用量减去预估值的差，负数表示缺口。未扣安全预留，不作为任务准入条件。
- `scope=image_stages` 复用 AOv2 图片阶段估算。`scope=video_denoise` 只估视频去噪阶段，按时空压缩和分块后的网格估算中间张量，未计编码、视频解码与音频峰值。按单条、256 个文本词元和节省显存的注意力实现估算，不包含参考素材和 LoRA。输出不能保证实际可运行，也不表示增加了视频生成后端。
- `scope=weights_only` 只列可确认的权重。缺少完整分片、无法确认模型几何或不支持特定张量精度时，相应总量、峰值和余量为 `null`，具体原因见 `notes`。完整元数据按仓库和凭据隔离缓存三分钟。每次最多处理 12 个组件和 48 个权重文件，每个 JSON 限 512 KiB，每个 safetensors 头限 2 MiB。
