# 部署与运维

ColabReel 面向个人自托管工作台，推荐在本机直接运行（见[快速开始](../README.md#快速开始)）。工作台、作品库、队列与配对凭据由本地运行目录保存，生成任务需要访问 Google Colab；部署成功不代表账号有可用的 GPU 或额度。

## 本机运行（推荐）

安装 uv、Node.js 22.12+ 和 FFmpeg（含 `ffprobe`，视频相关功能需要）。首次安装时，在项目目录创建 Python 3.13 虚拟环境并构建前端。

```bash
uv venv --python 3.13
uv pip install --python .venv -r requirements.txt
npm --prefix web ci
npm --prefix web run build
```

如果项目目录里还没有 `secret.env`，将 `secret.env.example` 复制为 `secret.env`（PowerShell 可用 `Copy-Item secret.env.example secret.env`）。macOS 和 Linux 下用 `chmod 600 secret.env` 限制读取权限。将其中的 `password` 和 `token` 改为各自独立的强随机值。

在项目目录运行以下命令，uv 会使用项目的 `.venv`。启动后从本机浏览器访问 [http://127.0.0.1:8787](http://127.0.0.1:8787)。

```bash
uv run --python .venv app.py
```

## 连接 DeepSeek Harness

在运行 DeepSeek Harness（DSH）的机器上，给平时使用的客户端安装 `colabreel` 桥接插件。插件让 ColabReel 使用该客户端配置的模型、插件、Skills 和 MCP 服务。[npm 包](https://www.npmjs.com/package/colabreel) · [GitHub 插件仓库](https://github.com/M1nt-Ch0c0/colabreel-dsh-plugin)

### 界面安装（推荐）

打开 DeepSeek Harness（桌面端或已启动的 `dsh web` 网页端），进入左侧「插件（Plugins）」页，点击右上角「添加插件」，直接输入 `colabreel` 并安装。

### 命令行安装

桌面版（`desktop`）：

```bash
dsh plugin --profile desktop add colabreel
```

网页版（`web`）：

```bash
dsh plugin --profile web add colabreel
dsh web
```

### 配对并验证

1. 登录 ColabReel，打开「设置 → 助手端连接与模型」，复制「后端地址」和「配对码」。
2. 打开 DSH 的「设置 → ColabReel」，填入后端地址和配对码，点「保存并连接」。同机部署的默认地址是 `http://127.0.0.1:8787`。分开部署时，填写从 DSH 所在机器能访问的工作台地址。
3. 回到 ColabReel，点「刷新状态」。看到「已连接 · 桌面端」或「已连接 · 网页端」即表示配对成功，可以在「默认模型」中选择 DSH 已配置的模型。

从工作台浮窗发起的会话使用 DSH 的默认模式。插件为该会话注册创作工具和图像、视频提示词技能。工作台每次发送聊天消息时都会附上工作台 Skill 正文，以及当前工作流或创作台的操作示例。助手从已配对的工作台读取草稿和素材，因此 DSH 和工作台可分别部署。插件 1.1.1 支持在工作台聊天中补充缺少的信息。在 DSH 中直接新建的聊天沿用所选模式自身的配置。

如果在 DSH 运行期间安装插件，设置面板可能先于后端接口加载。点「保存并连接」或「测试连接」时若看到 HTTP 404 或 `Unexpected end of JSON input`，桌面版可完全退出应用后重新打开，网页版可在原终端按 Ctrl+C 后重新运行 `dsh web`。随后再打开插件设置并配对。

插件根据后端地址自动连接 WebSocket 接口 `/api/workflows/agent/dsh/bridge`。ColabReel 默认将配对码保存在 `$QP_ROOT/private/dsh-bridge.json`，文件权限为 `0600`。设置 `QP_DSH_ENABLED=0` 可关闭桥接。

助手回合不设固定时长：只要助手端持续有动静（输出文字、调用工具、返回结果），回合就会继续。只有连续 180 秒没有任何动静才判为超时；工具调用执行期间不计入这 180 秒。单个回合最长 30 分钟；等待用户回答问题的时间不计入这两个时限。超时后，服务日志会记一条 `Host turn … timed out`，写明是哪种时限触发、已用时长、事件数和工具调用数。提示词改写回合仍按原有的固定时长执行。

## Docker（可选）

如果希望使用容器隔离环境，也可通过 `docker compose up -d --build` 启动（先在项目目录准备 `data/secret.env` 并设置 `0600` 权限）。`docker-compose.yml` 缺省只把服务发布到宿主机的 `127.0.0.1:8787`，容器里的 `/data` 映射到项目根目录下的 `data/`。容器进程以 UID 1000 运行；如果新建的数据目录或配置文件不可读写，请在宿主机将归属调整为运行用户，不要放宽凭据文件的权限。

- 对外访问时使用 HTTPS 反向代理和适当的访问限制，不要直接开放后端端口。若代理转发客户端地址，只信任自己的入口代理。Colab 工作进程在远端下载模型权重；宿主机保存运行配置、队列、素材和成品。
- 代理线路可在设置页「出口线路」中单独命名、测试、切换和删除，编辑时地址留空会保留原凭据。模型凭据与扩展能力统一由已连接的宿主机助手端维护；若配对码泄露，可在「设置 → 助手端连接与模型」点击重置。
- **Docker 网络与宿主机代理**：容器默认不会继承宿主机的系统代理（如 `127.0.0.1:7890`）。在受限网络下，请在授权 Google Colab 前先在「设置 → 出口线路」添加代理并测试通过，或通过本地 `docker-compose.override.yml` 传入 `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY`。容器内访问宿主机代理不能填 `127.0.0.1`，需改用宿主机网关地址（Docker Desktop 使用 `host.docker.internal`，Colima 使用宿主机网桥 IP 如 `192.168.5.2`），并在代理软件中允许局域网连接。
- 停服后备份整个数据目录，包括作品、队列、工作流、配置与 `private/dsh-bridge.json`；备份包含敏感凭据，应加密保存。不要在同一数据卷上并行运行两个实例。

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `QP_ROOT` | 程序所在目录（Docker 内为 `/data`） | 数据与凭据存放根目录 |
| `QP_SECRET` | `$QP_ROOT/secret.env` | 配置文件路径 |
| `QP_HOST` | `127.0.0.1`（Docker 内为 `0.0.0.0`） | 监听地址 |
| `QP_PORT` | `8787` | 监听端口 |
| `QP_DSH_ENABLED` | `1` | 是否启用宿主机助手端反向 WebSocket 桥接 |
| `QP_DSH_BRIDGE_TOKEN` | 自动生成 | 可选；覆盖 `$QP_ROOT/private/dsh-bridge.json` 中的配对码 |
| `QP_IDLE_SECONDS` | `600` | 本次进程和登录新申请实例的空闲释放秒数。可调 5–60 分钟或关闭。重启前及借用的实例需手动释放 |
| `QP_TRASH_DAYS` | `7` | 回收站自动清理保留天数 |

## GitHub 自动发布（维护者）

工作台左上角和 `/healthz` 的 `version` 显示当前镜像的版本。推送 Git 标签后，这里显示完整标签（例如 `v1.2.3`）。从分支手动发布时显示 `git-` 加提交短 SHA。本地运行默认显示 `dev`，可用 `QP_RELEASE_VERSION` 指定版本，自建镜像时可传 `--build-arg RELEASE_VERSION=...`。

推送指向 `main` 分支提交的 `v*` 标签（先通过 `dev -> main` 或 `hotfix/* -> main` 合并）或手动运行 `Build, Push to GCP Artifact Registry & Deploy` 会先校验标签归属 `main` 并执行完整测试。镜像发布目标由 GitHub 仓库的 **Settings → Secrets and variables → Actions** 提供。

| 类型 | 名称 | 用途 |
|---|---|---|
| Variable | `IMAGE_REPO` | 完整 Artifact Registry 镜像路径，格式为 `LOCATION-docker.pkg.dev/PROJECT/REPOSITORY/IMAGE`，省略标签 |
| Secret | `GCP_AR_SA_KEY` | 有镜像推送权限的服务账号凭据 |
| Variable | `DOKPLOY_URL` | 可选部署的 Dokploy HTTPS 根地址 |
| Variable | `APP_HEALTH_URL` | 目标应用完整的 `/healthz` 地址，部署前检查空闲，部署后确认实际运行的构建 |
| Secrets | `DOKPLOY_API_KEY`、`DOKPLOY_APP_ID` | 目标 Dokploy 应用的部署凭据和 ID |
| Secrets | `CF_ACCESS_CLIENT_ID`、`CF_ACCESS_CLIENT_SECRET` | 可选，仅用于受 Cloudflare Access 保护的 Dokploy 入口 |

配置前两项会推送带版本标签的镜像（最终运行时镜像仅含 Python 3.13、FFmpeg 与构建好的 `web/dist`，不含 Node/npm/pnpm）；若推送 `v*` 标签时缺少 `IMAGE_REPO` 或 `GCP_AR_SA_KEY`，发布工作流会直接失败而不是静默跳过。部署任务按目标应用串行排队（`cancel-in-progress: false`），并在同一标签重跑时附带尝试后缀避免覆盖旧镜像。工作流先按注册表返回的 digest 拉取镜像，验证启动、登录、静态资源、无 Node 工具链和数据卷恢复；若已补齐 Dokploy 部署配置，则在目标服务空闲时提交已核验 digest 的版本标签、触发部署并等待健康接口返回本次运行的 `build_id` 与版本，全部通过后再将 `:latest` 指向该 digest（未启用 Dokploy 时在 digest 冒烟通过后推进 `:latest`）。五分钟后仍读到旧构建或无法访问时，发布检查会失败且不会推进 `:latest`。手动触发的 `force_deploy` 会跳过空闲等待，可能打断正在运行的任务。强制部署时若省略 `APP_HEALTH_URL`，工作流只能确认 Dokploy 已接受请求。

在 Dokploy 的 Swarm 设置中，将副本数设为 1，更新和回滚的 `Order` 都设为 `stop-first`。进程会独占数据卷上的 SQLite 锁，需要先停止旧容器再启动新容器。切换期间服务会短暂不可用。

## 安全与访问

- **凭据保护**：`secret.env`、`colab_token.json`、`hf_token.txt` 和 `private/` 下的模型与代理配置均只存服务端且权限为 `0600`，日志自动脱敏 Hugging Face Token 与代理账密，网页端绝不回显代理密码。
- **反暴力登录**：同一 IP 10 分钟内输错密码 8 次自动限流（HTTP 429）。
- **接口文档**：所有接口均支持浏览器 Cookie 或 `Authorization: Bearer <token>` 自动化调用，详见 [HTTP API](API.md)。
