# 提交 Pull Request

## 标题与正文

标题使用 `[类型][范围] 具体行为变化`。类型单选，`feature` 用于新增能力或有意改变行为，`bug` 用于修复偏离预期的行为。范围可选 `前端`、`后端`、`文档`、`构建/部署`，多个范围用 `+` 连接。标题与正文的勾选项应一致。

- `[feature][前端+后端] 支持从已有视频的片尾续拍`
- `[bug][后端] 保存工作流时拦住已删除的视频来源`

工作流编辑界面归前端，执行引擎和 Colab worker 归后端。测试跟随它验证的范围。新增贡献指引可用 `[feature][文档]`，纠正文档错误可用 `[bug][文档]`。

GitHub 网页会自动带出模板。具体改动可用模板中的粗体范围标签，也可用 `### 前端` 这样的三级标题分组。通过 CLI 创建时可以先复制模板，填好后用 `gh pr create --body-file <文件>` 提交。[PR 模板](.github/pull_request_template.md)

| 正文板块 | 写什么 |
| --- | --- |
| 类型、范围与目的 | 勾选一个类型和实际涉及的范围。`feature` 写谁能做什么新操作。`bug` 写复现步骤、实际结果和预期结果。 |
| 具体改动 | 按范围分组，每条对应一个可以验证的变化。前端写入口、操作和结果，后端写接口、状态或失败处理。两端共同使用的字段或协议单列说明。 |
| 验证与证据 | 写实际跑过的步骤或命令及结果。界面变化可附截图或短录屏，后端行为给出成功和失败用例。标明模拟、实机和未覆盖的部分。 |
| 兼容与发布（按需） | 涉及旧数据、接口兼容、配置、迁移、发布顺序或特殊回滚操作时填写。 |

例如，同一个跨端 PR 的两条改动可以这样写。

- **前端**　在「白模 + 人设」中选新人设图时替换第一张，后面的服装参考图保留原顺序。
- **后端**　保存工作流时校验 `video_from`。若上游视频步骤已删除，返回校验错误并保留原草稿。

## 从开发到合并

仓库采用 **`main <- dev <- feature/* | fix/*`** 分支流，默认分支为 **`dev`**：

- **日常开发与修复**　从最新的 `origin/dev` 切出 `feature/<slug>` 或 `fix/<slug>` 分支，完成后开 PR 合并到 `dev`。
- **发版推进**　将 `dev` 通过 PR 合并到 `main`，在 `main` 的提交上打 `v*` 标签触发构建与发布。
- **紧急热修**　仅 `hotfix/<slug>` 可直接从 `origin/main` 切出并开 PR 合并到 `main`；合入后需开 PR 将 `main` 回合到 `dev`。

步骤如下：

1. **开发与自审**　从对应的上游分支建任务分支和独立 worktree。提交后用 `git diff origin/dev...HEAD`（热修为 `origin/main...HEAD`）自审完整改动，确认文件归属，在正文记录与改动相关的验证。
2. **开 PR**　日常 PR 目标分支为 `dev`（默认）；仅 `dev` 和 `hotfix/*` 可开向 `main`。填写模板并发起 review，草稿准备好后点「Ready for review」。
3. **处理反馈**　查看 Conversation、Files changed 的逐行评论和正式评审。采纳的意见关联修复提交和测试，保留原实现的意见写明理由。处理完相应对话后再标为已解决。
4. **合并**　确认 `PR CI` 通过且必要评审意见已处理后即可合并。

## 合并检查

`main` 与 `dev` 的必过检查均为 `PR CI`（禁止直推、强推或删分支；不强制分支最新、不强制模板正则或机器人评审门禁）。`scope` 阶段同时校验分支流向（进 `main` 仅允许 `dev` 或 `hotfix/*`，进 `dev` 允许 `feature/*`、`fix/*`、`hotfix/*` 或 `main`）。[分支合并规则](.github/rulesets/main-pr-policy.json)

`Product quality` 按改动路径自动选择检查项：

- **仅文档/元数据**（`README.md`、`CONTRIBUTING.md`、`AGENTS.md`、`docs/**/*.md`、`benchmarks/**/*.md`、`.agents/`、PR 模板与 ruleset）：在 `scope` 阶段做差异空白检查与轻量级文档/打包红线校验（跳过构建与测试分片）。
- **仅前端**（`web/`）：构建生产与 mock 产物、执行 `npm run api:check`、`npm run catalog:check`、`verify_contracts.py`（含真实 `web/dist` 与单文件 `web/dist-mock` 产物检查）以及架构守卫 `tests/test_architecture_guards.py`（若改动 `web/src/features/workflow/agentCopy.ts` 会同时运行 `core`）。
- **仅核心单测或 `ruff.toml`**（普通 `tests/*.py`，不含契约 fixture 与专用 ML 测试）：运行轻量 `ruff check` 与 2 分片轻量 `core`（包含架构守卫 `tests/test_architecture_guards.py`，无需等待前端构建，也无需安装 PyTorch 或 Selenium）。
- **后端生产代码**（`draw_studio/`、`tests/harness_fixture.py`、`tests/http_fixture.py`）：`build` 与 2 分片 `core`（含 `ruff check`）并行执行（`core` 使用合成静态目录，不依赖 `build` 产物）。
- **H3 / 显存卸载 / Colab Worker 相关**（`draw_studio/colab/{__init__,worker,worker_*,qwen_image,model_registry,h3*,image_offload,memory_planner,diffusion_estimate}.py`、`draw_studio/generation/{diffusion_estimate,worker_bundle}.py`、`requirements-ci.txt` 及专用 ML 测试含 `tests/test_worker_bundle.py`）：额外运行 `ml` 测试套件（专用 ML 测试仅跑 `ml` 与 `ruff check`）。
- **镜像与部署相关**（`Dockerfile`、`docker-compose.yml`、`requirements.txt`、`app.py`、`deploy/` 等）：在 `scope` 校验打包红线/YAML/systemd 语法，并运行 Docker 镜像构建、`docker compose config -q` 与持久化卷冒烟测试（确认运行时镜像无 `node`/`npm`/`pnpm` 且包含 `ffmpeg`/`ffprobe`）。
- **Selenium 浏览器测试（`browser`）**：不在普通 PR 或 `push` 上运行，而在以下三种场景按 4 分片并行执行：① 发版打 `v*` 标签（需指向 `main` 上的提交）；② 每周定时巡检（`Weekly browser regression`）；③ Actions 中手动触发并勾选 `include_browser`。修改 `tests/test_web_browser*.py` 或 `requirements-ci-browser.txt` 的 PR 会在 `scope` 自动做轻量级语法、导入符号与依赖清单校验。

## 本地开发入口

按[部署与运维](docs/deployment.md#本机运行推荐)安装本地依赖。修改前端、暂时不连接 Colab 时，可用模拟数据预览界面：

```bash
npm --prefix web run dev:mock
```

模拟预览不会申请 GPU，也不能验证真实生成。不同模块的入口和状态归属见[后端设计](docs/backend-redesign.md)，接口见 [HTTP API](docs/API.md)。维护者的发布变量和部署配置见[发布说明](docs/deployment.md#github-自动发布维护者)。


## 在本地复核 PR CI

Colab 协议测试用本地 Jupyter Contents 服务和可回放的 kernel 事件，经由真实的提交接口、队列、文件传输和作品库验收成功、远端错误及释放流程。`Upstream compatibility` 仅按每周定时巡检或手动触发运行，不占用 PR 时间；它匿名核对 HF 文件清单，在 CPU 上加载固定版本及上游最新版本的 Diffusers、ComfyUI 与 GGUF 节点，核对工作流节点、端口和连线类型，无需 Colab 凭据、模型权重或 GPU。

使用 Python 3.13、Node 22、ffmpeg/ffprobe；若需本地运行浏览器测试，还需匹配版本的 Chrome 与 ChromeDriver。激活 Python 虚拟环境后在仓库根目录按需运行以下命令：

```bash
uv pip install --python .venv -r requirements-ci-light.txt
ruff check app.py draw_studio tests .github/scripts
npm --prefix web ci
PYTHON=.venv/bin/python npm --prefix web run api:check
PYTHON=.venv/bin/python npm --prefix web run catalog:check
npm --prefix web run build
npm --prefix web run build:mock:bundle
.venv/bin/python .github/scripts/verify_contracts.py
.venv/bin/python -m pytest -q tests/test_architecture_guards.py
.venv/bin/python .github/scripts/run_tests.py core
```

按需运行 H3/卸载 ML 测试（需安装 `requirements-ci.txt`）或浏览器测试（需安装 `requirements-ci-browser.txt`，发版门禁项，支持 `--shard K/N`）：

```bash
uv pip install --python .venv -r requirements-ci.txt
.venv/bin/python .github/scripts/run_tests.py ml

uv pip install --python .venv -r requirements-ci-browser.txt
.venv/bin/python .github/scripts/run_tests.py browser
```

`core` 收集全部非浏览器、非 ML 的产品、架构守卫与 CI 脚本单测，仅依赖 `requirements-ci-light.txt` 与 `ffmpeg/ffprobe`，不依赖构建后的 `web/dist`。`ml` 运行 H3 与 `image_offload` 的 CPU/PyTorch 测试。`browser` 收集 `tests/test_web_browser*.py`，依赖 `requirements-ci-browser.txt` 与最新构建的 `web/dist`、`web/dist-mock`，可用 `COLABREEL_CHROME_BINARY` 和 `COLABREEL_CHROMEDRIVER` 指定浏览器与驱动路径。报告默认放在 `work/ci/`，意外跳过、失败和取消都会阻止检查通过。

工程契约、锁顺序、环境隔离与代码生成规则见根目录 [AGENTS.md](AGENTS.md)。

本地可用 `docker build --build-arg BUILD_ID=local --build-arg RELEASE_VERSION=dev -t colabreel:ci .` 和 `python3 .github/scripts/image_smoke.py colabreel:ci local dev` 检查实际镜像。测试创建临时数据卷，断开外网，以镜像默认用户（UID 1000）启动两次，校验运行时镜像无 Node/npm/pnpm、有 FFmpeg/ffprobe、统一错误信封与跨容器预设持久化。
