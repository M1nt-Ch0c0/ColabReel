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

1. **开发与自审**　从最新的 `origin/main` 建任务分支和独立 worktree。提交后用 `git diff origin/main...HEAD` 自审完整改动，确认文件归属，在正文记录与改动相关的验证。
2. **开 PR**　以 `main` 为目标分支，填写模板并发起 review。草稿准备好后点「Ready for review」。
3. **处理反馈**　查看 Conversation、Files changed 的逐行评论和正式评审。采纳的意见关联修复提交和测试，保留原实现的意见写明理由。处理完相应对话后再标为已解决。
4. **合并**　确认 `PR CI` 通过且必要评审意见已处理后即可合并。

## 合并检查

`main` 的必过检查仅为 `PR CI`（不强制分支最新、不强制模板正则或机器人评审门禁）。[main 合并规则](.github/rulesets/main-pr-policy.json)

`Product quality` 按改动路径自动选择检查项：

- **仅文档/元数据**（`README.md`、`CONTRIBUTING.md`、`docs/**/*.md`、`.agents/`、PR 模板与 ruleset）：仅做差异空白检查。
- **仅前端**（`web/`）：构建生产与 mock 产物、执行 `npm run api:check` 与 `verify_contracts.py`（若改动 `web/src/features/workflow/agentCopy.ts` 会同时运行后端单测）。
- **后端与单测**（`draw_studio/`、`tests/`）：并行运行前端构建/契约与 2 分片的轻量核心测试 `core`（无需安装 PyTorch）。
- **H3 / 显存卸载相关**（`draw_studio/colab/h3*`、`image_offload.py`、`requirements-ci.txt` 等）：额外运行 `ml` 测试套件。
- **镜像与部署相关**（`Dockerfile`、`requirements.txt`、`app.py`、`deploy/` 等）：额外运行 Docker 镜像构建与持久化卷冒烟测试。
- **Selenium 浏览器测试（`browser`）**：不在普通 PR 或 `push main` 上运行，仅在发版（`v*` tag / `Build, Push to GCP Artifact Registry & Deploy`）时按 4 分片并行执行，或在 Actions 中手动触发 `Product quality` 并勾选 `include_browser` 时运行。修改 `tests/test_web_browser*.py` 的 PR 会自动做语法检查。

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
npm --prefix web ci
npm --prefix web run api:check
npm --prefix web run build
npm --prefix web run build:mock
python .github/scripts/verify_contracts.py
python .github/scripts/run_tests.py core
```

按需运行 H3/卸载 ML 测试（需安装 `requirements-ci.txt`）或浏览器测试（发版门禁项，支持 `--shard K/N`）：

```bash
uv pip install --python .venv -r requirements-ci.txt
python .github/scripts/run_tests.py ml
python .github/scripts/run_tests.py browser
```

`core` 收集全部非浏览器、非 ML 的产品与 CI 脚本单测，仅依赖 `requirements-ci-light.txt` 与 `ffmpeg/ffprobe`。`ml` 运行 H3 与 `image_offload` 的 CPU/PyTorch 测试。`browser` 收集 `tests/test_web_browser*.py`，用生产构建连接本地 FastAPI 并检查可离线打开的 mock 页面，可用 `COLABREEL_CHROME_BINARY` 和 `COLABREEL_CHROMEDRIVER` 指定浏览器与驱动路径。报告默认放在 `work/ci/`，意外跳过、失败和取消都会阻止检查通过。

本地可用 `docker build --build-arg BUILD_ID=local -t colabreel:ci .` 和 `python .github/scripts/image_smoke.py colabreel:ci local` 检查实际镜像。测试创建临时数据卷，断开外网，以镜像默认用户启动两次，并验证预设能跨容器保存。
