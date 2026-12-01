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
4. **合并**　核对 PR 最新提交和 Codex Review Summary 中的提交 SHA，确认 Code Review 已完成、阻塞反馈已处理、要求的检查通过。推送修复后，重新核对新 SHA。如果报告仍指向旧提交，可在 PR 讨论中发 `@codex review`。

## 合并检查

`PR policy` 检查标题、正文的类型和范围、三个必填板块，以及 Codex 机器人在该 PR 报告的提交 SHA 和评审结果。等待评审时显示 pending。点击检查详情可查看待处理项。维护者还需要核对普通讨论中的反馈和验证证据。

`main` 的必过检查为 `PR policy` 和 `PR CI`，合并前须解决逐行评审对话。[main 合并规则](.github/rulesets/main-pr-policy.json)

如果另一条 PR 先合入，使用 GitHub 的 Update branch 或把最新 `origin/main` 合入候选分支，等待新 SHA 的产品检查和评审完成。每周或手动运行 **Product CI timing** 可查看合入前各 PR 的运行数、尝试数、失败、取消和实际等待时间。重叠运行只计时一次。最近 20 个样本最后一次成功检查的 P95 超过 8 分钟时会给出提醒。

在仓库中也可用已登录的 GitHub CLI 只读复核某个 PR。命令会列出检查结果和对应的评审报告链接。

```bash
python3 .github/scripts/pr_policy.py 123
```

若评论已更新但检查状态未刷新，可在 Actions 中手动运行「PR policy」，输入 PR 编号复核。如果需要修复检查本身，仓库管理员可在 Settings → Rules → Rulesets 临时停用这条规则，验证修复后恢复 Active。

## 本地开发入口

维护者可以在 Actions 手动运行 **Diagnose a failed product run**，选择 `main` 并输入失败的 Product quality 运行 ID。摘要列出失败任务、可读的 JUnit 报告及已识别的测试。勾选 AI 时，仅将可信源码中已有的测试名、异常类别和任务标识交给 Gemini。可用 `CI_TRIAGE_MODEL` 为诊断单独选模型，默认使用评审的 `GEMINI_MODEL`。建议写在诊断运行的 Summary 中，供维护者复核和补回归用例。

勾选 `use_cpu` 可单独使用托管 runner 的 CPU 分析失败，同时勾选 `use_ai` 时优先使用 Gemini。CPU 路径下载并校验固定版本的 llama.cpp 和约 1.12 GB 的 Qwen2.5-1.5B-Instruct GGUF，只对本次手动诊断生效。模型只在对应任务的预设调查步骤中排序，复跑命令由仓库直接给出。`diagnosis` 附件包含识别后的证据与成功生成的建议。两个选项都关闭时仅展示测试证据。

按[部署与运维](docs/deployment.md#本机运行推荐)安装本地依赖。修改前端、暂时不连接 Colab 时，可用模拟数据预览界面：

```bash
npm --prefix web run dev:mock
```

模拟预览不会申请 GPU，也不能验证真实生成。不同模块的入口和状态归属见[后端设计](docs/backend-redesign.md)，接口见 [HTTP API](docs/API.md)。维护者的发布变量和部署配置见[发布说明](docs/deployment.md#github-自动发布维护者)。


## 在本地复核 PR CI

Colab 协议测试用本地 Jupyter Contents 服务和可回放的 kernel 事件，经由真实的提交接口、队列、文件传输和作品库验收成功、远端错误及释放流程。`Upstream compatibility` 在 worker、模型目录或探针变化时另行运行，也支持手动运行及每周巡检。它匿名核对 HF 文件清单，在 CPU 上加载固定版本及上游最新版本的 Diffusers、ComfyUI 与 GGUF 节点，核对工作流节点、端口和连线两端的类型，包括展开的多参考图输入。两条路径都无需 Colab 凭据、模型权重或 GPU。上游故障显示在独立检查中，详细 SHA 见 Actions 摘要。

使用 Python 3.13、Node 22、pnpm 10.32.1、ffmpeg/ffprobe 和支持 H.264/AAC 的 Chrome，ChromeDriver 需与浏览器匹配。激活 Python 虚拟环境后在仓库根目录运行以下命令。

```bash
uv pip install --python .venv -r requirements-ci.txt
npm --prefix web ci
npm --prefix web run api:check
npm --prefix web run build
npm --prefix web run build:mock
python .github/scripts/run_tests.py core
python .github/scripts/run_tests.py browser
```

前端构建和客户端契约只需要 `requirements.txt` 和 Node。运行浏览器测试时使用 `requirements-ci-light.txt`，运行核心测试时使用完整的 `requirements-ci.txt`。

H3 执行器测试使用小尺寸模型在 CPU 上验证分块、选择性 INT8、磁盘映射与故障恢复。Linux x86-64 的 Python 3.13 测试环境会通过测试依赖清单安装固定版本的 CPU wheel。Windows 和 macOS 可用 `python -m pytest -q tests/test_h3_planner.py::test_event_sink_survives_duplicates_and_concurrent_writers` 单独核对主机的多进程文件锁。

`core` 自动收集产品和 PR 策略测试。`browser` 收集 `tests/test_web_browser*.py`，用生产构建连接本地 FastAPI，并检查可离线打开的 mock 页面。两组使用临时数据和本地服务，无需外部凭据。可用 `COLABREEL_CHROME_BINARY` 和 `COLABREEL_CHROMEDRIVER` 指定浏览器与驱动路径。报告默认放在 `work/ci/`，Actions 的 evidence 附件保留七天，浏览器断言失败时附截图和控制台日志。意外跳过、失败和取消都会阻止汇总检查通过。仅修改根目录 README.md、CONTRIBUTING.md 或 docs/ 下 Markdown 的 PR 会检查差异，并上报同一个 `PR CI` 状态。混合变更、主干推送、标签和手动发布均执行完整检查。

修改接口时，运行 `python .github/scripts/verify_contracts.py`。它让同一份前端客户端分别连接真实 FastAPI 和 Vite mock，验证登录、作品库、幂等建草稿、版本冲突、流式工具事件、停止和重试错误。Actions 另外在各自的 Python 依赖环境中导出基线和候选版本的 OpenAPI，使用 oasdiff 1.41.0 拦截删除路由或破坏兼容的模型变更。需要迁移客户端时先新增兼容入口。

本地可用 `docker build --build-arg BUILD_ID=local -t colabreel:ci .` 和 `python .github/scripts/image_smoke.py colabreel:ci local` 检查实际镜像。测试创建临时数据卷，断开外网，以镜像默认用户启动两次，并验证预设能跨容器保存。
