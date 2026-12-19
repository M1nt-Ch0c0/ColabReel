# ColabReel

**From Colab to the next shot.**

ColabReel 是可自托管的开源图像与视频创作工作台。可以从一句提示词或一张参考图开始，在作品库里继续修改、取帧和续拍，再把多个镜头接成一段视频。工作台部署在你自己的电脑或服务器上，生成任务交给 Google Colab 的 GPU。

![ColabReel 创作台，左侧调整提示词，中间预览，右侧检索作品](docs/media/studio.webp)

[看宣传片](docs/media/launch.mp4) · [快速开始](#快速开始) · [创作指南](docs/guide.md) · [部署与运维](docs/deployment.md) · [版本发布](https://github.com/M1nt-Ch0c0/ColabReel/releases)

## 在工作台里做什么

- **把一张图改到满意。** 从提示词生成初稿，拖入参考图继续改；只需要调整一处时，用画笔圈出选区。
- **把已有镜头变成下一段。** 用首尾帧控制画面，用片尾续拍，或者把白模片段的动作和运镜作为参考，配上自己的人设图。
- **把长任务拆成镜头。** 用工作流逐镜生成，在审核点挑选中间结果，再拼接成片。素材、生成参数和成品都能在作品库找回。

![深色工作流画布，可定位节点并逐镜审核](docs/media/node-editor.webp)

以上为本地演示，画面、GPU 和余额均为模拟数据。

<details>
<summary>早期版本演示和宣传片</summary>

![工作台演示，选中参考图后进入视频工作台并续拍](docs/media/workbench-demo.gif)

[高清 MP4](docs/media/workbench-demo.mp4)


![工作台：生成、参考素材与结果预览](docs/media/workbench.webp)

![工作流：逐镜生成和审核](docs/media/workflows.webp)

![工作流演示：选择多镜模板，在审核点检查分镜和关键帧](docs/media/workflows-demo.gif)

[高清 MP4](docs/media/workflows-demo.mp4)

</details>

## 快速开始

准备好 **uv**、**Node.js 22.12+**、**FFmpeg**（含 `ffprobe`），以及一个能申请 Colab GPU 的 Google 账号。首次安装时，用 uv 创建 Python 3.13 虚拟环境，再构建前端。

```bash
git clone https://github.com/M1nt-Ch0c0/ColabReel.git
cd ColabReel
uv venv --python 3.13
uv pip install --python .venv -r requirements.txt
npm --prefix web ci
npm --prefix web run build
cp -n secret.env.example secret.env
chmod 600 secret.env
```

编辑 `secret.env`，将 `password` 和 `token` 替换成各自独立的强随机值。之后每次在项目目录运行以下命令即可启动工作台。

```bash
uv run --python .venv app.py
```

打开 [http://127.0.0.1:8787](http://127.0.0.1:8787)，登录后在「设置 → 账号 → Google Colab」完成授权。

第一次可以先生成一张图，再从作品库选中它，试试「设为参考」；已有素材也可以直接导入。Windows 和 Docker 的配置见[部署与运维](docs/deployment.md)。

Colab GPU 的可用性、配额和费用由你的账号和套餐决定，不保证随时可用。不同模型的显存需求不同。ColabReel 是独立项目，与 Google Colab 无隶属关系。

### 连接 DeepSeek Harness

要让浮窗助手和提示词改写使用 DeepSeek Harness（DSH）里的模型，在运行 DSH 的电脑上安装 `colabreel` 桥接插件。[npm 包](https://www.npmjs.com/package/colabreel) · [GitHub 插件仓库](https://github.com/M1nt-Ch0c0/colabreel-dsh-plugin)

| 安装方式 | 操作 | 安装后 |
| --- | --- | --- |
| 界面安装（推荐） | 打开 DeepSeek Harness →「插件」→「添加插件」→ 输入 `colabreel` | 打开「设置 → ColabReel」配对 |
| 桌面版 CLI | `dsh plugin --profile desktop add colabreel` | 打开 DeepSeek Harness Desktop |
| 网页版 CLI | `dsh plugin --profile web add colabreel` | 运行 `dsh web` |

登录 ColabReel，在「设置 → 助手 → 助手端连接与模型」复制后端地址和配对码。将两项粘贴到 DSH 的「设置 → ColabReel」，点「保存并连接」。回到工作台，点「刷新状态」即可确认连接。[完整配对步骤](docs/deployment.md#连接-deepseek-harness)

## 文档与贡献

- [1.0 候选版设计与验收](docs/v1-architecture.md)涵盖输入变更、逐镜采用、断线恢复与升级回退演练。
- [H3 内存与耗时规划](docs/h3-memory-planner.md) · [G4 实验报告](docs/h3-v2-validation.md) · [复验方法](benchmarks/h3/README.md)
- [创作指南](docs/guide.md)：改图、视频参考、续拍与工作流。
- [部署与运维](docs/deployment.md)：本机运行、环境变量、可选 Docker 配置与自动发布。
- [贡献指南](CONTRIBUTING.md) · [后端设计](docs/backend-redesign.md) · [HTTP API](docs/API.md)

欢迎通过 [Issues](https://github.com/M1nt-Ch0c0/ColabReel/issues) 报告问题或提出建议。按 [MIT License](LICENSE) 开源；外部模型和服务适用各自的许可与条款。
