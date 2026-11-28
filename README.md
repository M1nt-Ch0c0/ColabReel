# ColabReel

**From Colab to the next shot.**

ColabReel 是可自托管的开源图像与视频创作工作台。可以从一句提示词或一张参考图开始，在作品库里继续修改、取帧和续拍，再把多个镜头接成一段视频。工作台部署在你自己的电脑或服务器上，生成任务交给 Google Colab 的 GPU。

![ColabReel 项目封面](docs/media/cover.webp)

[看宣传片](docs/media/launch.mp4) · [快速开始](#快速开始) · [创作指南](docs/guide.md) · [部署与运维](docs/deployment.md) · [版本发布](https://github.com/M1nt-Ch0c0/colab-playground/releases)

## 在工作台里做什么

- **把一张图改到满意。** 从提示词生成初稿，拖入参考图继续改；只需要调整一处时，用画笔圈出选区。
- **把已有镜头变成下一段。** 用首尾帧控制画面，用片尾续拍，或者把白模片段的动作和运镜作为参考，配上自己的人设图。
- **把长任务拆成镜头。** 用工作流逐镜生成，在审核点挑选中间结果，再拼接成片。素材、生成参数和成品都能在作品库找回。

![工作台演示：选中参考图，进入视频工作台，再从已有片段续拍](docs/media/workbench-demo.gif)

[高清 MP4](docs/media/workbench-demo.mp4)

<details>
<summary>查看界面截图和分镜审核演示</summary>

![工作台：生成、参考素材与结果预览](docs/media/workbench.webp)

![工作流：逐镜生成和审核](docs/media/workflows.webp)

![工作流演示：选择多镜模板，在审核点检查分镜和关键帧](docs/media/workflows-demo.gif)

[高清 MP4](docs/media/workflows-demo.mp4)

</details>

界面录自本地演示，使用样例素材，未连接 Colab GPU。

## 快速开始

准备好 **Python 3.13**、**Node.js 22.12+**、**FFmpeg**（含 `ffprobe`），以及一个能申请 Colab GPU 的 Google 账号。下载项目后，在项目目录直接在本机安装并启动：

```bash
git clone https://github.com/M1nt-Ch0c0/colab-playground.git
cd colab-playground
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm --prefix web ci
npm --prefix web run build
cp -n secret.env.example secret.env
chmod 600 secret.env
```

编辑 `secret.env`，将 `password` 和 `token` 替换成各自独立的强随机值，然后启动：

```bash
python3 app.py
```

打开 [http://127.0.0.1:8787](http://127.0.0.1:8787)，登录后在「设置 → Google Colab」完成授权。启动 ColabReel 时会同时在本地拉起完整的 `dsh-web` 伴随服务（默认 [http://127.0.0.1:3080](http://127.0.0.1:3080)），并将 ColabReel 注册为其中的 `colabreel` 模式与内置技能插件：你可以在 `dsh-web` 自由配置模型、插件、Skills 与 MCP，并在 ColabReel 的轻量对话浮窗和提示词改写中直接复用。

第一次可以先生成一张图，再从作品库选中它，试试「设为参考」；已有素材也可以直接导入。Windows PowerShell 的激活命令与可选容器化配置见[部署与运维](docs/deployment.md)。

Colab GPU 的可用性、配额和费用由你的账号和套餐决定，不保证随时可用。不同模型的显存需求不同。ColabReel 是独立项目，与 Google Colab 无隶属关系。

## 文档与贡献

- [创作指南](docs/guide.md)：改图、视频参考、续拍与工作流。
- [部署与运维](docs/deployment.md)：本机运行、环境变量、可选 Docker 配置与自动发布。
- [贡献指南](CONTRIBUTING.md) · [后端设计](docs/backend-redesign.md) · [HTTP API](docs/API.md)

欢迎通过 [Issues](https://github.com/M1nt-Ch0c0/colab-playground/issues) 报告问题或提出建议。按 [MIT License](LICENSE) 开源；外部模型和服务适用各自的许可与条款。
