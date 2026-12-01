# 在自己的运行时复验 H3

本次 G4 实验的逐作业 CSV、按尝试的失败分母、worker 时序、整卡采样与独立音视频测量都可以下载。[实测数据索引](results/g4-2026-12-01/README.md) · [架构图谱](https://colabreel-architecture-atlas.xyjjm1ntch0c0.chatgpt.site/#/p/gen-h3-v2?view=analysis)

同一设备上串行运行对照。先从已有图库确定一组参考图或参考视频，保留输入文件哈希及顺序。固定 prompt、seed、画幅、帧数、采样器、有效前向次数与 LoRA。为保证公平，分别记录首次下载、文件已在本机、进程已加载模型、编译/页缓存状态未知的情况。

## 提交和归档

1. 使用普通视频界面，或把相同的请求提交给已授权的 `POST /api/generate`。视频参数可设置 `h3_precision` 为 `bf16`、`int8_encoder`、`int8_denoiser`、`int8_both` 或 `auto_int8`。历史任务默认为 BF16。现有 `offload_mode` 仍决定是否强制组件级、逐组、全驻留或自动模式。
2. 控制服务的 `COLABREEL_H3_PLANNER` 默认使用 v2。对 BF16 作业可在对照实例上配置 `v1` 执行原生基线，或配置 `shadow` 记录 v2 预测并实际执行原生计划。固定对照时应记录运行的源码版本。将同一配置运行两次可分开进程冷启动与热复用。
3. 保存作业 ID 和作品。读取 `GET /api/queue/<job_id>/memory` 获取尝试、阶段、显存及主存采样、GPU 前向时间和主机终态。原始 JSONL 位于服务数据目录的 `out/telemetry/h3/<job_id>.jsonl`。后续 H3 作业会从最近有可比证据的尝试取校准数据。缺失字段保留为空。真实 sigma 哈希与前向数量由 steps 事件给出。
4. 每次变更一个因素。同画幅但替换素材的结果只能验证该输入形状。低步数的 smoke、29 次前向的成片、已失败尝试分别报告。保留所有失败的用时和最后一个阶段。

本次 CPA 实验用五个文件的内容摘要标记冻结的 worker。从目标 Git 提交的项目根目录运行以下命令，可以独立核对报告中的实验版本。常规 Studio 日志另有自己的短版本标记。

```bash
python - <<'PY'
from hashlib import sha256
from pathlib import Path
import json
folder = Path("draw_studio/colab")
names = ["worker.py", "h3_execution.py", "h3_runner.py", "h3_telemetry.py", "memory_planner.py"]
hashes = {name: sha256((folder / name).read_bytes()).hexdigest() for name in names}
print(sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
PY
```

## 复验开源执行器

要复验两项开源引擎对照，可在自己的参考素材上固定同一组输入并保留校验清单。下表所列的源码版本、比较范围和每一轮的原始耗时均已归档。[对照实测数据](results/g4-2026-12-01/control-measurements.json)

| 引擎 | 复验设置 |
| --- | --- |
| MMGP 4.7.0 + Diffusers | 使用与 ColabReel 相同的 H3 checkpoint、Diffusers 预处理、CUDA 随机流与导出。禁用权重量化和编译。编码器、去噪器预算 32/48 GiB，音画 VAE 的预算均为 0，异步单层预取与 autoPreload 开启。单参考图生成 768 × 512、124 帧，两个 sigma 网格点产生一次真实前向。分别计启动/权重核验、原生调用到导出和单次前向。[固定版 MMGP](https://github.com/deepbeepmeep/WanGP/tree/4f8d5edd93eca2d4f0474d9c21fa913c8ced3fa4/mmgp) |
| DiffSynth-Studio 2.2.4 原生 | 依照 Ref2VA BF16 示例加载四个原生组件，停放与读取为 CPU BF16，准备与计算为 CUDA BF16，显存限额取 GPU 总量减 5 GiB。四图按顺序读入，参考短边 2048，输出 1280 × 768、124 帧。传 `num_inference_steps=29`、`cfg_scale=1`、`flow_shift=12`、`audio_flow_shift=3`、`rand_device="cpu"`，以 24 fps、32 kHz 双声道导出。ColabReel 同规格使用 30 个网格点、实际 29 次前向。对比实际去噪次数、采样网格和解码规格，单列准备原生分片的时间。[固定版 BF16 示例](https://github.com/modelscope/DiffSynth-Studio/blob/f1a21def4c78aebe8c83b8872f424d7eff029412/examples/minimax_h3/model_inference/MiniMax-H3-Ref2VA.py) |

## 计算错误放行和预测误差

在项目根目录运行以下命令。每次尝试计一次，包括回退。最初预算以 `admission` 为准，权重实际载入后以 `plan` 为准。旧部署若在发出任何计划前掉线，另记为缺少放行记录。

```bash
python -m benchmarks.h3.audit_plans /path/to/out/telemetry/h3
```

返回已放行尝试数、明确报告的 OOM、内核重启、完成、回退和其余状态。每行列出对应阶段分配峰值减预测值的有符号差、扣除探针的 worker 时间，以及主机确认交付的时间与排队时间。只有确实测到的阶段参与峰值误差。比较错误放行时一并列出未知原因的终止与尚在执行的尝试。要比较最快计划，还需在相同输入、版本、精度与缓存条件下主动执行其他可行候选，未执行候选没有实测耗时。

对于具备三段完整水位和多次去噪记录的作业，可以用 Matplotlib 绘制阶段峰值与逐次前向耗时。

```bash
python -m benchmarks.h3.plot_run /path/to/job.jsonl h3-phases.png --title "H3 Ref2VA"
```

## 核对输出

本目录的脚本使用 Python、NumPy、FFmpeg 和 ffprobe。独立检查单件或成对比较视频。若要检查 1280 像素宽的原分辨率，指定 `--max-edge 1280`，没有放大处理。

```bash
python benchmarks/h3/compare_outputs.py output.mp4
python benchmarks/h3/compare_outputs.py baseline.mp4 candidate.mp4 --max-edge 1280
python benchmarks/h3/compare_outputs.py baseline.mp4 candidate.mp4 --baseline-run baseline.json --candidate-run candidate.json
```

脚本核对帧数、时间戳、分辨率、音频采样，并统计成对帧/相邻帧差和对齐音频的差异。运行清单只有在实际输入、环境、计时和采样定义可比时才允许计算性能百分比。两条视频的 PSNR 或音频余弦不能单独代表参考身份、动作连贯性、对话质量或人类偏好。

每份运行清单的 `artifact_sha256` 绑定实际 MP4。`condition` 保存 `workflow`、`width`、`height`、`effective_frames`、`fps`、`seed`、`steps`、`sampler`、`scheduler`、`guidance`、`model_revision` 和正负提示词的 `prompt_sha256` / `negative_prompt_sha256`。按输入顺序放入 `references`，每项含 `kind` 和 `sha256`，适配器列表放入 `loras`。`performance` 中的 `gpu_class`、`cache_state`、`timer_scope` 和 `timer_definition` 定义对照环境。缺失字段会在报告中直接列出。

## 在 CPU 上复算报告的图

本目录附两份精简的实机事件文件，只保留画幅、模型技术版本、阶段分配、时序与传输等字段，并替换尝试标识。它们来自两项已完成的作业。整个实验的失败及其他对照见[验证报告](../../docs/h3-v2-validation.md)。

```bash
python -m benchmarks.h3.audit_plans benchmarks/h3/g4-*.sample.jsonl
python -m benchmarks.h3.plot_run benchmarks/h3/g4-edit345.sample.jsonl edit.png --title "G4 · 345 帧参考视频编辑 · BF16"
python -m benchmarks.h3.plot_run benchmarks/h3/g4-four-bf16.sample.jsonl four.png --title "G4 · 四张参考图生成 124 帧 · BF16"
```
