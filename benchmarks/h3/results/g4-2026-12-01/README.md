# 单卡 H3 G4 实测数据

这些数据来自 ColabReel 业务队列、隔离实验 worker、Colab 资源接口和独立 FFmpeg 解码。执行端为同一台 NVIDIA RTX PRO 6000 Blackwell Server Edition，驱动报告 94.971 GiB GPU 显存，VM 主存为 176.885 GiB。各实验使用的源码修订和缓存条件见[实测报告](../../../../docs/h3-v2-validation.md)。

25 个业务作业都已结束，19 件作品经独立解码核验，按文件摘要共 11 份不同的 MP4。数据包含 1574 条 v2 技术事件、2002 条有效外部采样、16 份配对测量和一组单独列出的 DiffSynth 原生同规格成片。

| 文件 | 内容 |
| --- | --- |
| [runs.csv](runs.csv) | 每个真实作业一行。包含输入场景、请求精度、实际计划、前向次数、排队与运行用时、内存高水位、成片字节数与 SHA-256。空字段表示该部署没有按这一口径记录 |
| [admissions.json](admissions.json) | 自动放置、自动精度与受控回归的分母和终态。逐项保留是否放行、是否明确 CUDA OOM、cgroup 计数变化、软件错误及重试记录 |
| [worker-events.jsonl.gz](worker-events.jsonl.gz) | v2 的技术事件流。包含启动放行、实载后的计划、阶段起止、心跳、真实行数、逐次 CUDA events、读写及传输计量。保留原始尝试内事件序号和相对时间，尝试与桶标识已替换为本数据集内稳定的代号 |
| [external-samples.csv.gz](external-samples.csv.gz) | Colab 资源接口成功返回的整卡及整机离散样本，相对作业开工时间计秒，容量列计字节。目标采样间隔为 8 s，实际间隔可从记录复算 |
| [quality.json](quality.json) | 独立解码的输入配对口径、产物一致性、帧数与时间戳、实际双声道样本、全分辨率 RGB 平均绝对误差、PSNR、相邻帧变化、音频频谱/响度和有记录的时序分区指标 |
| [control-measurements.json](control-measurements.json) | 各组件的权重预算、MMGP 独立计时、DiffSynth 原生 29 次前向与加载/生成/导出边界、下载和释放的权重字节、受控阶段释放与磁盘实验、带或不带历史的决策重放 |
| [SHA256SUMS](SHA256SUMS) | 本目录公开数值文件的内容摘要。用于校验下载与归档 |

## 场景与计时

- `single-image-124` 使用一张 1344 × 768 参考图，输出 768 × 512、124 帧。`four-images-124` 使用四张有序参考图，尺寸为 2048 × 1152、2176 × 1024、1344 × 768、1344 × 768，输出 1280 × 768、124 帧。四图中有两张事故原图和两张同尺寸实图替代件。
- `single-image-243` 使用找回的历史原图 2048 × 1170，输出 1280 × 768、243 帧。`video-345-to-345` 使用原参考片，目标为 1280 × 768、345 帧。所有生成视频均按 24 fps 验证，音轨为 32 kHz 双声道。同一媒体在不同组合中可复用。
- R 编号对应报告中的已交付试验，F 编号代表未产出作品的真实作业。事件和采样可以按这些代号与 CSV 关联。源图片、视频内容、提示词和私有运行标识留在授权实验环境。持有输出文件的读者可以用 CSV 的产物 SHA-256 独立验证文件等价。
- `start_to_file_s` 从业务开工到文件可取，排队另计。`worker_or_bridge_s` 是实验执行入口的实测时长，独立外部引擎的启动/校验/下载边界见报告。序列中的 GPU events 可包含流等待；全阶段计时用不重叠的墙钟边界。
- 读 `allocator_metric` 再比较峰值。PyTorch 原生 allocated、MMGP VMM 自有高水位和外部整卡最大样本是不同的测量。048、049 的早期阶段钩子无效，相应内部峰值留空。整机主存采样使用总量减可用量，进程 RSS 可包含可回收文件页。
- R064 与 R051 使用同顺序四图和匹配的双路采样网格。原生 DiffSynth 在 CPU 生成 BF16 初始噪声，ColabReel 在 CUDA 上连续取 FP32 噪声。两边分别通过全视频、双声道和时间戳检查。跨引擎成片只列格式、活动度及运行开销。

## 复算

从项目根目录运行以下命令即可用 CPU 审核 v2 的放行结果和各阶段预测误差。外部基线、派发前连接错误与受控布局在累计统计中分别报告。

```bash
python -m benchmarks.h3.check_evidence benchmarks/h3/results/g4-2026-12-01
gzip -dc benchmarks/h3/results/g4-2026-12-01/worker-events.jsonl.gz > /tmp/colabreel-h3-g4.jsonl
python -m benchmarks.h3.audit_plans /tmp/colabreel-h3-g4.jsonl
```

画质配对使用整段解码 RGB 和对齐的双声道 PCM。频谱余弦使用 32 ms Hann 窗、16 ms 步长，逐声道统计。按空间阈值拆分时，保持比例将长边缩至 384，使用 (0.2126R+0.7152G+0.0722B) 的亮度，逐帧统计超过给定阈值的面积，再分视频前中后三段汇总。原始播放偏好没有通过客观指标打分。[复验命令](../../README.md) · [音视频比较程序](../../compare_outputs.py) · [设计](../../../../docs/h3-memory-planner.md)
