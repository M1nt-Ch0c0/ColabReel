"""Plot stage predictions and measured denoiser timings for one completed H3 attempt."""
import argparse
from pathlib import Path
import statistics

from draw_studio.colab.h3_telemetry import stage_role, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--attempt", help="defaults to the last completed attempt")
    parser.add_argument("--title", default="H3 Ref2VA")
    args = parser.parse_args()
    rows = [r for r in summarize(args.journal) if r["status"] in ("done", "ok") and "plan" in r]
    if args.attempt:
        rows = [r for r in rows if r["attempt"] == args.attempt]
    if not rows:
        parser.error("a completed attempt with a recorded plan is required")
    row = rows[-1]
    peak = {}
    for name, stage in row["stages"].items():
        role = stage_role(name)
        if role and stage.get("ok") and "allocated" in stage:
            peak[role] = max(peak.get(role, 0), stage["allocated"])
    roles = ("encode", "denoise", "vae")
    predicted = row["plan"].get("stage_gib", {})
    times = [ms / 1000 for ms in row.get("steps", {}).get("device_ms", [])]
    if any(r not in peak or r not in predicted for r in roles) or len(times) < 2:
        parser.error("all three measured phases and multiple timed forwards are required")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    preferred = ("PingFang SC", "Noto Sans CJK SC", "Heiti SC", "Microsoft YaHei")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    chinese = next((name for name in preferred if name in fonts), None)
    if chinese:
        plt.rcParams["font.family"] = chinese
    labels = ["编码", "去噪", "音画 VAE"] if chinese else ["Encode", "Denoise", "VAE"]
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.8), layout="constrained")
    fig.suptitle(args.title, x=.02, ha="left", fontsize=15, weight="bold")
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#e1e6ea", linewidth=.7)
        ax.set_axisbelow(True)
    mem, time = axes
    estimates = [(predicted, "#7099b5", "载入后估算" if chinese else "After loading"),
                 (peak, "#137867", "分配峰值" if chinese else "Measured peak")]
    admission = row.get("admission", {}).get("stage_gib", {})
    if all(k in admission for k in roles):
        estimates.insert(0, (admission, "#acb9c1", "加载前估算" if chinese else "Before loading"))
    group_height = .78 / len(estimates)
    for i, (values, color, legend) in enumerate(estimates):
        offset = (i - (len(estimates) - 1) / 2) * group_height
        series = mem.barh([phase + offset for phase in range(len(roles))], [values[k] for k in roles],
                          height=group_height * .85, color=color, label=legend)
        mem.bar_label(series, fmt="%.1f", fontsize=9, padding=3)
    mem.set(yticks=range(3), yticklabels=labels, xlabel="GPU · GiB")
    mem.invert_yaxis()
    mem.margins(x=.15)
    mem.legend(frameon=False, loc="lower right", ncol=len(estimates), fontsize=9)
    median = statistics.median(times[1:])
    time.grid(axis="x", visible=False)
    time.grid(axis="y", color="#e1e6ea", linewidth=.7)
    time.scatter(range(1, len(times) + 1), times, color="#137867", s=22, zorder=3)
    time.scatter([1], times[:1], color="#ad5e30", s=35, zorder=4)
    time.axhline(median, ls="--", lw=1, color="#657785")
    time.annotate(f"{times[0]:.1f} s", (1, times[0]), xytext=(5, 3), textcoords="offset points")
    steady = "后续中位数" if chinese else "Subsequent median"
    time.annotate(f"{steady} {median:.2f} s", (len(times), median), xytext=(0, 7),
                  textcoords="offset points", ha="right")
    time.set(xlabel="去噪前向序号" if chinese else "Denoiser evaluation",
             ylabel="秒" if chinese else "Seconds", xlim=(0, len(times) + 1), ylim=(0, max(times) * 1.2))
    fig.savefig(args.output, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
