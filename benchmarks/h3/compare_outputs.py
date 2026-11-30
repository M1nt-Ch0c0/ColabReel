#!/usr/bin/env python3
"""Private CPU-only checks for paired MiniMax-H3 exports. Requires NumPy and FFmpeg."""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np


def command(argv):
    completed = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if completed.returncode:
        raise ValueError(f"{argv[0]} could not decode or inspect this media")
    return completed.stdout


def probe(path, *args):
    return json.loads(command(["ffprobe", "-v", "error", *args, "-of", "json", str(path)]))


def media(path):
    streams = probe(path, "-show_streams")["streams"]
    videos = [s for s in streams if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")]
    audios = [s for s in streams if s["codec_type"] == "audio"]
    if len(videos) != 1 or len(audios) > 1:
        raise ValueError("expected one video track and at most one audio track")
    v = videos[0]
    rows = probe(path, "-select_streams", str(v["index"]), "-show_frames", "-show_entries",
                 "frame=best_effort_timestamp_time")["frames"]
    if not rows or any("best_effort_timestamp_time" not in row for row in rows):
        raise ValueError("video frame timestamps are unavailable")
    times = np.array([float(row["best_effort_timestamp_time"]) for row in rows])
    fps = Fraction(v["avg_frame_rate"])
    if fps <= 0:
        raise ValueError("video frame rate is unavailable")
    step = 1 / float(fps)
    tick = float(Fraction(v["time_base"]))
    monotonic = bool(np.all(np.diff(times) > 0))
    cadence_error = float(np.max(np.abs(np.diff(times) - step), initial=0))
    out = {"video_codec": v["codec_name"], "video_pixel_format": v.get("pix_fmt"),
           "video_color_tags": {k:v.get(k) for k in ("color_range", "color_space", "color_transfer", "color_primaries")},
           "width": v["width"], "height": v["height"], "fps": str(fps),
           "actual_video_frames": len(rows), "video_start_s": float(times[0]),
           "video_duration_s": float(times[-1] - times[0] + step), "pts_monotonic": monotonic,
           "timestamp_tick_s": tick, "max_frame_interval_error_ms": 1000 * cadence_error,
           "constant_cadence": bool(monotonic and cadence_error <= max(2e-5, tick + 2e-6, step * .01)),
           "audio": None}
    audio_samples = None
    if audios:
        a = audios[0]
        rate, channels = int(a["sample_rate"]), a["channels"]
        start = float(a.get("start_time", times[0]))
        pcm = command(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", f"0:{a['index']}",
                       "-vn", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"])
        audio_samples = np.frombuffer(pcm, dtype="<f4").reshape(-1, channels)
        if not len(audio_samples) or not np.isfinite(audio_samples).all():
            raise ValueError("invalid audio samples")
        duration = len(audio_samples) / rate
        out["audio"] = {"codec": a["codec_name"], "rate_hz": rate, "channels": channels,
                        "layout": a.get("channel_layout"), "decoded_samples": len(audio_samples),
                        "pcm_duration_s": duration, "stream_duration_s": float(a["duration"]) if "duration" in a else None,
                        "start_offset_from_video_s": start - times[0],
                        "pcm_end_offset_from_video_s": start + duration - (times[0] + out["video_duration_s"]),
                        "rms_per_channel": np.sqrt(np.mean(audio_samples.astype(np.float64) ** 2, axis=0)).tolist()}
    return out, times, audio_samples, v["index"]


@contextmanager
def decoded_rgb(path, index, width, height):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", f"0:{index}", "-an",
            "-vf", f"scale={width}:{height}:flags=area", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
            "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            yield proc.stdout
            if proc.wait() != 0:
                raise ValueError("RGB frame decode failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def video_metrics(paths, indices, info, max_edge):
    w, h = info["width"], info["height"]
    scale = min(1., max_edge / max(w, h))
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    size = w * h * 3
    maes, square_sum, temporal_sum, previous = [], 0., 0., None
    with decoded_rgb(paths[0], indices[0], w, h) as left, decoded_rgb(paths[1], indices[1], w, h) as right:
        for _ in range(info["actual_video_frames"]):
            raw_a, raw_b = left.read(size), right.read(size)
            if len(raw_a) != size or len(raw_b) != size:
                raise ValueError("decoded video ended before the expected frame count")
            delta = np.frombuffer(raw_b, dtype=np.uint8).astype(np.float32) - np.frombuffer(raw_a, dtype=np.uint8)
            delta = delta.reshape(h, w, 3)
            maes.append(float(np.mean(np.abs(delta))))
            square_sum += float(np.sum(delta * delta, dtype=np.float64))
            luma_delta = delta @ np.array([.2126, .7152, .0722], dtype=np.float32)
            if previous is not None:
                temporal_sum += float(np.mean(np.abs(luma_delta - previous)))
            previous = luma_delta
        if left.read(1) or right.read(1):
            raise ValueError("decoded video exceeded the expected frame count")
    mse = square_sum / (len(maes) * size)
    return {"analysis_width": w, "analysis_height": h, "frames_compared": len(maes),
            "rgb_mean_absolute_error_0_255": float(np.mean(maes)),
            "rgb_frame_mae_p95_0_255": float(np.percentile(maes, 95)), "rgb_rmse_0_255": math.sqrt(mse),
            "psnr_db": 10 * math.log10(255 ** 2 / mse) if mse > 0 else None, "exact_at_analysis_scale": mse == 0,
            "temporal_luma_delta_mae_0_255": temporal_sum / (len(maes) - 1) if len(maes) > 1 else None}


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not na or not nb:
        return None
    return float(np.clip(np.dot(a, b) / (na * nb), -1., 1.))


def audio_metrics(a, b, rate):
    a, b = a.astype(np.float64), b.astype(np.float64)
    window = max(32, round(rate * .032))
    hop = window // 2
    taper = np.hanning(window)
    def spectra(channel):
        if len(channel) < window:
            channel = np.pad(channel, (0, window - len(channel)))
        frames = np.lib.stride_tricks.sliding_window_view(channel, window)[::hop]
        return np.abs(np.fft.rfft(frames * taper, axis=1)).ravel()
    diff = b - a
    return {"sample_pairs_per_channel": len(a), "window_samples": window, "hop_samples": hop,
            "exact_decoded_pcm": bool(np.all(diff == 0)), "pcm_delta_rms_per_channel": np.sqrt(np.mean(diff ** 2, axis=0)).tolist(),
            "waveform_cosine_per_channel": [cosine(x, y) for x, y in zip(a.T, b.T)],
            "magnitude_spectrum_cosine_per_channel": [cosine(spectra(x), spectra(y)) for x, y in zip(a.T, b.T)]}


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

def bind_artifact(path, manifest):
    expected = (manifest or {}).get("artifact_sha256")
    if not expected:
        return "unverified_missing_digest"
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        while chunk := reader.read(1024 * 1024):
            digest.update(chunk)
    return "matched" if digest.hexdigest() == expected else "mismatch"


CONDITION_KEYS = {"workflow", "width", "height", "effective_frames", "fps", "seed", "steps", "sampler", "scheduler",
                  "guidance", "model_revision", "prompt_sha256", "negative_prompt_sha256", "references", "loras"}


def condition_check(a, b):
    if not a or not b:
        return {"status": "unverified_missing_manifest"}
    ac, bc = a.get("condition", {}), b.get("condition", {})
    missing = sorted(k for k in CONDITION_KEYS if ac.get(k) is None or bc.get(k) is None)
    differing = sorted(key for key in ac.keys() & bc.keys() if key not in missing and ac[key] != bc[key])
    if differing:
        return {"status": "mismatch", "differing_fields": differing}
    if missing:
        return {"status": "unverified_missing_fields", "missing_fields": missing}
    unshared = sorted(ac.keys() ^ bc.keys())
    if unshared:
        return {"status": "unverified_missing_fields", "missing_fields": unshared}
    def digest(value):
        return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())
    if not isinstance(ac["references"], list) or not isinstance(ac["loras"], list) or any(ac[k] is None for k in CONDITION_KEYS):
        raise ValueError("condition contains unknown inputs")
    if not all(digest(ac[k]) for k in ("prompt_sha256", "negative_prompt_sha256")):
        raise ValueError("condition requires exact prompt and negative prompt digests")
    if any(not isinstance(r, dict) or r.get("kind") not in ("image", "video", "audio") or not digest(r.get("sha256"))
           for r in ac["references"]):
        raise ValueError("condition requires ordered reference kinds and content digests")
    return {"status": "matched_manifest", "condition_sha256": sha(ac)}


def performance(a, b, paired):
    if not a or not b:
        return {"status": "unverified_missing_manifest"}
    fields = ("wall_s", "denoise_s", "cuda_allocated_peak_gib", "cuda_reserved_peak_gib", "device_used_sampled_peak_gib",
              "host_used_sampled_peak_gib", "host_rss_peak_gib")
    runs = [m.get("performance", {}) for m in (a, b)]
    required_context = {"gpu_class", "cache_state", "timer_scope", "timer_definition"}
    missing = sorted(k for k in required_context if any(not r.get(k) for r in runs))
    different = sorted(k for k in required_context if runs[0].get(k) != runs[1].get(k))
    gate = paired and not different and not missing
    result = {"comparable_context": bool(gate), "missing_context_fields": missing, "unequal_context_fields": different}
    for f in fields:
        values = [r.get(f) for r in runs]
        if all(v is None for v in values):
            continue
        if any(v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0) for v in values):
            raise ValueError(f"invalid {f} value")
        result[f] = {"baseline": values[0], "candidate": values[1]}
        sampling_ok = True
        if f in {"device_used_sampled_peak_gib", "host_used_sampled_peak_gib", "host_rss_peak_gib"}:
            periods = [r.get("sample_period_s") for r in runs]
            sampling_ok = all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0 for t in periods) and periods[0] == periods[1]
            result[f]["sample_period_s"] = periods
        if f.endswith("_gib"):
            definitions = [r.get("peak_definitions", {}).get(f) for r in runs]
            sampling_ok = sampling_ok and bool(definitions[0]) and definitions[0] == definitions[1]
            result[f]["same_peak_definition"] = all(v is not None for v in values) and bool(definitions[0]) and definitions[0] == definitions[1]
        if gate and sampling_ok and all(v is not None for v in values) and values[0] > 0:
            result[f]["candidate_change_pct"] = 100 * (values[1] / values[0] - 1)
    return result


def audit(info, expect):
    issues = []
    if not info["constant_cadence"]:
        issues.append("irregular_video_cadence")
    if not info["audio"]:
        issues.append("missing_audio")
    else:
        audio = info["audio"]
        tolerance = max(2 / float(Fraction(info["fps"])), 2048 / audio["rate_hz"])
        if abs(audio["start_offset_from_video_s"]) > tolerance:
            issues.append("audio_video_start_offset")
        if abs(audio["pcm_end_offset_from_video_s"]) > tolerance:
            issues.append("audio_video_end_offset")
    if expect:
        for c, k in (("width", "width"), ("height", "height"), ("effective_frames", "actual_video_frames"), ("fps", "fps")):
            if c in expect and Fraction(str(expect[c])) != Fraction(str(info[k])):
                issues.append("unexpected_" + c)
    return issues


def report(opts):
    paths = [opts.baseline.resolve()] + ([opts.candidate.resolve()] if opts.candidate else [])
    manifests = [json.loads(p.read_text()) if p else None for p in (opts.baseline_run, opts.candidate_run)]
    decoded = [media(p) for p in paths]
    out = {"version": 1, "baseline": decoded[0][0], "baseline_issues": audit(decoded[0][0], (manifests[0] or {}).get("condition"))}
    binding = [bind_artifact(path, manifest) for path, manifest in zip(paths, manifests)]
    out["artifact_binding"] = dict(zip(("baseline","candidate"), binding))
    if len(decoded) == 1:
        return out
    (a, at, aa, ai), (b, bt, ba, bi) = decoded
    out.update(candidate=b, candidate_issues=audit(b, (manifests[1] or {}).get("condition")),
               input_pairing=condition_check(*manifests))
    if "mismatch" in binding:
        out["input_pairing"]["status"] = "mismatch_artifact"
    elif out["input_pairing"]["status"] == "matched_manifest" and any(s != "matched" for s in binding):
        out["input_pairing"]["status"] = "unverified_missing_artifact_binding"
    matched = out["input_pairing"]["status"] == "matched_manifest"
    out["performance"] = performance(*manifests, matched and not out["baseline_issues"] and not out["candidate_issues"])
    if out["input_pairing"]["status"] in ("mismatch", "mismatch_artifact"):
        out["comparison_skipped"] = "input_mismatch"
        return out
    if any(a[k] != b[k] for k in ("fps", "width", "height", "actual_video_frames")) or not a["pts_monotonic"] or not b["pts_monotonic"]:
        out["video_comparison_skipped"] = "geometry_frame_count_or_rate_mismatch"
    elif not np.allclose(at - at[0], bt - bt[0], atol=max(2e-5, a["timestamp_tick_s"] + b["timestamp_tick_s"]), rtol=0):
        out["video_comparison_skipped"] = "frame_timestamp_mismatch"
    else:
        out["video_difference"] = video_metrics(paths, (ai, bi), a, opts.max_edge)
    if aa is None or ba is None:
        out["audio_comparison_skipped"] = "track_missing"
    elif any(a["audio"][k] != b["audio"][k] for k in ("rate_hz", "channels", "layout", "decoded_samples")):
        out["audio_comparison_skipped"] = "format_or_decoded_length_mismatch"
    elif abs(a["audio"]["start_offset_from_video_s"] - b["audio"]["start_offset_from_video_s"]) > 1 / a["audio"]["rate_hz"]:
        out["audio_comparison_skipped"] = "track_timestamp_mismatch"
    else:
        out["audio_difference"] = audio_metrics(aa, ba, a["audio"]["rate_hz"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--candidate-run", type=Path)
    parser.add_argument("--max-edge", default=384, type=int, help="analysis long edge in pixels (no upscaling)")
    args = parser.parse_args()
    if args.max_edge < 1 or (args.candidate_run and not args.candidate):
        parser.error("invalid max-edge or missing candidate")
    try:
        print(json.dumps(report(args), allow_nan=False, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, ZeroDivisionError) as exc:
        print("evaluation failed:", exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
