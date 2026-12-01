"""Cross-check the public H3 run list, events, external samples and decoded output pairs."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path


def check(directory):
    declared = set()
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(None, 1)
        if name in declared or Path(name).name != name or hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"checksum mismatch: {name}")
        declared.add(name)
    files = {"runs.csv", "admissions.json", "worker-events.jsonl.gz", "external-samples.csv.gz",
             "quality.json", "control-measurements.json"}
    if declared != files:
        raise ValueError("checksum manifest must cover every measurement file")
    with (directory / "runs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    runs = {row["trial"]: row for row in rows}
    admissions = json.loads((directory / "admissions.json").read_text())
    if len(runs) != len(rows) or {j["trial"] for j in admissions["jobs"]} != set(runs):
        raise ValueError("run IDs and the admission ledger must agree")

    counts = Counter()
    peaks = defaultdict(int)
    with gzip.open(directory / "external-samples.csv.gz", "rt") as handle:
        for sample in csv.DictReader(handle):
            label = sample["trial"]
            counts[label] += 1
            peaks[label] = max(peaks[label], int(sample["gpu_used_bytes"]))
    if counts.keys() - runs.keys():
        raise ValueError("external samples refer to an unknown run")
    for label, row in runs.items():
        if not row["external_samples"]:
            continue
        if counts[label] != int(row["external_samples"]):
            raise ValueError(f"{label}: external sample count differs")
        if abs(peaks[label] / 1024 ** 3 - float(row["sampled_board_peak_gib"])) > .000501:
            raise ValueError(f"{label}: sampled GPU peak differs")

    seen = set()
    with gzip.open(directory / "worker-events.jsonl.gz", "rt") as handle:
        for line in handle:
            event = json.loads(line)
            label = event["attempt"].split(".", 1)[0]
            key = (event["attempt"], event["seq"])
            if label not in runs or key in seen:
                raise ValueError(f"unexpected or duplicate worker event: {key}")
            seen.add(key)
            if event["event"] == "steps":
                if len(event["device_ms"]) != event["count"] or event["count"] != int(runs[label]["actual_nfe"]):
                    raise ValueError(f"{label}: measured forward count differs")

    quality = json.loads((directory / "quality.json").read_text())
    if set(quality["verified_outputs"]) != {label for label, row in runs.items() if row["artifact_sha256"]}:
        raise ValueError("decoded output coverage differs from the run list")
    for label, stream in quality["verified_outputs"].items():
        if (stream["decoded_video_frames"] != int(runs[label]["requested_frames"])
                or stream["audio_channels"] != 2 or stream["audio_rate"] != 32000):
            raise ValueError(f"{label}: decoded output format differs from the registered format")
    for pair in quality["pairs"]:
        a, b = (runs[pair[k]] for k in ("baseline", "candidate"))
        if not a["artifact_sha256"] or not b["artifact_sha256"]:
            raise ValueError("paired outputs must have file digests")
        identical = a["artifact_sha256"] == b["artifact_sha256"]
        if identical != pair["file_bytes_equal"]:
            raise ValueError("pair equality disagrees with the registered file digests")
        if identical and not (pair["video_difference"]["exact_at_analysis_scale"] and pair["audio_difference"]["exact_decoded_pcm"]):
            raise ValueError("identical files yielded different decoded media")
    controls = json.loads((directory / "control-measurements.json").read_text())
    native = controls.get("diffsynth")
    if native:
        label = controls["diffsynth_trial"]
        measures = native["measurements"]
        if (runs[label]["method"] != "diffsynth" or not runs[label]["artifact_sha256"]
                or len(measures["steps_ms"]) != native["nfe"] or native["nfe"] != int(runs[label]["actual_nfe"])):
            raise ValueError(f"{label}: independent engine evidence does not match its run")
        if abs(float(runs[label]["allocator_peak_gib"]) - measures["post_load_allocator_peak_gib"]) > .000501:
            raise ValueError(f"{label}: post-load allocator peak differs")
    return len(runs), len(seen), counts.total(), len(quality["pairs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = check(parser.parse_args().directory)
    print("{} jobs, {} worker events, {} external samples, {} decoded pairs".format(*result))
