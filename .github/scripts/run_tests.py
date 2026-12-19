"""Run one CI test suite (optionally sharded). JUnit also records unittest subtests."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
BROWSER_GLOB = "test_web_browser*.py"
ML_TESTS = (
    "tests/test_h3_adaptive.py",
    "tests/test_h3_planner.py",
    "tests/test_image_offload.py",
    "tests/test_worker_bundle.py",
)
SUITE_TOOLS = {
    "core": ("ffmpeg", "ffprobe"),
    "ml": (),
    "browser": ("ffmpeg", "ffprobe"),
}


class _ShardPlugin:
    def __init__(self, index: int, total: int):
        self.index = index
        self.total = total

    def pytest_collection_modifyitems(self, config, items):
        ordered = sorted(items, key=lambda item: item.nodeid)
        selected = [item for pos, item in enumerate(ordered) if pos % self.total == self.index - 1]
        deselected = [item for pos, item in enumerate(ordered) if pos % self.total != self.index - 1]
        if deselected:
            config.hook.pytest_deselected(items=deselected)
        items[:] = selected


def parse_shard(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    parts = raw.split("/", 1)
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError("shard must use INDEX/TOTAL, e.g. 1/4")
    index, total = int(parts[0]), int(parts[1])
    if total < 1 or not (1 <= index <= total):
        raise argparse.ArgumentTypeError("shard must satisfy 1 <= INDEX <= TOTAL")
    return index, total


def suite_selection(suite: str, root: Path = ROOT) -> list[str]:
    if suite == "core":
        return [
            "tests",
            ".github/scripts",
            f"--ignore-glob=tests/{BROWSER_GLOB}",
            *(f"--ignore={path}" for path in ML_TESTS),
        ]
    if suite == "ml":
        return list(ML_TESTS)
    selection = sorted(str(path.relative_to(root)) for path in (root / "tests").glob(BROWSER_GLOB))
    if not selection:
        raise SystemExit("No browser suite found")
    return selection


def _exec_pytest(pytest_args: list[str], shard: tuple[int, int] | None) -> int:
    import pytest

    os.chdir(ROOT)
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    plugins = [_ShardPlugin(*shard)] if shard else []
    return int(pytest.main(pytest_args, plugins=plugins))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("core", "ml", "browser"))
    parser.add_argument("--shard", type=parse_shard, default=None, help="Run 1-based shard INDEX/TOTAL")
    parser.add_argument("--_exec", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    evidence = Path(os.environ.get("CI_ARTIFACTS", ROOT / "work/ci")).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    suffix = f"-{args.shard[0]}of{args.shard[1]}" if args.shard else ""
    report = evidence / f"{args.suite}{suffix}.xml"

    pytest_args = ["-q", "-ra", "--durations=8", f"--junitxml={report}", *suite_selection(args.suite)]
    if args._exec:
        return _exec_pytest(pytest_args, args.shard)

    report.unlink(missing_ok=True)
    for name in SUITE_TOOLS[args.suite]:
        if not shutil.which(name):
            parser.exit(1, f"Missing test dependency: {name}\n")

    cmd = [sys.executable, __file__, args.suite, "--_exec"]
    if args.shard:
        cmd.extend(["--shard", f"{args.shard[0]}/{args.shard[1]}"])
    env = {**os.environ, "CI_ARTIFACTS": str(evidence), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    if args.suite == "ml":
        # Synthetic model fixtures must never consult a user's Hub account.
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    if result.returncode:
        return result.returncode
    cases = ElementTree.parse(report).findall(".//testcase")
    skipped = [case.get("name") for case in cases if case.find("skipped") is not None]
    if not cases or skipped:
        print(f"{args.suite}{suffix}: {len(cases)} reported cases, unexpected skips: {skipped}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
