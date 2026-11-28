"""Run one complete CI suite. JUnit also records unittest subtests as cases."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("core", "browser"))
    suite = parser.parse_args().suite
    evidence = Path(os.environ.get("CI_ARTIFACTS", ROOT / "work/ci")).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    report = evidence / f"{suite}.xml"
    report.unlink(missing_ok=True)
    for name in ("node", "pnpm", "ffmpeg", "ffprobe"):
        if not shutil.which(name):
            parser.exit(1, f"Missing test dependency: {name}\n")
    if os.environ.get("QP_SKIP_HARNESS") == "1":
        parser.exit(1, "The CI suite requires the bundled harness runtime\n")
    from deepseek_harness_runtime import resolve_bundled_launch_args
    resolve_bundled_launch_args()

    pattern = "test_web_browser*.py"
    if suite == "core":
        selection = ["tests", ".github/scripts", f"--ignore-glob=tests/{pattern}"]
    else:
        selection = sorted(str(path) for path in (ROOT / "tests").glob(pattern))
        if not selection:
            parser.exit(1, "No browser suite found\n")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-ra", "--durations=8",
         f"--junitxml={report}", *selection], cwd=ROOT,
        env={**os.environ, "CI_ARTIFACTS": str(evidence), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    if result.returncode:
        return result.returncode
    cases = ElementTree.parse(report).findall(".//testcase")
    skipped = [case.get("name") for case in cases if case.find("skipped") is not None]
    if not cases or skipped:
        print(f"{suite}: {len(cases)} reported cases, unexpected skips: {skipped}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
