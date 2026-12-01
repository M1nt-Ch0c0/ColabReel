"""Select the PR product checks from the tested merge tree and its base."""
import os
import subprocess
from pathlib import Path, PurePosixPath


def documentation_only(paths):
    def is_document(path):
        return path in {"README.md", "CONTRIBUTING.md"} or (
            PurePosixPath(path).parts[:1] == ("docs",) and path.endswith(".md")
        )

    return bool(paths) and all(is_document(path) for path in paths)


def select_checks(base):
    parent = subprocess.check_output(["git", "rev-parse", "HEAD^1"], text=True).strip()
    if parent != base:
        return "full"
    # Include both sides of renames so moving product code into docs runs all checks.
    diff = subprocess.check_output(["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD"])
    paths = [os.fsdecode(name) for name in diff.split(b"\0") if name]
    if not documentation_only(paths):
        return "full"
    subprocess.run(["git", "-c", "core.whitespace=-blank-at-eol", "diff", "--check", base, "HEAD"], check=True)
    return "docs"


if __name__ == "__main__":
    mode = select_checks(os.environ["BASE_SHA"])
    print(f"Product checks: {mode}")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"mode={mode}", file=output)
