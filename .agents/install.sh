#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

tmpdir=""
cleanup() {
  if [[ -n "$tmpdir" ]]; then
    rm -rf "$tmpdir"
  fi
}
trap cleanup EXIT

mkdir -p "$HOME/.local/bin"

# 1. Install required system packages (FFmpeg/ffprobe and CJK fonts for browser tests).
packages=()
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  packages+=(ffmpeg)
fi
if command -v fc-list >/dev/null 2>&1 && ! fc-list :lang=zh | grep . >/dev/null; then
  packages+=(fonts-noto-cjk)
fi
if (( ${#packages[@]} )); then
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "Missing system packages (${packages[*]}) and apt-get is unavailable." >&2
    exit 1
  fi
  if [[ ${EUID:-$(id -u)} -eq 0 ]]; then
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 update -qq
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 install -y --no-install-recommends "${packages[@]}"
  elif command -v sudo >/dev/null 2>&1; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 install -y --no-install-recommends "${packages[@]}"
  else
    echo "Missing system packages (${packages[*]}) and neither root nor sudo is available." >&2
    exit 1
  fi
fi

# 2. Ensure pnpm is available (required by .github/scripts/run_tests.py).
if ! PATH="$HOME/.local/bin:$PATH" command -v pnpm >/dev/null 2>&1; then
  npm install --global --prefix "$HOME/.local" --no-audit --no-fund pnpm@10.32.1
fi

# 3. Ensure a matching ChromeDriver is installed for headless browser tests on Linux x86_64.
if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]]; then
  chrome_bin="$(command -v google-chrome || command -v chromium || true)"
  if [[ -n "$chrome_bin" ]] && command -v curl >/dev/null 2>&1 && command -v jq >/dev/null 2>&1; then
    chrome_ver="$("$chrome_bin" --version 2>/dev/null || true)"
    chrome_major=""
    if [[ "$chrome_ver" =~ ([0-9]+)\.[0-9]+\.[0-9]+\.[0-9]+ ]]; then
      chrome_major="${BASH_REMATCH[1]}"
    fi

    driver_ver="$(PATH="$HOME/.local/bin:$PATH" chromedriver --version 2>/dev/null || true)"
    driver_major=""
    if [[ "$driver_ver" =~ ([0-9]+)\.[0-9]+\.[0-9]+\.[0-9]+ ]]; then
      driver_major="${BASH_REMATCH[1]}"
    fi

    if [[ -n "$chrome_major" && "$driver_major" != "$chrome_major" ]]; then
      driver_url="$(curl -fsSL --retry 2 --connect-timeout 10 --max-time 60 \
        https://googlechromelabs.github.io/chrome-for-testing/latest-versions-per-milestone-with-downloads.json \
        | jq -r --arg m "$chrome_major" '[.milestones[$m].downloads.chromedriver[]? | select(.platform=="linux64") | .url][0] // empty')"
      if [[ "$driver_url" == https://* ]]; then
        tmpdir="$(mktemp -d)"
        curl -fsSL --retry 2 --connect-timeout 10 --max-time 120 "$driver_url" -o "$tmpdir/chromedriver.zip"
        python3 - "$tmpdir/chromedriver.zip" "$tmpdir/chromedriver" <<'PY'
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as archive:
    data = archive.read("chromedriver-linux64/chromedriver")
with open(sys.argv[2], "wb") as out:
    out.write(data)
PY
        install -m 0755 "$tmpdir/chromedriver" "$HOME/.local/bin/chromedriver"
      else
        echo "Warning: no matching Linux x86_64 ChromeDriver found for Chrome milestone ${chrome_major}." >&2
      fi
    fi
  fi
fi

# 4. Create the Python 3.13 virtual environment and install CI/dev dependencies.
if ! PATH="$HOME/.local/bin:$PATH" command -v uv >/dev/null 2>&1; then
  if command -v pipx >/dev/null 2>&1; then
    pipx install uv
  else
    echo "uv is required to create the Python 3.13 virtual environment; install uv and retry." >&2
    exit 1
  fi
fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.13 --allow-existing .venv
uv pip install --python .venv -r requirements-ci.txt
export PATH="$HOME/.local/bin:$REPO_ROOT/.venv/bin:$PATH"

# 5. Install frontend dependencies and build both production and mock bundles.
npm --prefix web ci --no-audit --no-fund
npm --prefix web run build
npm --prefix web run build:mock

# 6. Persist PATH updates in ~/.bashrc for non-interactive shells.
# Keep existing shell guards and interactive setup intact.
venv_bin="$(printf '%q' "$REPO_ROOT/.venv/bin")"
python3 - "$HOME/.bashrc" "$venv_bin" <<'PY'
import os
import sys
from pathlib import Path

bashrc = Path(sys.argv[1])
prefix = b'export PATH="$HOME/.local/bin":' + os.fsencode(sys.argv[2]) + b':"$PATH"\n'
original = bashrc.read_bytes() if bashrc.exists() else b""
if not original.startswith(prefix):
    bashrc.write_bytes(prefix + original)
PY
