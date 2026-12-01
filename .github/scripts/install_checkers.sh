#!/usr/bin/env bash
# Install the pinned tools in the runner's temporary directory.
set -euo pipefail
cd "${RUNNER_TEMP:?}"
mkdir -p ci-tools
fetch_tool() {
  local repo=$1 version=$2 name=$3 digest=$4 archive asset_id
  archive="${name}_${version}_linux_amd64.tar.gz"
  local release="https://github.com/$repo/releases/download/v$version/$archive"
  local api="https://api.github.com/repos/$repo/releases"
  local -a curl_opts=(--fail --silent --show-error --location --retry 2 --connect-timeout 10 --max-time 90)
  if ! curl "${curl_opts[@]}" "$release" -o "$archive"; then
    # A cached release redirect can expire. Request a fresh one via the release asset API.
    asset_id=$(curl "${curl_opts[@]}" "$api/tags/v$version" |
      jq -er --arg name "$archive" '.assets[] | select(.name == $name) | .id')
    curl "${curl_opts[@]}" -H 'Accept: application/octet-stream' \
      "$api/assets/$asset_id?attempt=$(date +%s%N)" -o "$archive"
  fi
  echo "$digest  $archive" | sha256sum -c -
  tar -C ci-tools -xzf "$archive" "$name"
}
fetch_tool oasdiff/oasdiff 1.41.0 oasdiff 96365453163118e6503eb71742643d9ee67f91aedbaadd1a1ce9c6213e3b71c7
fetch_tool rhysd/actionlint 1.7.12 actionlint 8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8
echo "$RUNNER_TEMP/ci-tools" >> "${GITHUB_PATH:?}"
