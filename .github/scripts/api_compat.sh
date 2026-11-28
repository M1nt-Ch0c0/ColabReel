#!/usr/bin/env bash
# Run from the candidate checkout with a base checkout and its Python interpreter.
set -euo pipefail
base_dir=${1:?usage: api_compat.sh BASE_CHECKOUT BASE_PYTHON}
base_python=${2:?missing base Python interpreter}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export_spec='import json; from draw_studio.application import create_app; print(json.dumps(create_app().openapi()))'
(cd "$base_dir" && "$base_python" -c "$export_spec") > "$scratch/base.json"
python -c "$export_spec" > "$scratch/candidate.json"
oasdiff breaking --fail-on ERR "$scratch/base.json" "$scratch/candidate.json"
