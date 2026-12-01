#!/usr/bin/env bash
# Run from the candidate checkout with a base checkout and its Python interpreter.
set -euo pipefail
base_dir=${1:?usage: api_compat.sh BASE_CHECKOUT BASE_PYTHON}
base_python=${2:?missing base Python interpreter}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export_spec() {
  "$1" - <<'PY'
import json
from draw_studio.application import create_app

spec = create_app().openapi()
for methods in spec["paths"].values():
    for operation in methods.values():
        for status, response in operation.get("responses", {}).items():
            media = response.get("content", {}).get("application/json", {})
            # Both forms accept any JSON. oasdiff treats {} as a union with zero variants.
            if status.startswith("2") and media.get("schema") == {}:
                del media["schema"]
print(json.dumps(spec))
PY
}
(cd "$base_dir" && export_spec "$base_python") > "$scratch/base.json"
export_spec python > "$scratch/candidate.json"
oasdiff breaking --fail-on ERR "$scratch/base.json" "$scratch/candidate.json"
