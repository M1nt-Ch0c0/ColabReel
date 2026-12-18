"""Look up the public model files used by built-in presets, without fetching weights."""
from collections import defaultdict
from pathlib import Path
import sys
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from draw_studio.colab.model_registry import BUILTIN_MODEL_SPECS
from draw_studio.generation.catalog import COMFY_BUILTIN_PRESETS, COMFY_TEMPLATES
from draw_studio.generation.parameters import parse_model_link


def catalog_files():
    files = defaultdict(set)
    for preset in [*COMFY_BUILTIN_PRESETS, *(template["defaults"] for template in COMFY_TEMPLATES)]:
        for field in ("diffusion", "text_encoder", "vae"):
            if preset.get(field):
                link = parse_model_link(preset[field])
                if link["source"] == "hf":
                    files[link["repo_id"], link["revision"]].add(link["filename"])
        for lora in preset.get("loras", []):
            files[lora["repo_id"], lora.get("revision", "main")].add(lora["weight_name"])
    for spec in BUILTIN_MODEL_SPECS:
        if spec.repo:
            index_file = "modular_model_index.json" if "modular" in spec.loader_capabilities else "model_index.json"
            files[spec.repo, "main"].add(index_file)
        if spec.gguf_default_repo and spec.gguf_default_file:
            files[spec.gguf_default_repo, "main"].add(spec.gguf_default_file)
    return files


def main():
    with requests.Session() as http:
        retry = Retry(total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                      respect_retry_after_header=False, raise_on_status=False)
        http.mount("https://", HTTPAdapter(max_retries=retry))
        for (repo, ref), filenames in sorted(catalog_files().items()):
            url = f"https://huggingface.co/api/models/{quote(repo, safe='/')}/revision/{quote(ref, safe='')}"
            response = http.get(url, timeout=(8, 20))
            response.raise_for_status()
            metadata = response.json()
            missing = filenames - {entry["rfilename"] for entry in metadata["siblings"]}
            if missing:
                raise SystemExit(f"{repo}@{ref}: missing files {sorted(missing)}")
            print(f"{repo}@{metadata['sha']}: {len(filenames)} public paths verified", flush=True)


if __name__ == "__main__":
    main()
