"""Inspect the installed worker libraries and an offline CPU ComfyUI node registry."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from draw_studio.colab import worker
from draw_studio.generation.catalog import COMFY_TEMPLATES


def input_ports(schema):
    required, accepted = set(), {}
    for group in ("required", "optional"):
        for name, spec in schema.get(group, {}).items():
            if spec[0] == "COMFY_AUTOGROW_V3":
                # The registry declares the group; /prompt receives its expanded dotted slots.
                template = spec[1]["template"]
                names = template.get("names")
                if names is None:
                    names = [template["prefix"] + str(i) for i in range(template["max"])]
                slots = [f"{name}.{child}" for child in names]
                child, = (value for group in ("required", "optional")
                          for value in template["input"].get(group, {}).values())
                accepted.update(dict.fromkeys(slots, child[0]))
                if template["input"].get("required"):
                    required.update(slots[:template["min"]])
            else:
                accepted[name] = spec[0]
                if group == "required":
                    required.add(name)
    return required, accepted


def check_graph(registry, graph, validate_types):
    for node in graph.values():
        name = node["class_type"]
        assert name in registry, f"Missing ComfyUI node {name}"
        required, accepted = input_ports(registry[name]["input"])
        provided = set(node["inputs"])
        assert provided <= accepted.keys(), f"{name} removed inputs {provided - accepted.keys()}"
        missing = required - provided
        assert not missing, f"{name} now requires {missing}"
        for field, value in node["inputs"].items():
            if isinstance(value, list):
                assert len(value) == 2, f"{name}.{field} has a malformed connection"
                source, port = value
                assert source in graph, f"{name}.{field} references missing node {source}"
                source_name = graph[source]["class_type"]
                outputs = registry[source_name]["output"]
                assert type(port) is int and 0 <= port < len(outputs), f"{name}.{field} references missing output {port}"
                actual, expected = outputs[port], accepted[field]
                assert validate_types(actual, expected), f"{source_name}[{port}] supplies {actual}, {name}.{field} expects {expected}"


def main():
    from diffusers import ComponentsManager, GGUFQuantizationConfig, ModularPipeline, QwenImage21Pipeline, QwenImage21Transformer2DModel

    for cls in (ComponentsManager, GGUFQuantizationConfig, ModularPipeline, QwenImage21Pipeline, QwenImage21Transformer2DModel):
        assert "dummy" not in cls.__module__, f"{cls.__name__} is a missing-dependency placeholder"
    for method in (ModularPipeline.load_components, QwenImage21Pipeline.from_pretrained, QwenImage21Transformer2DModel.from_single_file):
        assert callable(method)
    checkout = ROOT / "vendor/ComfyUI"
    sys.path.insert(0, str(checkout))
    from comfy_execution.validation import validate_node_input

    log = Path(os.environ["RUNNER_TEMP"]) / "comfy-cpu.log"
    with log.open("w") as output:
        process = subprocess.Popen([sys.executable, "main.py", "--cpu", "--offline", "--disable-auto-launch",
                                    "--listen", "127.0.0.1", "--port", str(worker.COMFY_PORT)],
                                   cwd=checkout, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 150
            while not worker._comfy_is_up():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("ComfyUI did not start; see comfy-cpu.log")
                time.sleep(1)
            registry = worker._comfy_http("/object_info", timeout=30)
            for template in COMFY_TEMPLATES:
                job = {"prompt": "Harbour at dawn", "comfy": {"template": template["id"], "clip_type": template["clip_type"]}}
                for gguf, references in ((False, []), (True, ["fixture.png", "second.png"])):
                    files = {"text_encoder": "encoder.safetensors", "vae": "vae.safetensors",
                             "diffusion": "model.gguf" if gguf else "model.safetensors",
                             "loras": [{"filename": "fixture.safetensors", "scale": 1.0}]}
                    graph, _ = worker._build_comfy_prompt(job, files, has_ref=bool(references), ref_image_names=references)
                    check_graph(registry, graph, validate_node_input)
                    print(f"{template['id']} gguf={gguf} references={len(references)}: {len(graph)} nodes", flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
