import operator
import unittest

from check_upstream_api import check_graph


class ComfyRegistryTests(unittest.TestCase):
    def test_optional_reference_slots_do_not_require_a_group_value(self):
        template = {"names": ["one", "two"], "min": 0, "input": {"required": {"value": ["IMAGE"]}}}
        registry = {"Encode": {"input": {"required": {"images": ["COMFY_AUTOGROW_V3", {"template": template}]}},
                               "output": ["IMAGE"]}}
        graph = {"1": {"class_type": "Encode", "inputs": {}}}
        check_graph(registry, graph, operator.eq)
        template["min"] = 1
        with self.assertRaisesRegex(AssertionError, "images.one"):
            check_graph(registry, graph, operator.eq)
        graph["1"]["inputs"] = {"images.one": "fixture"}
        check_graph(registry, graph, operator.eq)
        graph["1"]["inputs"]["images.three"] = "fixture"
        with self.assertRaisesRegex(AssertionError, "removed inputs"):
            check_graph(registry, graph, operator.eq)


    def test_connections_use_the_registry_output_and_the_actual_destination_type(self):
        template = {"prefix": "image", "max": 2, "min": 0, "input": {"optional": {"value": ["IMAGE"]}}}
        registry = {
            "Source": {"input": {}, "output": ["IMAGE", "LATENT"]},
            "Sink": {"input": {"required": {"samples": ["LATENT"], "refs": ["COMFY_AUTOGROW_V3", {"template": template}]}},
                     "output": []},
        }
        inputs = {"samples": ["1", 1], "refs.image0": ["1", 0]}
        graph = {"1": {"class_type": "Source", "inputs": {}}, "2": {"class_type": "Sink", "inputs": inputs}}
        check_graph(registry, graph, operator.eq)
        for name, port, expected in [("samples", 0, "expects LATENT"), ("refs.image0", 1, "expects IMAGE")]:
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, expected):
                check_graph(registry, {**graph, "2": {**graph["2"], "inputs": {**inputs, name: ["1", port]}}}, operator.eq)
