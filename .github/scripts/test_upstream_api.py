import unittest

from check_upstream_api import check_graph


class ComfyRegistryTests(unittest.TestCase):
    def test_optional_reference_slots_do_not_require_a_group_value(self):
        template = {"names": ["one", "two"], "min": 0, "input": {"required": {"value": ["IMAGE"]}}}
        registry = {"Encode": {"input": {"required": {"images": ["COMFY_AUTOGROW_V3", {"template": template}]}},
                               "output": ["IMAGE"]}}
        graph = {"1": {"class_type": "Encode", "inputs": {}}}
        check_graph(registry, graph)
        template["min"] = 1
        with self.assertRaisesRegex(AssertionError, "images.one"):
            check_graph(registry, graph)
        graph["1"]["inputs"] = {"images.one": "fixture"}
        check_graph(registry, graph)
        graph["1"]["inputs"]["images.three"] = "fixture"
        with self.assertRaisesRegex(AssertionError, "removed inputs"):
            check_graph(registry, graph)
