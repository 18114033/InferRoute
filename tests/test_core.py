import json
import os
import tempfile
import unittest

from inferroute.core import OfflineBackend, Query, benchmark, route_prompt
from inferroute.reports import write_report


class InferRouteTests(unittest.TestCase):
    def test_route_short_factual_to_fast(self):
        self.assertEqual(route_prompt("What is caching?"), "fast")

    def test_route_reasoning_to_capable(self):
        self.assertEqual(route_prompt("Design and debug a cache invalidation service; compare two approaches and return JSON."), "capable")

    def test_benchmark_has_metrics(self):
        result = benchmark([Query("What is latency?")], {"fast": OfflineBackend("fast", "fast")})
        row = result["records"][0]
        self.assertIn("ttft_ms", row)
        self.assertIn("tokens_per_sec", row)
        self.assertIn("p95_latency_ms", result["backends"]["fast"])

    def test_report_is_reproducible_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            base = os.path.join(folder, "report")
            write_report({"backends": {}, "records": []}, base)
            self.assertTrue(os.path.exists(base + ".json"))
            self.assertTrue(os.path.exists(base + ".md"))


if __name__ == "__main__":
    unittest.main()
