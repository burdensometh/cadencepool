import unittest

from cadencepool.demo import run_demo


class DemoTests(unittest.TestCase):
    def test_budget_flow_contains_quantized_and_lossless_blocks(self):
        result = run_demo()["budget_fallback"]
        self.assertEqual(result["block_modes"], ["quantized", "lossless"])
        self.assertEqual(result["reasons"][0], [])
        self.assertTrue(result["reasons"][1])

    def test_alias_write_semantics_match_across_save_modes(self):
        result = run_demo()["alias_write_semantics"]
        self.assertEqual(result["saved_semantics"], ["snapshot", "copy-on-write"])
        self.assertTrue(result["snapshot_matches_copy_on_write"])
        self.assertEqual(result["copied_physical_indices"], [1])
        self.assertEqual(result["copied_windows"], [[1, 2]])
        self.assertEqual(result["copy_on_write_frozen_bytes"], 8)
        # The source storage did change; only the saved logical values are stable.
        self.assertEqual(result["source_after_write"], [1.0, 200.0, 3.0, 4.0, 5.0, 6.0])


if __name__ == "__main__":
    unittest.main()
