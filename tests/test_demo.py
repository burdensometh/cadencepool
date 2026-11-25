import unittest

from cadencepool.demo import run_demo


class DemoTests(unittest.TestCase):
    def test_budget_flow_contains_quantized_and_lossless_blocks(self):
        result = run_demo()["budget_fallback"]
        self.assertEqual(result["block_modes"], ["quantized", "lossless"])
        self.assertEqual(result["reasons"][0], [])
        self.assertTrue(result["reasons"][1])


if __name__ == "__main__":
    unittest.main()
