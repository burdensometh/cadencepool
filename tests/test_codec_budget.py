import math
import unittest

from cadencepool.budget import BudgetPolicy
from cadencepool.budget.policy import BudgetDecision, BudgetEvaluator
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.errors import IntegrityError


class CodecBudgetTests(unittest.TestCase):
    def setUp(self):
        self.codec = BlockCodec(CodecConfig(block_size=4, codebook_size=2, outlier_sigma=1.5))

    def test_outlier_side_table_is_exact(self):
        block = self.codec.encode_candidate([0.0, 0.01, 0.02, 100.0], 0, "layout")
        decoded = self.codec.decode_block(block)
        self.assertEqual(decoded[-1], 100.0)
        self.assertTrue(any(item.index == 3 for item in block.outliers))

    def test_nonfinite_values_round_trip_in_side_table(self):
        values = [0.0, math.inf, -math.inf, math.nan]
        block = self.codec.encode_candidate(values, 0, "layout")
        decoded = self.codec.decode_block(block)
        self.assertEqual(decoded[1], math.inf)
        self.assertEqual(decoded[2], -math.inf)
        self.assertTrue(math.isnan(decoded[3]))

    def test_strict_budget_falls_back_per_block(self):
        evaluator = BudgetEvaluator(self.codec, BudgetPolicy(0.0, 0.0, 0.0, True))
        result = evaluator.evaluate([0.0, 0.1, 0.2, 0.3], 0, "layout")
        self.assertEqual(result.decision, BudgetDecision.LOSSLESS_FALLBACK)
        self.assertEqual(self.codec.decode_block(result.block), [0.0, 0.1, 0.2, 0.3])
        self.assertTrue(result.reasons)

    def test_corruption_is_detected_before_decode(self):
        block = self.codec.encode_candidate([1.0, 2.0, 3.0], 0, "layout")
        broken = type(block)(
            block.logical_start, block.logical_count, block.mode, block.codebook,
            bytes([255]) + block.codes[1:], block.outliers, block.raw_payload,
            block.checksum, block.content_id, block.layout_id,
        )
        with self.assertRaises(IntegrityError):
            self.codec.decode_block(broken)

    def test_deterministic_ties_choose_lower_centroid(self):
        index = self.codec._nearest(0.0, (-1.0, 1.0))
        self.assertEqual(index, 0)


if __name__ == "__main__":
    unittest.main()

