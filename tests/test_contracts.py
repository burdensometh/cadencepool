import unittest

from cadencepool.budget import BudgetPolicy, ErrorCertificate
from cadencepool.budget.policy import BudgetDecision, BudgetEvaluator
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.contracts import (
    BlockContractOutcome,
    ContractVerdict,
    ReLUSignContract,
    contract_from_dict,
)
from cadencepool.errors import BudgetError


# A block whose two-level quantization drags the single negative element
# across zero while every numeric budget metric stays acceptable.
CROSS_ZERO = [-0.02, 0.02, 0.02, 0.02, 0.02, 1.0, 1.0, 1.0]
LOOSE_POLICY = BudgetPolicy(0.05, 2.5, 0.10, preserve_sign=False)


def make_evaluator():
    codec = BlockCodec(CodecConfig(block_size=8, codebook_size=2, outlier_sigma=100.0))
    return codec, BudgetEvaluator(codec, LOOSE_POLICY)


class ReLUSignContractTests(unittest.TestCase):
    def test_quantized_candidate_straddles_zero_but_passes_budget(self):
        codec, _ = make_evaluator()
        candidate = codec.encode_candidate(CROSS_ZERO, 0, "layout")
        certificate = ErrorCertificate.compare(CROSS_ZERO, codec.decode_block(candidate))
        self.assertGreater(certificate.sign_flips, 0)
        accepted, reasons = LOOSE_POLICY.accepts(certificate)
        self.assertTrue(accepted, reasons)

    def test_contract_rejects_cross_zero_block_with_recorded_reason(self):
        _, evaluator = make_evaluator()
        result = evaluator.evaluate(CROSS_ZERO, 0, "layout", [ReLUSignContract()])
        self.assertEqual(result.decision, BudgetDecision.LOSSLESS_FALLBACK)
        outcome = result.contract_outcomes[0]
        self.assertEqual(outcome.verdict, ContractVerdict.REJECTED)
        self.assertEqual(outcome.contract_name, ReLUSignContract.kind)
        self.assertTrue(any("cross-zero" in reason for reason in outcome.reasons))
        self.assertTrue(any("relu-sign" in reason for reason in result.reasons))

    def test_fallback_block_is_exact_and_contract_reason_is_persisted_on_outcome(self):
        codec, evaluator = make_evaluator()
        result = evaluator.evaluate(CROSS_ZERO, 0, "layout", [ReLUSignContract()])
        self.assertEqual(result.block.mode, "lossless")
        self.assertEqual(codec.decode_block(result.block), CROSS_ZERO)
        self.assertEqual(result.certificate.sign_flips, 0)

    def test_no_contract_keeps_budget_only_behaviour(self):
        _, evaluator = make_evaluator()
        result = evaluator.evaluate(CROSS_ZERO, 0, "layout")
        self.assertEqual(result.decision, BudgetDecision.QUANTIZED)
        self.assertEqual(result.contract_outcomes, ())
        self.assertEqual(result.reasons, ())

    def test_sign_preserving_block_is_accepted_by_contract(self):
        codec, evaluator = make_evaluator()
        values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        result = evaluator.evaluate(values, 0, "layout", [ReLUSignContract(name="gate")])
        outcome = result.contract_outcomes[0]
        self.assertEqual(outcome.verdict, ContractVerdict.ACCEPTED)
        self.assertEqual(outcome.contract_name, "gate")
        self.assertEqual(outcome.reasons, ())

    def test_multiple_contracts_must_all_accept(self):
        _, evaluator = make_evaluator()
        contracts = [ReLUSignContract(name="first"), ReLUSignContract(name="second")]
        result = evaluator.evaluate(CROSS_ZERO, 0, "layout", contracts)
        self.assertEqual(result.decision, BudgetDecision.LOSSLESS_FALLBACK)
        self.assertEqual(
            [outcome.contract_name for outcome in result.contract_outcomes],
            ["first", "second"],
        )
        self.assertTrue(all(not outcome.accepted for outcome in result.contract_outcomes))

    def test_contract_round_trips_through_dict(self):
        contract = ReLUSignContract(name="gate")
        restored = contract_from_dict(contract.to_dict())
        self.assertIsInstance(restored, ReLUSignContract)
        self.assertEqual(restored.name, "gate")
        self.assertEqual(restored.kind, ReLUSignContract.kind)

    def test_unknown_contract_kind_is_rejected(self):
        with self.assertRaises(BudgetError):
            contract_from_dict({"kind": "no-such-op", "name": "x"})

    def test_outcome_dict_round_trip(self):
        outcome = BlockContractOutcome(
            "gate", ReLUSignContract.kind, ContractVerdict.REJECTED, ("relu-sign:cross-zero:2",)
        )
        restored = BlockContractOutcome.from_dict(outcome.to_dict())
        self.assertEqual(restored, outcome)

    def test_budget_and_contract_rejections_both_record_reasons(self):
        codec = BlockCodec(CodecConfig(block_size=8, codebook_size=2, outlier_sigma=100.0))
        evaluator = BudgetEvaluator(
            codec, BudgetPolicy(0.0, 0.0, 0.0, preserve_sign=False)
        )
        result = evaluator.evaluate(CROSS_ZERO, 0, "layout", [ReLUSignContract()])
        self.assertEqual(result.decision, BudgetDecision.LOSSLESS_FALLBACK)
        self.assertIn("max-absolute", result.reasons)
        self.assertTrue(any("relu-sign" in reason for reason in result.reasons))

    def test_non_finite_elements_remain_exact_and_do_not_break_contract(self):
        import math

        codec = BlockCodec(CodecConfig(block_size=4, codebook_size=2))
        evaluator = BudgetEvaluator(codec, LOOSE_POLICY)
        values = [math.nan, math.inf, -math.inf, 0.5]
        result = evaluator.evaluate(values, 0, "layout", [ReLUSignContract()])
        self.assertEqual(
            result.contract_outcomes[0].verdict, ContractVerdict.ACCEPTED
        )
        decoded = codec.decode_block(result.block)
        self.assertTrue(math.isnan(decoded[0]))
        self.assertEqual(decoded[1:], [math.inf, -math.inf, 0.5])


if __name__ == "__main__":
    unittest.main()
