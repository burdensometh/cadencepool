import unittest

from cadencepool import ActivationPool, ReLUSignContract, Tensor
from cadencepool.budget import BudgetPolicy
from cadencepool.budget.policy import BudgetDecision
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.contracts import OperatorContract
from cadencepool.reference import compare_gradients, reference_linear_relu_sum
from cadencepool.training import Linear, TrainingSession


CROSS_ZERO = [-0.02, 0.02, 0.02, 0.02, 0.02, 1.0, 1.0, 1.0]


def make_pool():
    codec = BlockCodec(CodecConfig(block_size=8, codebook_size=2, outlier_sigma=100.0))
    policy = BudgetPolicy(0.05, 2.5, 0.10, preserve_sign=False)
    return ActivationPool(codec, policy)


class PoolContractTests(unittest.TestCase):
    def cross_zero_tensor(self):
        return Tensor.from_values(CROSS_ZERO, (2, 4), "cross-zero")

    def test_undeclared_contract_entry_keeps_budget_behaviour(self):
        pool = make_pool()
        saved = pool.save(self.cross_zero_tensor(), "m0")
        self.assertEqual(saved.contracts, ())
        self.assertEqual(saved.decisions[0].decision, BudgetDecision.QUANTIZED)

    def test_declared_contract_forces_lossless_fallback(self):
        pool = make_pool()
        saved = pool.save(self.cross_zero_tensor(), "m0", [ReLUSignContract()])
        self.assertEqual(len(saved.contracts), 1)
        self.assertEqual(saved.decisions[0].decision, BudgetDecision.LOSSLESS_FALLBACK)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, CROSS_ZERO)

    def test_second_consumer_unions_contracts_without_overwriting(self):
        pool = make_pool()
        first = pool.save(self.cross_zero_tensor(), "m0", [ReLUSignContract(name="relu-a")])
        block_id = first.encoded.blocks[0].content_id
        # Same content block, a different successor operator with its own contract.
        second = pool.save(self.cross_zero_tensor(), "m1", [ReLUSignContract(name="relu-b")])
        self.assertEqual(second.encoded.blocks[0].content_id, block_id)
        record = pool.audit()["references"][block_id]
        self.assertEqual(record["saved"], 2)
        self.assertEqual(record["contracts"], ["relu-a", "relu-b"])
        # Each activation still carries only its own declared requirements.
        self.assertEqual([c.name for c in first.contracts], ["relu-a"])
        self.assertEqual([c.name for c in second.contracts], ["relu-b"])

    def test_later_save_cannot_remove_earlier_contract(self):
        pool = make_pool()
        first = pool.save(self.cross_zero_tensor(), "m0", [ReLUSignContract(name="relu-a")])
        block_id = first.encoded.blocks[0].content_id
        # A contract-free save reuses the same block but must not erase relu-a.
        pool.save(self.cross_zero_tensor(), "m1")
        record = pool.audit()["references"][block_id]
        self.assertEqual(record["contracts"], ["relu-a"])

    def test_duplicate_contract_within_one_save_is_evaluated_once(self):
        pool = make_pool()
        saved = pool.save(
            self.cross_zero_tensor(), "m0",
            [ReLUSignContract(name="dup"), ReLUSignContract(name="dup")],
        )
        self.assertEqual(len(saved.contracts), 1)
        self.assertEqual(len(saved.decisions[0].contract_outcomes), 1)

    def test_non_contract_argument_is_rejected(self):
        pool = make_pool()
        with self.assertRaises(TypeError):
            pool.save(self.cross_zero_tensor(), "m0", ["not-a-contract"])  # type: ignore[list-item]
        self.assertEqual(pool.audit()["stored_blocks"], 0)

    def test_per_block_contract_outcomes_for_multi_block_tensor(self):
        codec = BlockCodec(CodecConfig(block_size=4, codebook_size=2, outlier_sigma=100.0))
        pool = ActivationPool(codec, BudgetPolicy(0.05, 2.5, 0.10, preserve_sign=False))
        tensor = Tensor.from_values(CROSS_ZERO, (2, 4))
        saved = pool.save(tensor, "m0", [ReLUSignContract()])
        self.assertEqual(len(saved.decisions), 2)
        self.assertEqual(
            [len(decision.contract_outcomes) for decision in saved.decisions], [1, 1]
        )


class TrainingContractTests(unittest.TestCase):
    def test_relu_contract_keeps_backward_gate_exact(self):
        codec = BlockCodec(CodecConfig(block_size=8, codebook_size=2, outlier_sigma=100.0))
        pool = ActivationPool(
            codec, BudgetPolicy(0.05, 2.5, 0.10, preserve_sign=False)
        )
        activation = Tensor.from_values(CROSS_ZERO, (8, 1))
        layer = Linear(Tensor.from_values([1.0], (1, 1)), Tensor.from_values([0.0], (1,)))

        # Without a contract the same pool budget would quantize the block and
        # flip the first element's sign, corrupting the ReLU gradient gate.
        plain_pool = ActivationPool(
            codec, BudgetPolicy(0.05, 2.5, 0.10, preserve_sign=False)
        )
        plain = plain_pool.save(layer.forward(activation), "m0")
        self.assertEqual(plain.decisions[0].decision, BudgetDecision.QUANTIZED)

        result = TrainingSession(pool).linear_relu_sum(activation, layer, "train")
        saved = pool.get(result.saved_activation_id)
        self.assertEqual([c.kind for c in saved.contracts], [ReLUSignContract.kind])
        self.assertEqual(saved.decisions[0].decision, BudgetDecision.LOSSLESS_FALLBACK)
        reference = reference_linear_relu_sum(activation, layer)
        self.assertLess(
            compare_gradients(reference.grad_weight, result.grad_weight).max_absolute, 1e-12
        )

    def test_two_successor_contracts_both_apply_to_every_block(self):
        codec = BlockCodec(CodecConfig(block_size=8, codebook_size=2, outlier_sigma=100.0))
        pool = ActivationPool(
            codec, BudgetPolicy(0.05, 2.5, 0.10, preserve_sign=False)
        )
        activation = Tensor.from_values(CROSS_ZERO, (8, 1))
        layer = Linear(Tensor.from_values([1.0], (1, 1)), Tensor.from_values([0.0], (1,)))
        second = ReLUSignContract(name="downstream-gate")
        result = TrainingSession(pool).linear_relu_sum(
            activation, layer, "train", extra_contracts=[second]
        )
        saved = pool.get(result.saved_activation_id)
        self.assertEqual(
            [contract.name for contract in saved.contracts],
            ["relu-sign", "downstream-gate"],
        )
        outcomes = saved.decisions[0].contract_outcomes
        self.assertEqual([outcome.contract_name for outcome in outcomes],
                         ["relu-sign", "downstream-gate"])


if __name__ == "__main__":
    unittest.main()
