import unittest

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.reclaim import ActivationPool
from cadencepool.reference import compare_gradients, finite_difference_weight_gradient, reference_linear_relu_sum
from cadencepool.tensor import Tensor
from cadencepool.training import Linear, TrainingSession


class TrainingReferenceTests(unittest.TestCase):
    def setUp(self):
        self.activation = Tensor.from_values([0.2, -0.3, 0.5, 0.9, -0.7, 0.4], (2, 3))
        self.layer = Linear(
            Tensor.from_values([0.7, -0.2, 0.4, 0.3, 0.8, -0.5], (2, 3)),
            Tensor.from_values([0.05, -0.15], (2,)),
        )

    def test_lossless_budget_matches_uncompressed_gradient(self):
        pool = ActivationPool(BlockCodec(CodecConfig(block_size=2, codebook_size=2)), BudgetPolicy(0, 0, 0, True))
        result = TrainingSession(pool).linear_relu_sum(self.activation, self.layer)
        reference = reference_linear_relu_sum(self.activation, self.layer)
        self.assertEqual(result.loss, reference.loss)
        self.assertLess(compare_gradients(reference.grad_weight, result.grad_weight).max_absolute, 1e-12)

    def test_analytic_gradient_matches_finite_difference(self):
        reference = reference_linear_relu_sum(self.activation, self.layer)
        numeric = finite_difference_weight_gradient(self.activation, self.layer)
        self.assertLess(compare_gradients(reference.grad_weight, numeric).max_absolute, 1e-7)

    def test_shared_transpose_layout_survives_pool_round_trip(self):
        view = self.activation.transpose()
        pool = ActivationPool(BlockCodec(CodecConfig(block_size=2, codebook_size=2)), BudgetPolicy(0, 0, 0, True))
        saved = pool.save(view)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.layout.shape, view.layout.shape)
            self.assertEqual(decoded.values, view.values)


if __name__ == "__main__":
    unittest.main()

