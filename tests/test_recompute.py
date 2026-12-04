import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.errors import LeaseError, PoolStateError, RecomputeError, SnapshotError
from cadencepool.reclaim import ActivationPool, RecomputeRecipe, SnapshotCodec
from cadencepool.reference import compare_gradients, reference_linear_relu_sum
from cadencepool.tensor import Tensor
from cadencepool.training import Linear, ReLU, Sum, TrainingSession


def make_layer() -> Linear:
    return Linear(
        Tensor.from_values([0.7, -0.2, 0.4, 0.3, 0.8, -0.5], (2, 3), "weight"),
        Tensor.from_values([0.05, -0.15], (2,), "bias"),
    )


def make_input() -> Tensor:
    return Tensor.from_values([0.2, -0.3, 0.5, 0.9, -0.7, 0.4], (2, 3), "step-input")


class RecomputeTestBase(unittest.TestCase):
    def make_pool(self, **kwargs):
        return ActivationPool(
            BlockCodec(CodecConfig(block_size=2, codebook_size=2)),
            BudgetPolicy(0.0, 0.0, 0.0, True),
            **kwargs,
        )

    def save_step(self, pool, layer=None, microbatch="step-0", replay=None):
        layer = layer or make_layer()
        step_input = make_input()
        hidden = layer.forward(step_input)
        saved_input = pool.save(step_input, microbatch)
        recipe = RecomputeRecipe(
            saved_input.activation_id, "linear.forward", replay or (lambda source: layer.forward(source))
        )
        saved_hidden = pool.save(hidden, microbatch, recipe=recipe)
        return step_input, hidden, saved_input, saved_hidden


class EvictionTests(RecomputeTestBase):
    def test_eviction_frees_hidden_but_keeps_step_input_retained(self):
        pool = self.make_pool()
        _, hidden, saved_input, saved_hidden = self.save_step(pool)
        hidden_bytes = sum(block.physical_bytes for block in saved_hidden.encoded.blocks)
        input_bytes = sum(block.physical_bytes for block in saved_input.encoded.blocks)
        self.assertEqual(pool.metrics.current_bytes, hidden_bytes + input_bytes)

        self.assertEqual(pool.evict_microbatch("step-0"), 1)

        self.assertEqual(pool.metrics.current_bytes, input_bytes)
        self.assertEqual(pool.metrics.evicted_bytes, hidden_bytes)
        references = pool.audit()["references"]
        self.assertEqual(len(references), len(saved_input.encoded.blocks))
        for entry in references.values():
            self.assertEqual(entry["saved"], 1)
            self.assertEqual(entry["dependencies"], 1)
        # The retained input still decodes; the evicted hidden recomputes to it.
        with pool.lease(saved_input.activation_id) as decoded_input:
            self.assertEqual(decoded_input.values, make_input().values)
        with pool.lease(saved_hidden.activation_id) as restored:
            self.assertEqual(restored.values, hidden.values)
        self.assertEqual(pool.metrics.recomputes, 1)

    def test_non_recomputable_activations_cannot_be_evicted(self):
        pool = self.make_pool()
        _, _, saved_input, saved_hidden = self.save_step(pool)
        with self.assertRaises(PoolStateError):
            pool.evict(saved_input.activation_id)
        self.assertTrue(pool.evict(saved_hidden.activation_id))
        self.assertFalse(pool.evict(saved_hidden.activation_id))
        # The retained input is untouched and still decodable.
        with pool.lease(saved_input.activation_id) as decoded_input:
            self.assertEqual(decoded_input.values, make_input().values)

    def test_source_with_evicted_dependents_must_stay_retained(self):
        pool = self.make_pool()
        square = Linear(
            Tensor.from_values([0.5, 0.1, -0.2, 0.3, -0.4, 0.6, 0.2, 0.7, -0.1], (3, 3), "square.weight"),
            Tensor.from_values([0.05, -0.05, 0.1], (3,), "square.bias"),
        )
        first = pool.save(make_input(), "step-0")
        second_tensor = square.forward(make_input())
        second = pool.save(second_tensor, "step-0", recipe=RecomputeRecipe(
            first.activation_id, "linear.forward", lambda source: square.forward(source)
        ))
        third_tensor = square.forward(second_tensor)
        third = pool.save(third_tensor, "step-0", recipe=RecomputeRecipe(
            second.activation_id, "linear.forward", lambda source: square.forward(source)
        ))
        self.assertTrue(pool.evict(third.activation_id))
        with self.assertRaises(PoolStateError):
            pool.evict(second.activation_id)
        with self.assertRaises(PoolStateError):
            pool.evict(first.activation_id)

    def test_save_rejects_broken_recipes_without_admitting_blocks(self):
        pool = self.make_pool()
        hidden = make_layer().forward(make_input())
        with self.assertRaises(PoolStateError):
            pool.save(hidden, "step-0", recipe=RecomputeRecipe(
                "missing-source", "linear.forward", lambda source: source
            ))
        saved_input = pool.save(make_input(), "step-0")
        with self.assertRaises(PoolStateError):
            pool.save(hidden, "step-0", recipe=RecomputeRecipe(
                saved_input.activation_id, "linear.forward",
                lambda source: Tensor.from_values([1.0], (1,)),
            ))
        # Only the plainly saved input was admitted; nothing leaked.
        self.assertEqual(len(pool.active_activation_ids()), 1)
        expected = sum(block.physical_bytes for block in saved_input.encoded.blocks)
        self.assertEqual(pool.metrics.current_bytes, expected)

    def test_failed_eviction_is_transactional(self):
        pool = self.make_pool()
        fail = [False]

        def replay(source):
            if fail[0]:
                raise RuntimeError("recompute blew up")
            return make_layer().forward(source)

        _, hidden, _, saved_hidden = self.save_step(pool, replay=replay)
        fail[0] = True
        with self.assertRaises(RuntimeError):
            pool.evict(saved_hidden.activation_id)
        self.assertFalse(pool.get(saved_hidden.activation_id).evicted)
        self.assertEqual(pool.metrics.evictions, 0)
        # The original retained blocks are still there and decode normally.
        with pool.lease(saved_hidden.activation_id) as decoded:
            self.assertEqual(decoded.values, hidden.values)
        fail[0] = False
        self.assertTrue(pool.evict(saved_hidden.activation_id))

    def test_released_source_stays_retained_for_evicted_dependents(self):
        pool = self.make_pool()
        _, hidden, saved_input, saved_hidden = self.save_step(pool)
        pool.evict(saved_hidden.activation_id)
        input_bytes = pool.metrics.current_bytes
        pool.release(saved_input.activation_id)
        # Non-replayable input blocks survive their own release while pinned.
        self.assertEqual(pool.metrics.current_bytes, input_bytes)
        with pool.lease(saved_hidden.activation_id) as restored:
            self.assertEqual(restored.values, hidden.values)
        pool.release(saved_hidden.activation_id)
        self.assertEqual(pool.metrics.current_bytes, 0)

    def test_release_of_evicted_activation_unpins_source(self):
        pool = self.make_pool()
        _, _, saved_input, saved_hidden = self.save_step(pool)
        pool.evict(saved_hidden.activation_id)
        self.assertTrue(pool.release(saved_hidden.activation_id))
        self.assertFalse(pool.release(saved_hidden.activation_id))
        references = pool.audit()["references"]
        self.assertTrue(all(entry["dependencies"] == 0 for entry in references.values()))
        pool.release(saved_input.activation_id)
        self.assertEqual(pool.metrics.current_bytes, 0)
        with self.assertRaises(LeaseError):
            with pool.lease(saved_hidden.activation_id):
                pass


class RecomputeLeaseTests(RecomputeTestBase):
    def test_parallel_leases_share_one_verified_recompute(self):
        pool = self.make_pool()
        armed = [False]
        started = threading.Event()
        proceed = threading.Event()

        def replay(source):
            if armed[0]:
                started.set()
                proceed.wait(5)
            return make_layer().forward(source)

        _, hidden, _, saved_hidden = self.save_step(pool, replay=replay)
        pool.evict(saved_hidden.activation_id)

        results: list[Tensor] = []
        errors: list[BaseException] = []

        def worker():
            try:
                with pool.lease(saved_hidden.activation_id) as tensor:
                    results.append(tensor)
            except BaseException as exc:  # noqa: BLE001 - collected for assertions
                errors.append(exc)

        armed[0] = True
        threads = [threading.Thread(target=worker) for _ in range(2)]
        threads[0].start()
        self.assertTrue(started.wait(5))
        threads[1].start()
        deadline = threading.Event()
        while not deadline.wait(0.01):
            flight = pool._flights.get(saved_hidden.activation_id)
            if flight is not None and flight.waiters == 1:
                break
        else:
            self.fail("second lease never joined the recompute flight")
        proceed.set()
        for thread in threads:
            thread.join(5)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        for tensor in results:
            self.assertEqual(tensor.values, hidden.values)
        self.assertEqual(pool.metrics.recomputes, 1)
        self.assertEqual(pool.metrics.recompute_shares, 1)

    def test_failed_recompute_preserves_retained_reference(self):
        pool = self.make_pool()
        fail = [False]

        def replay(source):
            if fail[0]:
                raise RuntimeError("recompute blew up")
            return make_layer().forward(source)

        _, hidden, saved_input, saved_hidden = self.save_step(pool, replay=replay)
        pool.evict(saved_hidden.activation_id)
        fail[0] = True
        with self.assertRaises(RuntimeError):
            with pool.lease(saved_hidden.activation_id):
                pass
        saved = pool.get(saved_hidden.activation_id)
        self.assertTrue(saved.evicted)
        self.assertFalse(saved.released)
        self.assertEqual(pool.metrics.recompute_failures, 1)
        # The dependency pin on the retained input survived the failure.
        references = pool.audit()["references"]
        self.assertTrue(all(entry["dependencies"] == 1 for entry in references.values()))
        fail[0] = False
        with pool.lease(saved_hidden.activation_id) as restored:
            self.assertEqual(restored.values, hidden.values)
        pool.release(saved_hidden.activation_id)
        pool.release(saved_input.activation_id)
        self.assertEqual(pool.metrics.current_bytes, 0)

    def test_mutated_operator_parameters_fail_verification(self):
        pool = self.make_pool()
        layer = make_layer()
        _, hidden, _, saved_hidden = self.save_step(pool, layer=layer)
        pool.evict(saved_hidden.activation_id)
        original = layer.weight.storage.values[0]
        layer.weight.storage.mutate(0, original + 1.0)
        try:
            with self.assertRaises(RecomputeError):
                with pool.lease(saved_hidden.activation_id):
                    pass
        finally:
            layer.weight.storage.mutate(0, original)
        saved = pool.get(saved_hidden.activation_id)
        self.assertTrue(saved.evicted)
        self.assertFalse(saved.released)
        with pool.lease(saved_hidden.activation_id) as restored:
            self.assertEqual(restored.values, hidden.values)

    def test_release_during_recompute_cancels_without_consuming_references(self):
        pool = self.make_pool()
        armed = [False]
        inside = threading.Event()
        finish = threading.Event()

        def replay(source):
            if armed[0]:
                inside.set()
                finish.wait(5)
            return make_layer().forward(source)

        _, _, saved_input, saved_hidden = self.save_step(pool, replay=replay)
        pool.evict(saved_hidden.activation_id)

        errors: list[BaseException] = []

        def worker():
            try:
                with pool.lease(saved_hidden.activation_id):
                    pass
            except BaseException as exc:  # noqa: BLE001 - collected for assertions
                errors.append(exc)

        armed[0] = True
        leader = threading.Thread(target=worker)
        leader.start()
        self.assertTrue(inside.wait(5))
        waiter = threading.Thread(target=worker)
        waiter.start()
        deadline = threading.Event()
        while not deadline.wait(0.01):
            flight = pool._flights.get(saved_hidden.activation_id)
            if flight is not None and flight.waiters == 1:
                break
        else:
            self.fail("second lease never joined the recompute flight")
        self.assertTrue(pool.release(saved_hidden.activation_id))
        finish.set()
        leader.join(5)
        waiter.join(5)
        self.assertEqual(len(errors), 2)
        self.assertTrue(all(isinstance(error, LeaseError) for error in errors))
        # Cancellation did not leak or double-count anything: the input pin is
        # gone, the input itself is still retained, and no recompute was shared.
        self.assertEqual(pool.metrics.recomputes, 0)
        self.assertEqual(pool.metrics.recompute_shares, 0)
        self.assertEqual(pool.metrics.recompute_failures, 0)
        references = pool.audit()["references"]
        self.assertTrue(all(entry["dependencies"] == 0 for entry in references.values()))
        pool.release(saved_input.activation_id)
        self.assertEqual(pool.metrics.current_bytes, 0)


class GradientAgreementTests(RecomputeTestBase):
    def test_session_recompute_matches_reference_exactly_under_lossless_budget(self):
        pool = self.make_pool()
        layer = make_layer()
        step_input = make_input()
        result = TrainingSession(pool).linear_relu_sum(step_input, layer, "step-0", recompute=True)
        reference = reference_linear_relu_sum(step_input, layer)
        self.assertEqual(result.loss, reference.loss)
        self.assertLess(compare_gradients(reference.grad_input, result.grad_input).max_absolute, 1e-12)
        self.assertLess(compare_gradients(reference.grad_weight, result.grad_weight).max_absolute, 1e-12)
        self.assertLess(compare_gradients(reference.grad_bias, result.grad_bias).max_absolute, 1e-12)
        self.assertEqual(pool.metrics.evictions, 1)
        self.assertEqual(pool.metrics.recomputes, 1)
        self.assertEqual(pool.metrics.current_bytes, 0)

    def test_gradients_satisfy_lossy_budget_against_independent_reference(self):
        codec = BlockCodec(CodecConfig(block_size=4, codebook_size=3, outlier_sigma=2.0))
        policy = BudgetPolicy(0.06, 0.4, 0.12, preserve_sign=True)
        pool = ActivationPool(codec, policy)
        layer = make_layer()
        step_input = Tensor.from_values([0.5, 0.52, -0.48, -0.5, 0.1, -0.12], (2, 3), "lossy-input")
        hidden = layer.forward(step_input)
        saved_input = pool.save(step_input, "step-0")
        quantized = [
            decision for decision in saved_input.decisions
            if decision.decision.value == "quantized" and decision.certificate.max_absolute > 0
        ]
        self.assertTrue(quantized, "test requires a genuinely lossy stored input")
        saved_hidden = pool.save(
            hidden, "step-0", recipe=layer.replay_recipe(saved_input.activation_id)
        )
        pool.evict_microbatch("step-0")
        output = ReLU.forward(hidden)
        grad_output = Sum.backward(output)
        with pool.lease(saved_hidden.activation_id) as restored_hidden:
            grad_hidden = ReLU.backward(restored_hidden, grad_output)
        grad_input, grad_weight, grad_bias = layer.backward(step_input, grad_hidden)
        reference = reference_linear_relu_sum(step_input, layer)
        for candidate, expected in (
            (grad_input, reference.grad_input),
            (grad_weight, reference.grad_weight),
            (grad_bias, reference.grad_bias),
        ):
            report = compare_gradients(expected, candidate)
            self.assertLessEqual(report.max_absolute, policy.max_absolute)
            self.assertLessEqual(report.max_relative, policy.max_relative)
            self.assertLessEqual(report.l2_relative, policy.max_l2_relative)


class SnapshotInteractionTests(RecomputeTestBase):
    def test_snapshot_rejects_evicted_activations(self):
        pool = self.make_pool()
        _, _, saved_input, saved_hidden = self.save_step(pool)
        pool.evict(saved_hidden.activation_id)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pool.json"
            with self.assertRaises(SnapshotError):
                SnapshotCodec.dump(pool, path)
            pool.release(saved_hidden.activation_id)
            SnapshotCodec.dump(pool, path)
            restored = SnapshotCodec.load(path)
            with restored.lease(saved_input.activation_id) as decoded:
                self.assertEqual(decoded.values, make_input().values)


class DemoReportTests(unittest.TestCase):
    def test_demo_recompute_flow_stays_within_budget(self):
        from cadencepool.demo import run_demo

        report = run_demo()["recompute_eviction"]
        self.assertTrue(report["gradient_within_budget"])
        self.assertEqual(report["verified_recomputes"], report["steps"])
        self.assertLess(
            report["retained_bytes_with_eviction"], report["retained_bytes_standard"]
        )


if __name__ == "__main__":
    unittest.main()
