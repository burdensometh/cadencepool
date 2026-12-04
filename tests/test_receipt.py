import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.errors import ReceiptConflict, ReceiptInProgress
from cadencepool.reclaim import ActivationPool, Gradients, SnapshotCodec
from cadencepool.tensor import Tensor


def make_pool() -> ActivationPool:
    return ActivationPool(
        BlockCodec(CodecConfig(block_size=2, codebook_size=2)),
        BudgetPolicy(0.0, 0.0, 0.0, True),
    )


def make_gradients(scale: float = 1.0) -> Gradients:
    return Gradients(
        Tensor.from_values([scale, scale], (1, 2), "grad_input"),
        Tensor.from_values([scale, scale, scale, scale], (2, 2), "grad_weight"),
        Tensor.from_values([scale, scale], (2,), "grad_bias"),
    )


class CompletionReceiptTests(unittest.TestCase):
    def test_completion_releases_once_and_accumulates_once(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")
        receipt = pool.complete(saved.activation_id, "step-1", make_gradients())
        self.assertTrue(receipt.released)
        self.assertEqual(pool.active_activation_ids(), ())
        self.assertEqual(pool.metrics.current_bytes, 0)
        self.assertEqual(pool.aggregate_count(), 1)

    def test_retry_after_published_receipt_replays_same_result(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")
        first = pool.complete(saved.activation_id, "step-1", make_gradients())
        second = pool.complete(saved.activation_id, "step-1", make_gradients())
        self.assertIs(first, second)
        self.assertEqual(second.grad_weight.values, [1.0, 1.0, 1.0, 1.0])
        # A replay must not release or accumulate again.
        self.assertEqual(pool.metrics.completions, 1)
        self.assertEqual(pool.metrics.completion_replays, 1)
        self.assertEqual(pool.aggregate_count(), 1)

    def test_replay_does_not_change_when_retried_with_different_gradients(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")
        first = pool.complete(saved.activation_id, "step-1", make_gradients(1.0))
        # A retry that was raced/mis-serialized may carry a different payload;
        # committed results win.
        second = pool.complete(saved.activation_id, "step-1", make_gradients(9.0), loss=9.0)
        self.assertEqual(second.grad_weight.values, first.grad_weight.values)
        self.assertEqual(second.loss, first.loss)
        self.assertEqual(pool.aggregate_count(), 1)

    def test_retry_does_not_need_gradients(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3], (3,)))
        first = pool.complete(saved.activation_id, "step-1", make_gradients())
        second = pool.complete(saved.activation_id, "step-1", None)
        self.assertEqual(second.grad_weight.values, first.grad_weight.values)

    def test_failure_before_publish_allows_safe_retry(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")
        attempts = {"count": 0}

        def fault(point: str) -> None:
            if point == "before-receipt-publish" and attempts["count"] == 0:
                attempts["count"] += 1
                raise RuntimeError("crash before publish")

        pool.fault_hook = fault
        with self.assertRaises(RuntimeError):
            pool.complete(saved.activation_id, "step-1", make_gradients())
        # Nothing was published: the activation is still active and no
        # gradients were accumulated.
        self.assertIn(saved.activation_id, pool.active_activation_ids())
        self.assertEqual(pool.aggregate_count(), 0)
        self.assertIsNone(pool.receipt(saved.activation_id))

        pool.fault_hook = None
        receipt = pool.complete(saved.activation_id, "step-1", make_gradients())
        self.assertTrue(receipt.released)
        self.assertEqual(pool.aggregate_count(), 1)
        self.assertEqual(pool.active_activation_ids(), ())

    def test_failure_during_accumulation_rolls_back_ledger(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")

        def fault(point: str) -> None:
            if point == "after-gradient-accumulation":
                raise RuntimeError("crash after accumulation")

        pool.fault_hook = fault
        with self.assertRaises(RuntimeError):
            pool.complete(saved.activation_id, "step-1", make_gradients())
        self.assertEqual(pool.aggregate_count(), 0)
        self.assertIsNone(pool.receipt(saved.activation_id))
        self.assertIn(saved.activation_id, pool.active_activation_ids())

    def test_lost_response_after_publish_still_commits(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")

        def fault(point: str) -> None:
            if point == "after-receipt-publish":
                raise RuntimeError("response lost")

        pool.fault_hook = fault
        with self.assertRaises(RuntimeError):
            pool.complete(saved.activation_id, "step-1", make_gradients())
        # The caller saw an error, but the completion is committed; a retry
        # returns the same result without doing work twice.
        pool.fault_hook = None
        receipt = pool.complete(saved.activation_id, "step-1", make_gradients())
        self.assertEqual(receipt.grad_weight.values, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(pool.aggregate_count(), 1)
        self.assertEqual(pool.metrics.completions, 1)

    def test_different_training_step_is_rejected(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")
        pool.complete(saved.activation_id, "step-1", make_gradients())
        with self.assertRaises(ReceiptConflict):
            pool.complete(saved.activation_id, "step-2", make_gradients())
        self.assertEqual(pool.aggregate_count(), 1)

    def test_completion_requires_training_step(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3], (3,)))
        from cadencepool.errors import ReceiptError
        with self.assertRaises(ReceiptError):
            pool.complete(saved.activation_id, "", make_gradients())

    def test_receipt_survives_snapshot_reopen(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")
        pool.complete(saved.activation_id, "step-1", make_gradients())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            SnapshotCodec.dump(pool, path)
            # The activation itself is released and thus absent from the
            # snapshot's activation list; the completion must still be there.
            restored = SnapshotCodec.load(path)
            self.assertEqual(restored.aggregate_count(), 1)
            self.assertTrue(restored.is_completed(saved.activation_id))
            replay = restored.complete(saved.activation_id, "step-1", None)
            self.assertEqual(replay.grad_weight.values, [1.0, 1.0, 1.0, 1.0])
            self.assertEqual(restored.aggregate_count(), 1)
            with self.assertRaises(ReceiptConflict):
                restored.complete(saved.activation_id, "step-2", make_gradients())
            self.assertEqual(restored.aggregate_count(), 1)

    def test_in_progress_completion_is_not_silently_duplicated(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")

        def reenter(point: str) -> None:
            if point == "after-gradient-accumulation":
                with self.assertRaises(ReceiptInProgress):
                    pool.complete(saved.activation_id, "step-1", make_gradients())

        pool.fault_hook = reenter
        pool.complete(saved.activation_id, "step-1", make_gradients())
        self.assertEqual(pool.aggregate_count(), 1)


if __name__ == "__main__":
    unittest.main()
