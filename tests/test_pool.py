import unittest

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.errors import LeaseError, PoolStateError
from cadencepool.reclaim import ActivationPool
from cadencepool.tensor import Tensor


class PoolTests(unittest.TestCase):
    def make_pool(self, **kwargs):
        return ActivationPool(
            BlockCodec(CodecConfig(block_size=3, codebook_size=2)),
            BudgetPolicy(0.0, 0.0, 0.0, True),
            **kwargs,
        )

    def test_lease_keeps_blocks_alive_after_release(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4, 5, 6], (2, 3)), "m0")
        context = pool.lease(saved.activation_id)
        decoded = context.__enter__()
        self.assertEqual(decoded.values, [1, 2, 3, 4, 5, 6])
        pool.release(saved.activation_id)
        self.assertGreater(pool.metrics.current_bytes, 0)
        context.__exit__(None, None, None)
        self.assertEqual(pool.metrics.current_bytes, 0)

    def test_release_is_idempotent(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3], (3,)))
        self.assertTrue(pool.release(saved.activation_id))
        self.assertFalse(pool.release(saved.activation_id))

    def test_cancel_releases_only_target_microbatch(self):
        pool = self.make_pool()
        first = pool.save(Tensor.from_values([1, 2, 3], (3,)), "first")
        second = pool.save(Tensor.from_values([4, 5, 6], (3,)), "second")
        self.assertEqual(pool.cancel_microbatch("first"), 1)
        with self.assertRaises(LeaseError):
            with pool.lease(first.activation_id):
                pass
        with pool.lease(second.activation_id) as value:
            self.assertEqual(len(value.values), 3)

    def test_fault_during_save_rolls_back_admitted_blocks(self):
        pool = self.make_pool()
        pool.fault_hook = lambda point: (_ for _ in ()).throw(RuntimeError("stop")) if point == "after-block-admission" else None
        with self.assertRaises(RuntimeError):
            pool.save(Tensor.from_values([1, 2, 3], (3,)))
        self.assertEqual(pool.audit()["stored_blocks"], 0)
        self.assertEqual(pool.metrics.current_bytes, 0)

    def test_byte_limit_is_transactional(self):
        pool = self.make_pool(byte_limit=1)
        with self.assertRaises(PoolStateError):
            pool.save(Tensor.from_values([1, 2, 3], (3,)))
        self.assertEqual(pool.metrics.current_bytes, 0)


if __name__ == "__main__":
    unittest.main()

