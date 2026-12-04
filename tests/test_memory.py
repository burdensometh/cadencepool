import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.reclaim import (
    ActivationPool,
    SnapshotCodec,
    block_buffer_bytes,
    lease_buffer_bytes,
    manifest_buffer_bytes,
)
from cadencepool.tensor import Tensor


class PhysicalMemoryTests(unittest.TestCase):
    def make_pool(self, **kwargs):
        return ActivationPool(
            BlockCodec(CodecConfig(block_size=3, codebook_size=2)),
            BudgetPolicy(0.0, 0.0, 0.0, True),
            **kwargs,
        )

    def assert_recount_matches(self, pool):
        recount = pool.recount()
        metrics = pool.metrics
        self.assertEqual(metrics.resident_current_bytes, recount["resident_current_bytes"])
        self.assertEqual(metrics.transient_current_bytes, recount["transient_current_bytes"])
        self.assertEqual(metrics.current_bytes, recount["current_bytes"])
        self.assertEqual(metrics.logical_current_bytes, recount["logical_current_bytes"])

    def test_resident_ledger_tracks_real_block_and_manifest_buffers(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4, 5, 6], (2, 3)), "m0")
        metrics = pool.metrics
        expected_resident = (
            sum(block_buffer_bytes(block) for block in saved.encoded.blocks)
            + manifest_buffer_bytes(saved.encoded)
        )
        self.assertEqual(metrics.resident_current_bytes, expected_resident)
        self.assertEqual(metrics.transient_current_bytes, 0)
        self.assertEqual(metrics.current_bytes, expected_resident)
        self.assertEqual(metrics.resident_peak_bytes, expected_resident)
        self.assert_recount_matches(pool)

    def test_logical_payload_stays_a_separate_metric(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4, 5, 6], (2, 3)), "m0")
        logical = sum(block.physical_bytes for block in saved.encoded.blocks)
        metrics = pool.metrics
        self.assertEqual(metrics.logical_current_bytes, logical)
        self.assertEqual(metrics.logical_peak_bytes, logical)
        # The logical formula is not a buffer measurement and must not pass
        # for the physical peak.
        self.assertLess(metrics.logical_peak_bytes, metrics.resident_peak_bytes)
        self.assertGreater(metrics.peak_bytes, metrics.logical_peak_bytes)
        self.assert_recount_matches(pool)

    def test_shared_blocks_are_charged_once(self):
        pool = self.make_pool()
        tensor = Tensor.from_values([1, 2, 3, 4, 5, 6], (2, 3))
        first = pool.save(tensor, "m0")
        after_first = pool.metrics.resident_current_bytes
        second = pool.save(tensor, "m1")
        after_second = pool.metrics.resident_current_bytes
        self.assertEqual(pool.metrics.blocks_reused, len(first.encoded.blocks))
        # The second save adds only its manifest; the shared blocks are not
        # charged again.
        self.assertEqual(after_second - after_first, manifest_buffer_bytes(second.encoded))
        self.assert_recount_matches(pool)
        pool.release(first.activation_id)
        self.assertGreater(pool.metrics.resident_current_bytes, 0)
        self.assert_recount_matches(pool)
        pool.release(second.activation_id)
        self.assertEqual(pool.metrics.current_bytes, 0)
        self.assertEqual(pool.metrics.logical_current_bytes, 0)
        self.assert_recount_matches(pool)

    def test_concurrent_leases_charge_independent_decode_buffers(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4, 5, 6], (2, 3)), "m0")
        baseline = pool.metrics.current_bytes
        first = pool.lease(saved.activation_id)
        first_tensor = first.__enter__()
        single = pool.metrics.transient_current_bytes
        self.assertEqual(single, lease_buffer_bytes(first_tensor))
        self.assertEqual(pool.metrics.current_bytes, baseline + single)
        second = pool.lease(saved.activation_id)
        second_tensor = second.__enter__()
        self.assertIsNot(first_tensor, second_tensor)
        self.assertEqual(pool.metrics.transient_current_bytes, single + lease_buffer_bytes(second_tensor))
        self.assertEqual(pool.metrics.transient_current_bytes, 2 * single)
        self.assertEqual(pool.metrics.transient_peak_bytes, 2 * single)
        self.assertEqual(pool.metrics.peak_bytes, baseline + 2 * single)
        self.assert_recount_matches(pool)
        second.__exit__(None, None, None)
        self.assertEqual(pool.metrics.transient_current_bytes, single)
        first.__exit__(None, None, None)
        self.assertEqual(pool.metrics.transient_current_bytes, 0)
        self.assertEqual(pool.metrics.current_bytes, baseline)
        self.assert_recount_matches(pool)

    def test_abnormal_lease_exit_restores_recomputable_bytes(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4, 5, 6], (2, 3)), "m0")
        baseline = pool.metrics.current_bytes
        with self.assertRaises(RuntimeError):
            with pool.lease(saved.activation_id):
                raise RuntimeError("boom")
        self.assertEqual(pool.metrics.transient_current_bytes, 0)
        self.assertEqual(pool.metrics.current_bytes, baseline)
        self.assert_recount_matches(pool)

    def test_abnormal_lease_exit_after_release_drains_to_zero(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4, 5, 6], (2, 3)), "m0")
        with self.assertRaises(RuntimeError):
            with pool.lease(saved.activation_id):
                pool.release(saved.activation_id)
                raise RuntimeError("boom")
        self.assertEqual(pool.metrics.current_bytes, 0)
        self.assertEqual(pool.metrics.logical_current_bytes, 0)
        self.assert_recount_matches(pool)

    def test_fault_during_save_rolls_back_to_recomputable_bytes(self):
        pool = self.make_pool()
        pool.fault_hook = (
            lambda point: (_ for _ in ()).throw(RuntimeError("stop"))
            if point == "after-block-admission"
            else None
        )
        with self.assertRaises(RuntimeError):
            pool.save(Tensor.from_values([1, 2, 3, 4, 5, 6], (2, 3)))
        self.assertEqual(pool.metrics.resident_current_bytes, 0)
        self.assertEqual(pool.metrics.current_bytes, 0)
        self.assertEqual(pool.metrics.logical_current_bytes, 0)
        self.assert_recount_matches(pool)

    def test_fault_before_decode_charges_no_transient_bytes(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3], (3,)), "m0")
        baseline = pool.metrics.current_bytes
        pool.fault_hook = (
            lambda point: (_ for _ in ()).throw(RuntimeError("stop"))
            if point == "before-decode"
            else None
        )
        with self.assertRaises(RuntimeError):
            with pool.lease(saved.activation_id):
                pass
        self.assertEqual(pool.metrics.transient_current_bytes, 0)
        self.assertEqual(pool.metrics.decode_count, 0)
        self.assertEqual(pool.metrics.current_bytes, baseline)
        self.assert_recount_matches(pool)

    def test_release_returns_manifest_bytes(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3], (3,)), "m0")
        pool.release(saved.activation_id)
        self.assertEqual(pool.metrics.resident_current_bytes, 0)
        self.assertEqual(pool.metrics.current_bytes, 0)
        self.assert_recount_matches(pool)

    def test_snapshot_restore_rebuilds_the_physical_ledger(self):
        pool = self.make_pool()
        pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")
        pool.save(Tensor.from_values([5, 6, 7], (3,)), "m1")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            SnapshotCodec.dump(pool, path)
            restored = SnapshotCodec.load(path)
        self.assertEqual(restored.metrics.resident_current_bytes, pool.metrics.resident_current_bytes)
        self.assertEqual(restored.metrics.current_bytes, pool.metrics.current_bytes)
        self.assertEqual(restored.metrics.logical_current_bytes, pool.metrics.logical_current_bytes)
        self.assert_recount_matches(restored)

    def test_metrics_dict_separates_physical_and_logical(self):
        pool = self.make_pool()
        pool.save(Tensor.from_values([1, 2, 3], (3,)), "m0")
        report = pool.metrics.to_dict()
        for key in (
            "current_bytes",
            "peak_bytes",
            "resident_current_bytes",
            "resident_peak_bytes",
            "transient_current_bytes",
            "transient_peak_bytes",
            "logical_current_bytes",
            "logical_peak_bytes",
        ):
            self.assertIn(key, report)
        self.assertEqual(
            report["current_bytes"],
            report["resident_current_bytes"] + report["transient_current_bytes"],
        )
        audit = pool.audit()
        self.assertEqual(audit["recount"]["current_bytes"], report["current_bytes"])


if __name__ == "__main__":
    unittest.main()
