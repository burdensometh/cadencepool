import unittest

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.errors import PoolStateError
from cadencepool.reclaim import ActivationPool, SaveSemantics
from cadencepool.tensor import Storage, Tensor, TensorLayout

LOSSLESS_POLICY = BudgetPolicy(0.0, 0.0, 0.0, True)
CODEC = CodecConfig(block_size=2, codebook_size=2)


def make_pool(**kwargs):
    return ActivationPool(BlockCodec(CODEC), LOSSLESS_POLICY, **kwargs)


class SnapshotSemanticsTests(unittest.TestCase):
    def test_default_save_ignores_later_writes(self):
        pool = make_pool()
        tensor = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (2, 2))
        saved = pool.save(tensor)
        self.assertEqual(saved.semantics, SaveSemantics.SNAPSHOT)
        tensor.write((0, 0), 99.0)
        tensor.write_flat(0, [7.0, 8.0])
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(saved.copied_bytes, 0)

    def test_legacy_positional_microbatch_call_keeps_old_result(self):
        pool = make_pool()
        tensor = Tensor.from_values([5.0, 6.0], (2,))
        saved = pool.save(tensor, "legacy-batch")
        tensor.write((0,), -1.0)
        self.assertEqual(saved.microbatch, "legacy-batch")
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [5.0, 6.0])

    def test_pool_wide_default_can_be_copy_on_write(self):
        pool = make_pool(save_semantics="cow")
        tensor = Tensor.from_values([1.0, 2.0], (2,))
        saved = pool.save(tensor)
        self.assertEqual(saved.semantics, SaveSemantics.COPY_ON_WRITE)
        tensor.write((0,), 10.0)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0])

    def test_conflicting_semantics_arguments_are_rejected(self):
        pool = make_pool()
        tensor = Tensor.from_values([1.0, 2.0], (2,))
        with self.assertRaises(Exception):
            pool.save(tensor, copy_on_write=True, semantics="snapshot")


class CopyOnWriteSemanticsTests(unittest.TestCase):
    def test_write_after_save_is_not_visible_to_backward(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (2, 2))
        saved = pool.save_copy_on_write(base, "cow")
        self.assertEqual(saved.semantics, SaveSemantics.COPY_ON_WRITE)
        self.assertFalse(saved.materialized)
        self.assertEqual(saved.copied_bytes, 0)
        base.write((1, 1), 40.0)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(saved.copied_values, 1)
        self.assertEqual(saved.copied_bytes, 8)
        self.assertEqual(saved.copied_windows, ((3, 4),))

    def test_copy_on_write_copies_only_touched_window(self):
        pool = make_pool()
        base = Tensor.from_values([0.0] * 8, (8,))
        saved = pool.save_copy_on_write(base)
        base.write((5,), 1.0)
        base.write((6,), 2.0)
        base.write((1,), 3.0)
        self.assertEqual(saved.copied_windows, ((1, 2), (5, 7)))
        self.assertEqual(saved.copied_values, 3)
        self.assertEqual(saved.copied_bytes, 24)

    def test_copy_on_write_counts_frozen_bytes_in_peak(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (4,))
        saved = pool.save_copy_on_write(base)
        base.write((0,), 9.0)
        self.assertEqual(pool.metrics.frozen_bytes, 8)
        # The frozen window is real peak memory, not just a bookkeeping counter.
        self.assertEqual(pool.metrics.peak_bytes, pool.metrics.current_bytes)
        self.assertEqual(pool.metrics.peak_bytes, 8)
        pool.release(saved.activation_id)
        self.assertEqual(pool.metrics.frozen_bytes, 0)
        self.assertEqual(pool.metrics.current_bytes, 0)
        self.assertEqual(pool.metrics.peak_bytes, 8)
        self.assertEqual(saved.copied_bytes, 8)

    def test_peak_includes_encoded_blocks_and_frozen_window(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (4,))
        saved = pool.save_copy_on_write(base)
        base.write((0,), 9.0)
        # Pool bytes count encoded block payloads, not the tensor-manifest overhead.
        block_bytes = sum(block.physical_bytes for block in saved.encoded.blocks)
        self.assertEqual(pool.metrics.frozen_bytes, 0)
        self.assertEqual(pool.metrics.peak_bytes, saved.copied_bytes + block_bytes)

    def test_release_without_write_still_frees_listener(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0], (2,))
        saved = pool.save_copy_on_write(base)
        self.assertEqual(base.storage.listener_count, 1)
        pool.release(saved.activation_id)
        self.assertEqual(base.storage.listener_count, 0)

    def test_materialize_does_not_capture_unrelated_later_writes(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (2, 2))
        saved = pool.save_copy_on_write(base)
        base.write((0, 0), 9.0)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0, 3.0, 4.0])
        base.write((1, 0), 77.0)
        with pool.lease(saved.activation_id) as decoded_again:
            self.assertEqual(decoded_again.values, [1.0, 2.0, 3.0, 4.0])

    def test_second_write_to_frozen_position_does_not_double_charge(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0], (2,))
        saved = pool.save_copy_on_write(base)
        base.write((0,), 5.0)
        base.write((0,), 6.0)
        self.assertEqual(saved.copied_values, 1)
        self.assertEqual(pool.metrics.frozen_bytes, 8)


class PhysicalOverlapTests(unittest.TestCase):
    def test_write_through_transpose_freezes_overlapping_physical_values(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        view = base.transpose()
        saved = pool.save_copy_on_write(view)
        # (1, 0) in the transposed view addresses physical index 1.
        view.write((1, 0), 200.0)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
        self.assertEqual(saved.copied_indices, (1,))

    def test_write_through_base_freezes_values_seen_by_saved_view(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (2, 2))
        view = base.transpose()
        saved = pool.save_copy_on_write(view)
        base.write((0, 1), 20.0)  # physical index 1, logical view position 0/1
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 3.0, 2.0, 4.0])
        self.assertEqual(saved.copied_indices, (1,))
        # The shared base itself does see the new value.
        self.assertEqual(base.values, [1.0, 20.0, 3.0, 4.0])

    def test_reversed_negative_stride_view_reports_correct_physical_window(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (4,))
        reversed_view = base.reverse(0)
        saved = pool.save_copy_on_write(reversed_view)
        base.write((3,), 40.0)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [4.0, 3.0, 2.0, 1.0])
        self.assertEqual(saved.copied_indices, (3,))

    def test_stride_aliasing_same_physical_index_twice_freezes_once(self):
        pool = make_pool()
        storage = Storage([1.0, 2.0])
        overlapping = Tensor(storage, TensorLayout((2, 2), (0, 1)))
        saved = pool.save_copy_on_write(overlapping)
        self.assertEqual(overlapping.values, [1.0, 2.0, 1.0, 2.0])
        storage.write((0,), 9.0)
        self.assertEqual(saved.copied_values, 1)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0, 1.0, 2.0])

    def test_slice_spanning_saved_domain_copies_only_intersection(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (4,))
        saved = pool.save_copy_on_write(base)
        base.storage.values[2:4] = [30.0, 40.0]
        self.assertEqual(saved.copied_windows, ((2, 4),))
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0, 3.0, 4.0])

    def test_write_outside_saved_window_copies_nothing(self):
        pool = make_pool()
        storage = Storage([0.0] * 4)
        # Save only the last two physical positions.
        saved = pool.save_copy_on_write(Tensor(storage, TensorLayout((2,), (1,), offset=2)))
        storage.write((0,), 8.0)
        self.assertEqual(saved.copied_bytes, 0)
        storage.write((2,), 8.0)
        self.assertEqual(saved.copied_bytes, 8)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [0.0, 0.0])

    def test_direct_value_assignment_and_mutate_are_intercepted(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0], (2,))
        saved = pool.save_copy_on_write(base)
        base.storage.values[1] = 22.0
        base.storage.mutate(0, 11.0)
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0])
        self.assertEqual(saved.copied_values, 2)

    def test_write_many_uses_physical_overlap_once(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (2, 2))
        view = base.transpose()
        saved = pool.save_copy_on_write(view)
        # Both logical entries map to distinct physical positions 1 and 2.
        view.write_many([((0, 1), 9.0), ((1, 0), 8.0)])
        with pool.lease(saved.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 3.0, 2.0, 4.0])
        self.assertEqual(saved.copied_indices, (1, 2))


class MultipleSnapshotTests(unittest.TestCase):
    def test_two_saves_share_one_listener_and_freeze_independently(self):
        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (2, 2))
        view = base.transpose()
        direct = pool.save_copy_on_write(base)
        transposed = pool.save_copy_on_write(view)
        self.assertEqual(base.storage.listener_count, 1)
        base.write((0, 0), 9.0)
        self.assertEqual(direct.copied_indices, (0,))
        self.assertEqual(transposed.copied_indices, (0,))
        self.assertEqual(pool.metrics.frozen_bytes, 16)
        with pool.lease(direct.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0, 3.0, 4.0])
        with pool.lease(transposed.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 3.0, 2.0, 4.0])

    def test_rejected_write_freezes_no_snapshot_at_all(self):
        pool = make_pool(byte_limit=8)
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (2, 2))
        # Each copy-on-write save would freeze one position for this write, so the
        # combined 16 bytes exceed the 8-byte budget.
        direct = pool.save_copy_on_write(base)
        transposed = pool.save_copy_on_write(base.transpose())
        with self.assertRaises(PoolStateError):
            base.write((0, 0), 9.0)
        self.assertEqual(direct.copied_bytes, 0)
        self.assertEqual(transposed.copied_bytes, 0)
        self.assertEqual(pool.metrics.frozen_bytes, 0)
        self.assertEqual(base.values, [1.0, 2.0, 3.0, 4.0])


class SnapshotPersistenceTests(unittest.TestCase):
    def test_cow_activation_is_serialized_from_frozen_values(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from cadencepool.reclaim import SnapshotCodec

        pool = make_pool()
        base = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (2, 2))
        saved = pool.save_copy_on_write(base)
        base.write((0, 0), 42.0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            SnapshotCodec.dump(pool, path)
            restored = SnapshotCodec.load(path)
            with restored.lease(saved.activation_id) as decoded:
                self.assertEqual(decoded.values, [1.0, 2.0, 3.0, 4.0])


class StorageGuardTests(unittest.TestCase):
    def test_storage_length_cannot_change(self):
        base = Tensor.from_values([1.0, 2.0], (2,))
        for attempt in (
            lambda: base.storage.values.append(3.0),
            lambda: base.storage.values.clear(),
            lambda: base.storage.values.__delitem__(0),
        ):
            with self.assertRaises(Exception):
                attempt()
        self.assertEqual(len(base.storage.values), 2)


if __name__ == "__main__":
    unittest.main()
