import unittest

from cadencepool.budget import BudgetPolicy
from cadencepool.errors import LayoutError, LeaseError, PoolStateError
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.reclaim import ActivationPool, SliceLease
from cadencepool.tensor import LogicalSlice, Tensor


class SpyCodec(BlockCodec):
    """Records which block decode entry points the slice path uses."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_decode_calls: list[str] = []
        self.slice_decode_calls: list[tuple[str, int, int]] = []

    def decode_block(self, block):
        self.block_decode_calls.append(block.content_id)
        return super().decode_block(block)

    def decode_slice(self, block, start, stop):
        self.slice_decode_calls.append((block.content_id, start, stop))
        return super().decode_slice(block, start, stop)


class SliceLeaseTests(unittest.TestCase):
    def make_pool(self, codec=None, **kwargs):
        return ActivationPool(
            codec or BlockCodec(CodecConfig(block_size=3, codebook_size=2)),
            BudgetPolicy(0.0, 0.0, 0.0, True),
            **kwargs,
        )

    def save_range(self, pool, values=None, shape=(4, 3), name="range"):
        data = list(range(12)) if values is None else values
        tensor = Tensor.from_values([float(v) for v in data], shape, name)
        return pool.save(tensor, "m0"), tensor

    # ------------------------------------------------------------------
    # Core slicing semantics
    # ------------------------------------------------------------------

    def test_flat_slice_returns_exact_logical_values_in_order(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool)
        with pool.lease_slice(saved.activation_id, slice(2, 8)) as lease:
            self.assertIsInstance(lease, SliceLease)
            self.assertIsInstance(lease, Tensor)
            self.assertEqual(lease.values, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
            self.assertEqual(lease.layout.shape, (6,))
            self.assertEqual(lease.selected_count, 6)
            self.assertEqual(lease.numel, 6)

    def test_positional_bounds_and_lease_keyword_delegation_match(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool)

        with pool.lease_slice(saved.activation_id, 4, 7) as lease:
            self.assertEqual(lease.values, [4.0, 5.0, 6.0])
            self.assertEqual(lease.decode_count, 2)

        with pool.lease(saved.activation_id, slice(0, 3)) as lease:
            self.assertIsInstance(lease, SliceLease)
            self.assertEqual(lease.values, [0.0, 1.0, 2.0])

        with pool.lease_range(saved.activation_id, 9, 12) as lease:
            self.assertEqual(lease.values, [9.0, 10.0, 11.0])

        with pool.slice_lease(saved.activation_id, LogicalSlice.flat_bounds(6, 9)) as lease:
            self.assertEqual(lease.values, [6.0, 7.0, 8.0])

    def test_axes_slice_on_contiguous_2d_tensor(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool, shape=(4, 3))
        # rows 0..1, columns 1..2 of a (4,3) row-major tensor (row width 3):
        # ordinals 1,2 (block [0,3)) and 4,5 (block [3,6)).
        with pool.lease_slice(saved.activation_id, (slice(0, 2), slice(1, 3))) as lease:
            self.assertEqual(lease.layout.shape, (2, 2))
            self.assertEqual(lease.values, [1.0, 2.0, 4.0, 5.0])
            self.assertEqual(lease.decode_count, 2)

    def test_integer_axis_index_collapses_axis(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool, shape=(4, 3))
        with pool.lease_slice(saved.activation_id, (1, slice(None))) as lease:
            self.assertEqual(lease.layout.shape, (3,))
            self.assertEqual(lease.values, [3.0, 4.0, 5.0])

    def test_negative_flat_index_and_step(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool)
        with pool.lease_slice(saved.activation_id, slice(-3, None)) as lease:
            self.assertEqual(lease.values, [9.0, 10.0, 11.0])
        with pool.lease_slice(saved.activation_id, slice(0, 12, 2)) as lease:
            self.assertEqual(lease.values, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])

    # ------------------------------------------------------------------
    # Non-contiguous views: order must follow the view's logical frame
    # ------------------------------------------------------------------

    def test_axes_slice_across_transposed_view_keeps_logical_order(self):
        pool = self.make_pool(BlockCodec(CodecConfig(block_size=2, codebook_size=2)))
        base = Tensor.from_values([0.2, -0.3, 0.5, 0.9, -0.7, 0.4], (2, 3), "base")
        view = base.transpose(0, 1, "base.transpose")
        self.assertEqual(view.layout.shape, (3, 2))
        self.assertEqual(view.values, [0.2, 0.9, -0.3, -0.7, 0.5, 0.4])
        saved = pool.save(view, "view")

        # rows 1..2 of the transposed view, both columns:
        # logical ordinals 2,3,4,5 -> [-0.3, -0.7, 0.5, 0.4]
        with pool.lease_slice(saved.activation_id, (slice(1, 3), slice(None))) as lease:
            self.assertEqual(lease.layout.shape, (2, 2))
            self.assertEqual(lease.values, [-0.3, -0.7, 0.5, 0.4])
            self.assertEqual(lease.decode_count, 2)  # blocks [2,4) and [4,6)

        # A flat logical slice of the same non-contiguous view.
        with pool.lease_slice(saved.activation_id, slice(1, 4)) as lease:
            self.assertEqual(lease.values, [0.9, -0.3, -0.7])

    def test_negative_stride_reversed_view_slice_order(self):
        pool = self.make_pool(BlockCodec(CodecConfig(block_size=2, codebook_size=2)))
        tensor = Tensor.from_values([1.0, 2.0, 3.0, 4.0], (4,), "t")
        reversed_view = tensor.reverse(0)
        self.assertEqual(reversed_view.values, [4.0, 3.0, 2.0, 1.0])
        saved = pool.save(reversed_view, "rev")

        # Reversing the logical axis of an already negative-stride view
        # reconstructs the original order.
        with pool.lease_slice(saved.activation_id, LogicalSlice.axes([slice(None, None, -1)])) as lease:
            self.assertEqual(lease.values, [1.0, 2.0, 3.0, 4.0])

        with pool.lease_slice(saved.activation_id, slice(1, 3)) as lease:
            self.assertEqual(lease.values, [3.0, 2.0])

    # ------------------------------------------------------------------
    # Block selectivity, decode counts and byte reporting
    # ------------------------------------------------------------------

    def test_only_intersecting_blocks_are_decoded_and_counted(self):
        codec = SpyCodec(CodecConfig(block_size=3, codebook_size=2))
        pool = self.make_pool(codec)
        saved, _ = self.save_range(pool)
        all_ids = [block.content_id for block in saved.encoded.blocks]
        self.assertEqual(len(all_ids), 4)
        block_calls_at_save = len(codec.block_decode_calls)

        before = pool.metrics.decode_count
        with pool.lease_slice(saved.activation_id, slice(2, 8)) as lease:
            touched = list(lease.block_ids)
            self.assertEqual(touched, all_ids[0:3])
            self.assertEqual(lease.decode_count, 3)
            # The pool-level decode counter grows only by decoded blocks.
            self.assertEqual(pool.metrics.decode_count - before, 3)
            self.assertEqual(pool.metrics.slice_leases, 1)
            self.assertEqual(pool.metrics.slice_blocks_decoded, 3)

            # No whole-block decode entry point is used by the slice path
            # (save-time evaluation already used decode_block, so compare
            # against the post-save count).
            self.assertEqual(len(codec.block_decode_calls), block_calls_at_save)
            decoded_ids = {call[0] for call in codec.slice_decode_calls}
            self.assertEqual(decoded_ids, set(touched))
            self.assertEqual(len(codec.slice_decode_calls), 3)

            # Untouched block keeps no lease reference while the slice is live.
            audit = pool.audit()["references"]
            self.assertEqual(audit[all_ids[3]]["leases"], 0)
            for block_id in touched:
                self.assertEqual(audit[block_id]["leases"], 1)

        # After exit every lease reference is gone and saved blocks remain.
        audit = pool.audit()["references"]
        for block_id in all_ids:
            self.assertEqual(audit[block_id]["leases"], 0)
        expected_bytes = sum(block.physical_bytes for block in saved.encoded.blocks)
        self.assertEqual(pool.metrics.current_bytes, expected_bytes)

    def test_untouched_block_in_single_block_slice_is_never_touched(self):
        codec = SpyCodec(CodecConfig(block_size=3, codebook_size=2))
        pool = self.make_pool(codec)
        saved, _ = self.save_range(pool, values=list(range(9)), shape=(3, 3))  # 3 blocks
        ids = [b.content_id for b in saved.encoded.blocks]
        with pool.lease_slice(saved.activation_id, slice(3, 6)) as lease:
            self.assertEqual(list(lease.block_ids), [ids[1]])
            self.assertEqual(lease.values, [3.0, 4.0, 5.0])
        self.assertEqual({call[0] for call in codec.slice_decode_calls}, {ids[1]})
        # The span decoded inside the sole block is exactly its full span here.
        self.assertEqual(codec.slice_decode_calls, [(ids[1], 0, 3)])

    def test_touched_bytes_report_matches_selected_logical_bytes(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool)
        with pool.lease_slice(saved.activation_id, slice(2, 8)) as lease:
            self.assertEqual(lease.touched_bytes, 6 * 8)
            self.assertEqual(lease.logical_bytes, lease.touched_bytes)
            self.assertEqual(lease.requested_bytes, lease.touched_bytes)
            report = lease.report()
            self.assertEqual(report["touched_bytes"], 48)
            self.assertEqual(report["selected_count"], 6)
            # The physical accounting covers exactly the intersecting blocks.
            expected_physical = sum(
                block.physical_bytes
                for block in saved.encoded.blocks
                if block.content_id in set(lease.block_ids)
            )
            self.assertEqual(lease.decoded_block_bytes, expected_physical)
            self.assertEqual(lease.physical_bytes, expected_physical)
            self.assertEqual(report["decoded_block_bytes"], expected_physical)
            # Every block here is lossless (strict budget, 3 distinct values).
            self.assertTrue(
                all(
                    block.mode == "lossless"
                    for block in saved.encoded.blocks
                    if block.content_id in set(lease.block_ids)
                )
            )
            self.assertEqual(lease.decoded_payload_bytes, 6 * 8)
        self.assertEqual(pool.metrics.slice_touched_bytes, 48)
        self.assertEqual(pool.metrics.slice_decoded_block_bytes, expected_physical)

    def test_strided_slice_decodes_minimal_spans_within_blocks(self):
        codec = SpyCodec(CodecConfig(block_size=4, codebook_size=2))
        pool = self.make_pool(codec)
        saved, _ = self.save_range(pool, values=list(range(16)), shape=(4, 4))
        # step 2 selects ordinals 0,2,4,...,14; blocks are [0,4),[4,8),...
        with pool.lease_slice(saved.activation_id, slice(0, 16, 2)) as lease:
            self.assertEqual(lease.values, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
            self.assertEqual(lease.selected_count, 8)
            # Every block intersects, so all four are decoded; each call only
            # covers the minimal enclosing local span of its selected indices.
            self.assertEqual(len(codec.slice_decode_calls), 4)
            for content_id, start, stop in codec.slice_decode_calls:
                self.assertEqual((start, stop), (0, 3))

    # ------------------------------------------------------------------
    # Reference ownership: active partial leases protect their blocks
    # ------------------------------------------------------------------

    def test_release_while_partial_lease_active_keeps_pinned_blocks(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool, values=list(range(9)), shape=(3, 3))  # 3 blocks of 3
        ids = [block.content_id for block in saved.encoded.blocks]
        pinned_ids: list[str] = []
        with pool.lease_slice(saved.activation_id, slice(3, 6)) as lease:
            pinned_ids = list(lease.block_ids)
            self.assertEqual(pinned_ids, [ids[1]])
            pinned_record = pool._blocks[ids[1]]
            pinned_physical = pinned_record.block.physical_bytes

            # Release the saved reference while the partial lease is live.
            self.assertTrue(pool.release(saved.activation_id))

            # The pinned block survives, now owned solely by the lease.
            self.assertIn(ids[1], pool._blocks)
            record = pool._blocks[ids[1]]
            self.assertEqual(record.saved_refs, 0)
            self.assertEqual(record.lease_refs, 1)
            self.assertEqual(pool.metrics.current_bytes, pinned_physical)

            # Non-intersecting blocks lose their last saved ref and are reclaimed.
            self.assertNotIn(ids[0], pool._blocks)
            self.assertNotIn(ids[2], pool._blocks)
            self.assertEqual(pool.metrics.blocks_reclaimed, 2)

        # Lease exit drops the last reference and reclaims the pinned block.
        self.assertNotIn(ids[1], pool._blocks)
        self.assertEqual(pool.metrics.current_bytes, 0)
        self.assertEqual(pool.metrics.blocks_reclaimed, 3)
        # Release is idempotent even after the lease drained everything.
        self.assertFalse(pool.release(saved.activation_id))

    def test_partial_lease_does_not_disturb_other_activations_blocks(self):
        pool = self.make_pool()
        first, _ = self.save_range(pool, values=list(range(6)), shape=(2, 3), name="first")
        second = pool.save(Tensor.from_values([10.0, 20.0, 30.0], (3,)), "second")
        first_ids = {b.content_id for b in first.encoded.blocks}
        second_ids = {b.content_id for b in second.encoded.blocks}
        with pool.lease_slice(first.activation_id, slice(0, 3)) as lease:
            self.assertEqual(lease.values, [0.0, 1.0, 2.0])
            self.assertEqual(len(lease.block_ids), 1)
            self.assertIn(lease.block_ids[0], first_ids)
        # The second activation's blocks are untouched and fully referenced.
        audit = pool.audit()["references"]
        for block_id in second_ids:
            self.assertEqual(audit[block_id]["saved"], 1)
            self.assertEqual(audit[block_id]["leases"], 0)
        # The first activation's second block still has its saved reference.
        for block_id in first_ids - set(lease.block_ids):
            self.assertEqual(audit[block_id]["saved"], 1)
            self.assertEqual(audit[block_id]["leases"], 0)
        with pool.lease(second.activation_id) as decoded:
            self.assertEqual(decoded.values, [10.0, 20.0, 30.0])

    # ------------------------------------------------------------------
    # Whole-tensor lease compatibility and exception semantics
    # ------------------------------------------------------------------

    def test_whole_tensor_lease_results_and_metrics_unchanged(self):
        pool = self.make_pool()
        saved, tensor = self.save_range(pool)
        before = pool.metrics.decode_count
        with pool.lease(saved.activation_id) as decoded:
            self.assertNotIsInstance(type(decoded), SliceLease)
            self.assertIsInstance(decoded, Tensor)
            self.assertEqual(decoded.values, tensor.values)
            self.assertEqual(decoded.layout.shape, tensor.layout.shape)
        self.assertEqual(pool.metrics.decode_count - before, 1)
        self.assertEqual(pool.metrics.slice_leases, 0)

    def test_slice_lease_rejects_released_and_unknown_activations(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool)
        pool.release(saved.activation_id)
        with self.assertRaises(LeaseError):
            with pool.lease_slice(saved.activation_id, slice(0, 3)):
                pass
        with self.assertRaises(LeaseError):
            with pool.lease(saved.activation_id):
                pass
        with self.assertRaises(PoolStateError):
            pool.lease_slice("does-not-exist", slice(0, 1)).__enter__()
        with self.assertRaises(PoolStateError):
            pool.lease("does-not-exist").__enter__()

    def test_slice_spec_validation_errors(self):
        pool = self.make_pool()
        saved, _ = self.save_range(pool, values=list(range(6)), shape=(2, 3))
        with self.assertRaises(LayoutError):
            pool.lease_slice(saved.activation_id, (slice(None), slice(None), slice(None))).__enter__()
        with self.assertRaises(LayoutError):
            pool.lease_slice(saved.activation_id, (5, slice(None))).__enter__()
        with self.assertRaises(LayoutError):
            pool.lease_slice(saved.activation_id, object()).__enter__()
        with self.assertRaises(LayoutError):
            pool.lease_slice(saved.activation_id, slice(5, 5)).__enter__()

    def test_fault_during_slice_decode_releases_pins(self):
        pool = self.make_pool()
        pool.fault_hook = lambda point: (_ for _ in ()).throw(RuntimeError("stop")) if point == "before-decode" else None
        saved, _ = self.save_range(pool)
        with self.assertRaises(RuntimeError):
            with pool.lease_slice(saved.activation_id, slice(0, 3)):
                pass
        audit = pool.audit()["references"]
        for block_id in (b.content_id for b in saved.encoded.blocks):
            self.assertEqual(audit[block_id]["leases"], 0)

    # ------------------------------------------------------------------
    # Result usability and persistence
    # ------------------------------------------------------------------

    def test_slice_lease_tensor_is_usable_after_context_exit(self):
        pool = self.make_pool(BlockCodec(CodecConfig(block_size=2, codebook_size=2)))
        saved = pool.save(
            Tensor.from_values([0.2, -0.3, 0.5, 0.9, -0.7, 0.4], (2, 3)), "m0"
        )
        with pool.lease_slice(saved.activation_id, (slice(0, 2), slice(0, 2))) as lease:
            cloned = lease.clone_contiguous("slice-clone")
            self.assertEqual(cloned.values, lease.values)
            report = lease.report()
        # The cloned tensor owns its values; the lease object is still readable.
        self.assertEqual(cloned.layout.shape, (2, 2))
        self.assertEqual(report["touched_bytes"], 4 * 8)

    def test_slice_lease_survives_snapshot_round_trip(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from cadencepool.reclaim import SnapshotCodec

        pool = self.make_pool()
        saved, _ = self.save_range(pool)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pool.json"
            SnapshotCodec.dump(pool, path)
            restored = SnapshotCodec.load(path)
            with restored.lease_slice(saved.activation_id, slice(2, 8)) as lease:
                self.assertEqual(lease.values, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
                self.assertEqual(lease.decode_count, 3)
                self.assertEqual(lease.touched_bytes, 48)
            raw = json.loads(path.read_text())
            self.assertEqual(raw["version"], 2)


if __name__ == "__main__":
    unittest.main()
