"""Acceptance tests for the A02 fan-out / scatter-merge contract.

These tests exercise the full requirement:

* one forward hands the same explicit view to two different successors;
* each successor's real contribution is scattered through the view layout
  into the base tensor's physical coordinates;
* a single successor's repeated delivery is counted once;
* same successor identity with changed layout or gradient content conflicts;
* cancelling one successor keeps the other contribution and the shared
  activation usable;
* after snapshot close + reopen, every physical position reports the valid
  successors that contributed to it;
* mixed quantized / lossless (fidelity) views still agree with an
  independent straight-line reference.
"""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.errors import ConflictError, LeaseError
from cadencepool.fanout import (
    FanoutCoordinator,
    FanoutMerge,
    run_fanout_scenario,
)
from cadencepool.reclaim import ActivationPool, SnapshotCodec
from cadencepool.reference import compare_values, reference_linear_relu_sum
from cadencepool.tensor import Tensor
from cadencepool.training import Linear


def strict_pool() -> ActivationPool:
    return ActivationPool(
        BlockCodec(CodecConfig(block_size=2, codebook_size=2)),
        BudgetPolicy(0.0, 0.0, 0.0, True),
    )


def transpose_fixture() -> tuple[Tensor, Tensor]:
    base = Tensor.from_values([0.2, -0.3, 0.5, 0.9, -0.7, 0.4], (2, 3), "base")
    return base, base.transpose(0, 1, "base.transpose")


def successor_layers() -> dict[str, Linear]:
    return {
        "successor-a": Linear(
            Tensor.from_values([0.7, -0.2, 0.4, 0.3], (2, 2), "weight-a"),
            Tensor.from_values([0.05, -0.15], (2,), "bias-a"),
        ),
        "successor-b": Linear(
            Tensor.from_values([0.2, 0.6, -0.4, 0.1], (2, 2), "weight-b"),
            Tensor.from_values([0.10, -0.05], (2,), "bias-b"),
        ),
    }


def scatter_expected(view: Tensor, gradients: dict[str, Tensor]) -> list[float]:
    indices = list(view.layout.logical_storage_indices())
    size = len(view.storage.values)
    merged = [0.0] * size
    for gradient in gradients.values():
        for value, index in zip(gradient.values, indices):
            merged[index] += value
    return merged


class LayoutScatterLedgerTests(unittest.TestCase):
    def test_two_successors_scatter_through_transpose_into_base_positions(self):
        base, view = transpose_fixture()
        merge = FanoutMerge(view, base)
        # Logical order of the (3, 2) transpose maps to physical indices
        # [0, 3, 1, 4, 2, 5].
        contribution = Tensor.from_values([10, 20, 30, 40, 50, 60], (3, 2), "grad")
        receipt = merge.deliver("successor-a", contribution)
        self.assertTrue(receipt.applied)
        self.assertFalse(receipt.duplicate)
        self.assertEqual(receipt.positions, (0, 3, 1, 4, 2, 5))
        # phys0<-10, phys3<-20, phys1<-30, phys4<-40, phys2<-50, phys5<-60
        self.assertEqual(list(merge.accumulator), [10, 30, 50, 20, 40, 60])
        # Reading the merged vector back through the BASE layout gives the
        # base's logical row-major order.
        self.assertEqual(merge.merged_tensor().values, [10, 30, 50, 20, 40, 60])
        for physical_index in range(6):
            self.assertEqual(merge.provenance_at(physical_index), ("successor-a",))

    def test_two_successors_accumulate_and_both_are_provenance_sources(self):
        base, view = transpose_fixture()
        merge = FanoutMerge(view, base)
        first = Tensor.from_values([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2))
        second = Tensor.from_values([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], (3, 2))
        merge.deliver("successor-a", first)
        merge.deliver("successor-b", second)
        expected = scatter_expected(view, {"a": first, "b": second})
        self.assertEqual(list(merge.accumulator), expected)
        for physical_index in range(6):
            self.assertEqual(
                merge.provenance_at(physical_index), ("successor-a", "successor-b")
            )
        self.assertEqual(
            merge.successor_positions(),
            {"successor-a": (0, 1, 2, 3, 4, 5), "successor-b": (0, 1, 2, 3, 4, 5)},
        )

    def test_repeated_delivery_from_one_successor_is_counted_once(self):
        base, view = transpose_fixture()
        merge = FanoutMerge(view, base)
        gradient = Tensor.from_values([1.1, 0.2, -0.3, 0.4, 0.5, -0.6], (3, 2))
        first = merge.deliver("successor-a", gradient)
        second = merge.deliver("successor-a", gradient)
        third = merge.deliver("successor-a", gradient)
        self.assertTrue(first.applied)
        self.assertFalse(second.applied)
        self.assertTrue(second.duplicate)
        self.assertTrue(third.duplicate)
        self.assertEqual(merge.duplicate_count, 2)
        self.assertEqual(len(merge), 1)
        expected = scatter_expected(view, {"a": gradient})
        self.assertEqual(list(merge.accumulator), expected)
        self.assertEqual(merge.active_successor_ids, ("successor-a",))

    def test_same_identity_changed_gradient_content_conflicts(self):
        base, view = transpose_fixture()
        merge = FanoutMerge(view, base)
        merge.deliver("successor-a", Tensor.from_values([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2)))
        before = list(merge.accumulator)
        with self.assertRaises(ConflictError):
            merge.deliver(
                "successor-a",
                Tensor.from_values([1.0, 2.0, 3.0, 4.0, 5.0, 99.0], (3, 2)),
            )
        # The rejected submission must not partially mutate the ledger.
        self.assertEqual(list(merge.accumulator), before)
        self.assertEqual(merge.active_successor_ids, ("successor-a",))

    def test_same_identity_changed_layout_conflicts(self):
        base, view = transpose_fixture()
        merge = FanoutMerge(view, base)
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        merge.deliver("successor-a", Tensor.from_values(values, (3, 2)))
        # Same content, different explicit layout (rank/shape change).
        changed_layout = Tensor.from_values(values, (2, 3))
        self.assertNotEqual(
            Tensor.from_values(values, (3, 2)).layout.identity(),
            changed_layout.layout.identity(),
        )
        with self.assertRaises(ConflictError):
            merge.deliver("successor-a", changed_layout)
        self.assertEqual(len(merge), 1)

    def test_cancel_withdraws_exactly_one_successor(self):
        base, view = transpose_fixture()
        merge = FanoutMerge(view, base)
        grad_a = Tensor.from_values([1.1, 0.1, 0.0, 0.0, 1.1, 0.1], (3, 2))
        grad_b = Tensor.from_values([0.2, 0.6, 0.0, 0.0, 0.2, 0.6], (3, 2))
        merge.deliver("successor-a", grad_a)
        merge.deliver("successor-b", grad_b)
        self.assertTrue(merge.cancel("successor-a"))
        self.assertFalse(merge.cancel("successor-a"))
        self.assertEqual(merge.active_successor_ids, ("successor-b",))
        self.assertIn("successor-a", merge.cancelled_successor_ids)
        expected_b = scatter_expected(view, {"b": grad_b})
        self.assertEqual(list(merge.accumulator), expected_b)
        self.assertEqual(list(merge.accumulator), list(merge.scattered_contribution("successor-b")))
        for physical_index in range(6):
            self.assertEqual(merge.provenance_at(physical_index), ("successor-b",))

    def test_plain_list_delivery_follows_view_order_and_dedups(self):
        base, view = transpose_fixture()
        merge = FanoutMerge(view, base)
        payload = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        r1 = merge.deliver("succ", payload)
        r2 = merge.deliver("succ", list(payload))
        self.assertTrue(r1.applied)
        self.assertTrue(r2.duplicate)
        # logical order payload maps via [0,3,1,4,2,5].
        self.assertEqual(list(merge.accumulator), [0.0, 2.0, 4.0, 1.0, 3.0, 5.0])

    def test_constructor_tolerates_base_first_argument_order(self):
        base, view = transpose_fixture()
        # Natural "merge(base, view)" ordering must resolve the transpose
        # as the scatter layout rather than the contiguous base.
        merge = FanoutMerge(base, view)
        self.assertEqual(merge.layout.identity(), view.layout.identity())
        merge.deliver("successor-a", Tensor.from_values([10, 20, 30, 40, 50, 60], (3, 2)))
        self.assertEqual(list(merge.accumulator), [10, 30, 50, 20, 40, 60])

        coord = FanoutCoordinator(view, base, pool=None, save_shared_view=False)
        self.assertEqual(coord.view.layout.identity(), view.layout.identity())
        self.assertEqual(coord.base.layout.identity(), base.layout.identity())


class PoolAndCoordinatorTests(unittest.TestCase):
    def test_coordinator_runs_two_real_successors_on_pool_view(self):
        pool = strict_pool()
        base, view = transpose_fixture()
        coordinator = FanoutCoordinator(base, view, pool=pool, microbatch="fanout")
        layers = successor_layers()
        with coordinator.decoded_shared_view() as decoded:
            self.assertEqual(decoded.layout.shape, (3, 2))
            runs = {
                sid: coordinator.run_successor(sid, layer, view=decoded)
                for sid, layer in layers.items()
            }
        for sid, run in runs.items():
            self.assertEqual(run.gradient.layout.shape, (3, 2))
            self.assertTrue(run.receipt.applied)
        merged = coordinator.merge.merge()
        self.assertEqual(merged.successor_ids, ("successor-a", "successor-b"))
        self.assertEqual(len(merged.provenance), 6)
        self.assertGreater(pool.metrics.decode_count, 0)

    def test_cancel_one_successor_keeps_other_contribution_and_shared_activation(self):
        pool = strict_pool()
        base, view = transpose_fixture()
        coordinator = FanoutCoordinator(base, view, pool=pool, microbatch="fanout-shared")
        layers = successor_layers()
        with coordinator.decoded_shared_view() as decoded:
            coordinator.run_successor("successor-a", layers["successor-a"], view=decoded)
            coordinator.run_successor("successor-b", layers["successor-b"], view=decoded)

        self.assertTrue(coordinator.cancel_successor("successor-a"))
        self.assertEqual(coordinator.merge.active_successor_ids, ("successor-b",))
        # The shared activation is still leased and decodes to the view.
        with pool.lease(coordinator.shared_activation_id) as still_alive:
            self.assertEqual(still_alive.layout.shape, view.layout.shape)
            self.assertEqual(still_alive.values, view.values)
        audit = pool.audit()
        self.assertGreater(audit["stored_blocks"], 0)
        self.assertIn(coordinator.merge.merge_id, audit["fanouts"])

    def test_cancel_microbatch_isolates_one_successor_when_blocks_are_shared(self):
        pool = strict_pool()
        _, view = transpose_fixture()
        first = pool.save(view, "successor-a")
        second = pool.save(view, "successor-b")
        # Same view encoding -> content-addressed blocks are reused.
        self.assertGreaterEqual(pool.metrics.blocks_reused, 1)
        self.assertEqual(pool.cancel_microbatch("successor-a"), 1)
        with self.assertRaises(LeaseError):
            with pool.lease(first.activation_id):
                pass
        with pool.lease(second.activation_id) as decoded:
            self.assertEqual(decoded.values, view.values)
        self.assertGreater(pool.audit()["stored_blocks"], 0)

    def test_pool_create_fanout_and_provenance_query(self):
        pool = strict_pool()
        base, view = transpose_fixture()
        merge = pool.create_fanout(view, base, merge_id="custom-merge")
        merge.deliver("s1", Tensor.from_values([1, 2, 3, 4, 5, 6], (3, 2)))
        self.assertIs(pool.get_fanout("custom-merge"), merge)
        self.assertEqual(pool.fanout_provenance("custom-merge", 0), ("s1",))
        self.assertIn("custom-merge", pool.fanout_report())


class SnapshotReopenProvenanceTests(unittest.TestCase):
    def _build_populated_pool(self, *, cancel_a: bool = False):
        pool = strict_pool()
        base, view = transpose_fixture()
        coordinator = FanoutCoordinator(base, view, pool=pool, microbatch="fanout-shared")
        layers = successor_layers()
        with coordinator.decoded_shared_view() as decoded:
            coordinator.run_successor("successor-a", layers["successor-a"], view=decoded)
            coordinator.run_successor("successor-b", layers["successor-b"], view=decoded)
        if cancel_a:
            coordinator.cancel_successor("successor-a")
        return pool, coordinator

    def test_provenance_survives_close_and_reopen(self):
        pool, coordinator = self._build_populated_pool()
        merge_id = coordinator.merge.merge_id
        expected_sources = coordinator.merge.physical_sources()
        expected_values = list(coordinator.merge.accumulator)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fanout-pool.json"
            SnapshotCodec.dump(pool, path)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["format"], "cadencepool-snapshot")
            self.assertEqual(raw["version"], 2)
            self.assertEqual(len(raw["fanouts"]), 1)

            reopened = SnapshotCodec.load(path)
        restored = reopened.get_fanout(merge_id)
        self.assertEqual(restored.physical_sources(), expected_sources)
        self.assertEqual(list(restored.accumulator), expected_values)
        for physical_index in range(6):
            self.assertEqual(
                reopened.fanout_provenance(merge_id, physical_index),
                ("successor-a", "successor-b"),
            )
        with reopened.lease(coordinator.shared_activation_id) as decoded:
            self.assertEqual(decoded.layout.shape, (3, 2))
            self.assertEqual(len(decoded.values), 6)

    def test_reopen_after_cancel_reports_only_valid_successors(self):
        pool, coordinator = self._build_populated_pool(cancel_a=True)
        merge_id = coordinator.merge.merge_id
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fanout-cancelled.json"
            SnapshotCodec.dump(pool, path)
            reopened = SnapshotCodec.load(path)
        restored = reopened.get_fanout(merge_id)
        self.assertEqual(restored.active_successor_ids, ("successor-b",))
        self.assertIn("successor-a", restored.cancelled_successor_ids)
        for physical_index in range(6):
            self.assertEqual(restored.provenance_at(physical_index), ("successor-b",))

    def test_standalone_merge_json_round_trip(self):
        base, view = transpose_fixture()
        merge = FanoutMerge(view, base)
        merge.deliver("s1", Tensor.from_values([1, 2, 3, 4, 5, 6], (3, 2)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "merge.json"
            merge.dump(path)
            back = FanoutMerge.load(path)
        self.assertEqual(back.merge_id, merge.merge_id)
        self.assertEqual(back.accumulator, merge.accumulator)
        self.assertEqual(back.provenance_map(), merge.provenance_map())
        self.assertEqual(back.active_successor_ids, ("s1",))


class IndependentReferenceTests(unittest.TestCase):
    def test_full_scenario_report_satisfies_contract(self):
        with TemporaryDirectory() as directory:
            report = run_fanout_scenario(Path(directory) / "scenario.json")
        self.assertEqual(report["codec_modes"]["block_modes"], ["lossless", "quantized"])
        self.assertEqual(report["codec_modes"]["quantized_blocks"], 1)
        self.assertEqual(report["codec_modes"]["lossless_blocks"], 1)

        self.assertTrue(report["duplicate_delivery"]["duplicate_flag"])
        self.assertTrue(report["duplicate_delivery"]["merged_unchanged"])
        self.assertTrue(report["identity_conflict"]["raised"])
        self.assertEqual(report["identity_conflict"]["error_type"], "ConflictError")

        reopen = report["snapshot_reopen"]
        self.assertTrue(reopen["provenance_matches_before_close"])
        self.assertTrue(reopen["shared_activation_lease_ok"])
        self.assertTrue(
            all(sources == ["successor-a", "successor-b"]
                for sources in reopen["provenance"].values())
        )

        cancel = report["cancel_one_successor"]
        self.assertTrue(cancel["cancelled"])
        self.assertTrue(cancel["matches_remaining_successor_b"])
        self.assertTrue(cancel["shared_activation_lease_after_cancel_ok"])
        self.assertEqual(
            cancel["remaining_provenance"]["0"], ["successor-b"]
        )

        ref_check = report["independent_reference"]
        self.assertLess(ref_check["vs_reference_on_decoded_view"]["max_absolute"], 1e-12)
        self.assertLess(ref_check["vs_reference_on_original_view"]["max_absolute"], 1e-12)

    def test_mixed_quantized_and_lossless_blocks_match_independent_reference(self):
        # The demo mixed tensor deterministically produces one accepted
        # quantized block and one lossless-fallback block.
        mixed = Tensor.from_values(
            [0.0, 0.0, 0.0, 8.0, 0.0, 0.1, 0.2, 0.3], (2, 4), "mixed"
        )
        pool = ActivationPool(
            BlockCodec(CodecConfig(block_size=4, codebook_size=3, outlier_sigma=2.0)),
            BudgetPolicy(0.10, 0.45, 0.16, preserve_sign=True),
        )
        coordinator = FanoutCoordinator(mixed, mixed, pool=pool, microbatch="mixed-fanout")
        modes = [item.block.mode for item in coordinator.shared_saved.decisions]
        self.assertEqual(modes, ["quantized", "lossless"])

        layers = {
            "m-a": Linear(
                Tensor.from_values([0.7, -0.2, 0.4, 0.3, 0.1, 0.2, -0.3, 0.4], (2, 4)),
                Tensor.from_values([0.05, -0.15], (2,)),
            ),
            "m-b": Linear(
                Tensor.from_values([0.2, 0.6, -0.4, 0.1, 0.3, -0.1, 0.2, 0.5], (2, 4)),
                Tensor.from_values([0.10, -0.05], (2,)),
            ),
        }
        with coordinator.decoded_shared_view() as decoded:
            decoded_values = list(decoded.values)
            for sid, layer in layers.items():
                coordinator.run_successor(sid, layer, view=decoded)

        # Independent reference from the same decoded values.
        decoded_tensor = Tensor.from_values(decoded_values, (2, 4), "decoded")
        expected = [0.0] * 8
        for layer in layers.values():
            reference = reference_linear_relu_sum(decoded_tensor, layer)
            for value, index in zip(reference.grad_input.values, range(8)):
                expected[index] += value
        report = compare_values(list(coordinator.merge.accumulator), expected)
        self.assertLess(report.max_absolute, 1e-12)

        # The pool reconstruction is exact for this fixture, so the pipeline
        # also agrees with the reference computed on the original tensor.
        expected_original = [0.0] * 8
        for layer in layers.values():
            reference = reference_linear_relu_sum(mixed, layer)
            for value, index in zip(reference.grad_input.values, range(8)):
                expected_original[index] += value
        original_report = compare_values(list(coordinator.merge.accumulator), expected_original)
        self.assertLess(original_report.max_absolute, 1e-12)

    def test_quantized_view_and_fidelity_view_merged_together_match_reference(self):
        base, view = transpose_fixture()
        # Loose policy -> real (lossy) quantization of the shared view.
        quant_pool = ActivationPool(
            BlockCodec(CodecConfig(block_size=4, codebook_size=3, outlier_sigma=2.0)),
            BudgetPolicy(10.0, 10.0, 10.0),
        )
        quant_saved = quant_pool.save(view, "quantized-view")
        self.assertEqual(
            [item.block.mode for item in quant_saved.decisions], ["quantized", "quantized"]
        )
        with quant_pool.lease(quant_saved.activation_id) as quantized:
            quant_values = list(quantized.values)
        self.assertNotEqual(quant_values, view.values)  # genuine quantization error

        # Strict policy -> bit-exact fidelity reconstruction.
        fidelity_pool = strict_pool()
        fidelity_saved = fidelity_pool.save(view, "fidelity-view")
        with fidelity_pool.lease(fidelity_saved.activation_id) as fidelity:
            fidelity_values = list(fidelity.values)
        self.assertEqual(fidelity_values, view.values)

        quant_source = Tensor.from_values(quant_values, (3, 2), "quantized-source")
        fidelity_source = Tensor.from_values(fidelity_values, (3, 2), "fidelity-source")
        layers = successor_layers()

        coordinator = FanoutCoordinator(base, view, pool=None, save_shared_view=False)
        coordinator.run_successor("quantized-successor", layers["successor-a"], view=quant_source)
        coordinator.run_successor("fidelity-successor", layers["successor-b"], view=fidelity_source)

        indices = list(view.layout.logical_storage_indices())
        expected = [0.0] * len(base.storage.values)
        ref_q = reference_linear_relu_sum(quant_source, layers["successor-a"]).grad_input.values
        ref_f = reference_linear_relu_sum(fidelity_source, layers["successor-b"]).grad_input.values
        for values in (ref_q, ref_f):
            for value, index in zip(values, indices):
                expected[index] += value

        report = compare_values(list(coordinator.merge.accumulator), expected)
        self.assertLess(report.max_absolute, 1e-12)
        self.assertEqual(
            coordinator.merge.provenance_at(0),
            ("fidelity-successor", "quantized-successor"),
        )


class ApiSurfaceAndCliTests(unittest.TestCase):
    def test_alias_import_paths_share_implementation(self):
        from cadencepool.fanout.merge import FanoutMerge as FromFanoutMerge
        from cadencepool.fanout.registry import FanoutRegistry
        from cadencepool.fanout.session import FanoutSession
        from cadencepool.merge import FanoutMerge as FromTopMerge
        from cadencepool.successor import FanoutCoordinator as FromSuccessor
        from cadencepool.scatter import scatter_contribution
        from cadencepool.fanout_merge import FanoutMerge as FromFanoutMergeModule
        from cadencepool.training.fanout import FanoutMerge as FromTrainingFanout
        from cadencepool.errors import (
            DeliveryConflictError,
            FanoutConflictError,
            IdentityConflictError,
        )

        self.assertIs(FromFanoutMerge, FromTopMerge)
        self.assertIs(FromFanoutMerge, FromFanoutMergeModule)
        self.assertIs(FromFanoutMerge, FromTrainingFanout)
        self.assertTrue(issubclass(FanoutConflictError, ConflictError))
        self.assertTrue(issubclass(DeliveryConflictError, ConflictError))
        self.assertTrue(issubclass(IdentityConflictError, ConflictError))
        self.assertIsNotNone(FanoutRegistry)
        self.assertIs(FanoutSession, FanoutCoordinator)
        self.assertIsNotNone(FromSuccessor)
        self.assertIsNotNone(scatter_contribution)

    def test_cli_fanout_command_emits_json_report(self):
        from cadencepool.cli import main

        with TemporaryDirectory() as directory:
            snapshot = str(Path(directory) / "cli.json")
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                exit_code = main(["fanout", snapshot])
            self.assertEqual(exit_code, 0)
            report = json.loads(buffer.getvalue())
            self.assertTrue(report["snapshot_reopen"]["provenance_matches_before_close"])
            self.assertTrue(Path(snapshot).exists())


if __name__ == "__main__":
    unittest.main()
