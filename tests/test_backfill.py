import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.errors import SnapshotError
from cadencepool.reclaim import (
    ActivationPool,
    BackfillResult,
    SnapshotBackfiller,
    SnapshotCodec,
)
from cadencepool.reclaim.backfill import CORRUPTED, MIGRATED, UNPROCESSED
from cadencepool.tensor import Tensor


def make_v1(path: Path, values, shape, block_size=2, codebook_size=3) -> ActivationPool:
    pool = ActivationPool(
        BlockCodec(CodecConfig(block_size=block_size, codebook_size=codebook_size)),
        BudgetPolicy(max_absolute=0.02, version="budget-v1"),
    )
    pool.save(Tensor.from_values(values, shape, "legacy"), "legacy-batch")
    SnapshotCodec.dump_v1(pool, path)
    return pool


def digits(path: Path, block_index: int = 0, field: str = "codes") -> str:
    return json.loads(path.read_text())["activations"][0]["tensor"]["blocks"][block_index][field]


def raise_at(point: str) -> None:
    raise RuntimeError(f"interrupted at {point}")


class SnapshotBackfillTests(unittest.TestCase):
    def test_v2_is_readable_and_preserves_decoded_values(self):
        values = [0.0, 0.1, 0.2, 0.3, 9.0, -1.0]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            destination = Path(directory) / "v2.json"
            make_v1(source, values, (2, 3), block_size=2)
            result = SnapshotBackfiller(source, destination).run()
            self.assertEqual(result.counts()[MIGRATED], 3)
            self.assertEqual(result.counts()[CORRUPTED], 0)
            self.assertEqual(result.counts()[UNPROCESSED], 0)

            restored = SnapshotCodec.load(destination)
            self.assertEqual(restored.policy.version, "budget-v1-import")
            (activation_id,) = restored.active_activation_ids()
            with restored.lease(activation_id) as decoded:
                self.assertEqual(decoded.values, values)

            # The ordinary v1 loader remains the reference for decoded values.
            legacy = SnapshotCodec.load(source)
            (legacy_id,) = legacy.active_activation_ids()
            with legacy.lease(legacy_id) as decoded_v1:
                self.assertEqual(decoded_v1.values, values)

    def test_every_block_gets_a_certificate_and_decision(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            destination = Path(directory) / "v2.json"
            make_v1(source, [1.0, 2.0, 3.0, 4.0], (2, 2), block_size=2)
            SnapshotBackfiller(source, destination).run()
            document = json.loads(destination.read_text())
            self.assertEqual(document["version"], 2)
            decisions = document["activations"][0]["decisions"]
            self.assertEqual(len(decisions), 2)
            for decision in decisions:
                self.assertIn("certificate", decision)
                self.assertIn("decision", decision)
                self.assertEqual(decision["policy_version"], "budget-v1-import")
            # Payload blocks are copied verbatim, only a certificate is added.
            self.assertEqual(
                document["activations"][0]["encoded"],
                json.loads(source.read_text())["activations"][0]["tensor"],
            )

    def test_input_file_is_not_modified(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            destination = Path(directory) / "v2.json"
            make_v1(source, [0.0, 0.1, 0.2, 0.3], (4,), block_size=2)
            before = source.read_bytes()
            before_mtime = source.stat().st_mtime_ns
            SnapshotBackfiller(source, destination).run()
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(source.stat().st_mtime_ns, before_mtime)

    def test_resume_continues_from_verified_progress_without_republishing(self):
        values = [0.0, 0.1, 0.2, 0.3, 4.0, 5.0]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            destination = Path(directory) / "v2.json"
            journal = Path(directory) / "v2.json.journal"
            make_v1(source, values, (2, 3), block_size=2)

            first = SnapshotBackfiller(source, destination, journal_path=journal)
            first.fault_hook = lambda point: raise_at(point) if point == "before-publish" else None
            with self.assertRaises(RuntimeError):
                first.run()
            self.assertFalse(destination.exists())

            # Only the blocks vouched for by the journal are replayed.
            journal_entries = json.loads(journal.read_text())["entries"]
            self.assertEqual(len(journal_entries), 3)

            second = SnapshotBackfiller(source, destination, journal_path=journal)
            result = second.run()
            self.assertTrue(result.published)
            self.assertFalse(result.already_completed)
            self.assertEqual(result.certificates_computed, 0)
            self.assertEqual(result.counts()[MIGRATED], 3)

            third = SnapshotBackfiller(source, destination, journal_path=journal)
            result = third.run()
            self.assertFalse(result.published)
            self.assertTrue(result.already_completed)
            self.assertEqual(result.certificates_computed, 0)

    def test_resume_after_partial_block_progress_does_not_repeat_work(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            destination = Path(directory) / "v2.json"
            journal = Path(directory) / "journal.json"
            make_v1(source, [1.0, 2.0, 3.0, 4.0], (2, 2), block_size=2)

            completed = 0

            def stop_after_two(point: str) -> None:
                nonlocal completed
                if point == "after-block-migrated":
                    completed += 1
                    if completed == 2:
                        raise RuntimeError("interrupted mid-block-progress")

            first = SnapshotBackfiller(source, destination, journal_path=journal)
            first.fault_hook = stop_after_two
            with self.assertRaises(RuntimeError):
                first.run()
            self.assertFalse(destination.exists())

            resumed = SnapshotBackfiller(source, destination, journal_path=journal)
            result = resumed.run()
            self.assertEqual(result.certificates_computed, 0)
            self.assertEqual(result.counts()[MIGRATED], 2)
            self.assertTrue(result.published)

    def test_corrupted_block_is_reported_and_not_published(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            destination = Path(directory) / "v2.json"
            make_v1(source, [1.0, 2.0, 3.0, 4.0], (2, 2), block_size=2)
            raw = json.loads(source.read_text())
            raw["activations"][0]["tensor"]["blocks"][0]["checksum"] = "0" * 64
            source.write_text(json.dumps(raw, sort_keys=True))

            result = SnapshotBackfiller(source, destination).run()
            self.assertFalse(destination.exists())
            self.assertEqual(result.counts()[CORRUPTED], 1)
            self.assertEqual(result.counts()[UNPROCESSED], 1)
            self.assertEqual(result.counts()[MIGRATED], 0)
            statuses = {block.block_index: block.status for block in result.blocks}
            self.assertEqual(statuses, {0: CORRUPTED, 1: UNPROCESSED})

    def test_report_separates_migrated_corrupted_and_unprocessed(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            destination = Path(directory) / "v2.json"
            report = Path(directory) / "report.json"
            values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            make_v1(source, values, (2, 3), block_size=2)
            raw = json.loads(source.read_text())
            raw["activations"][0]["tensor"]["blocks"][1]["checksum"] = "f" * 64
            source.write_text(json.dumps(raw, sort_keys=True))

            result = SnapshotBackfiller(source, destination, report_path=report).run()
            payload = json.loads(report.read_text())
            self.assertEqual(payload["counts"], {MIGRATED: 0, CORRUPTED: 1, UNPROCESSED: 2, "total": 3})
            self.assertEqual(len(payload["blocks"]), 3)
            rescued = [block for block in payload["blocks"] if block["status"] == CORRUPTED]
            self.assertEqual(rescued[0]["block_index"], 1)

    def test_destination_must_differ_from_source(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            make_v1(source, [1.0, 2.0], (2,))
            with self.assertRaises(SnapshotError):
                SnapshotBackfiller(source, source).run()

    def test_refuses_to_backfill_a_v2_source(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "v2.json"
            pool = ActivationPool(BlockCodec(CodecConfig(block_size=2, codebook_size=2)))
            pool.save(Tensor.from_values([1.0, 2.0], (2,)))
            SnapshotCodec.dump(pool, source)
            with self.assertRaises(SnapshotError):
                SnapshotBackfiller(source, Path(directory) / "out.json").run()

    def test_cli_backfill_command(self):
        from io import StringIO
        from unittest.mock import patch
        from cadencepool.cli import main

        with TemporaryDirectory() as directory:
            source = Path(directory) / "v1.json"
            destination = Path(directory) / "v2.json"
            make_v1(source, [1.0, 2.0, 3.0], (3,), block_size=2)
            with patch("sys.stdout", new=StringIO()):
                self.assertEqual(main(["backfill", str(source), str(destination)]), 0)
            self.assertTrue(destination.exists())


class BackfillResultTests(unittest.TestCase):
    def test_counts_add_up(self):
        result = BackfillResult("s", "d", "j", True, False, 3, ())
        self.assertEqual(result.counts()["total"], 0)


if __name__ == "__main__":
    unittest.main()
