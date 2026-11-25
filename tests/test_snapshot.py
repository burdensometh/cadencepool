import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.errors import IntegrityError, SnapshotError
from cadencepool.reclaim import ActivationPool, SnapshotCodec
from cadencepool.tensor import Tensor


class SnapshotTests(unittest.TestCase):
    def make_pool(self):
        return ActivationPool(BlockCodec(CodecConfig(block_size=2, codebook_size=2)), BudgetPolicy(0, 0, 0, True))

    def test_v2_round_trip_preserves_activation_and_policy(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3, 4], (2, 2)), "m0")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            SnapshotCodec.dump(pool, path)
            restored = SnapshotCodec.load(path)
            self.assertEqual(restored.policy.version, pool.policy.version)
            with restored.lease(saved.activation_id) as decoded:
                self.assertEqual(decoded.values, [1, 2, 3, 4])

    def test_real_v1_writer_is_readable(self):
        pool = self.make_pool()
        saved = pool.save(Tensor.from_values([1, 2, 3], (3,)), "legacy")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot-v1.json"
            SnapshotCodec.dump_v1(pool, path)
            self.assertEqual(json.loads(path.read_text())["version"], 1)
            restored = SnapshotCodec.load(path)
            with restored.lease(saved.activation_id) as decoded:
                self.assertEqual(decoded.values, [1, 2, 3])

    def test_unknown_version_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"format":"cadencepool-snapshot","version":99}')
            with self.assertRaises(SnapshotError):
                SnapshotCodec.load(path)

    def test_truncated_side_table_is_detected(self):
        pool = self.make_pool()
        pool.save(Tensor.from_values([1, 2, 3], (3,)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            SnapshotCodec.dump(pool, path)
            raw = json.loads(path.read_text())
            raw["activations"][0]["encoded"]["blocks"][0]["checksum"] = "0" * 64
            path.write_text(json.dumps(raw))
            with self.assertRaises(IntegrityError):
                SnapshotCodec.load(path)


if __name__ == "__main__":
    unittest.main()

