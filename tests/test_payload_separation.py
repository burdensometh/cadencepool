import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig, EncodedBlock
from cadencepool.reclaim import ActivationPool, SnapshotCodec
from cadencepool.tensor import Tensor


def make_pool(block_size: int = 2, codebook_size: int = 2, **kwargs) -> ActivationPool:
    return ActivationPool(
        BlockCodec(CodecConfig(block_size=block_size, codebook_size=codebook_size, outlier_sigma=1.5)),
        BudgetPolicy(0.0, 0.0, 0.0, True),
        **kwargs,
    )


class ContentIdentityTests(unittest.TestCase):
    def setUp(self):
        self.codec = BlockCodec(CodecConfig(block_size=4, codebook_size=2, outlier_sigma=1.5))
        self.values = [0.0, 0.01, 0.02, 100.0]

    def test_content_identity_ignores_logical_start(self):
        at_zero = self.codec.encode_candidate(self.values, 0, "layout")
        at_offset = self.codec.encode_candidate(self.values, 12, "layout")
        self.assertEqual(at_zero.logical_start, 0)
        self.assertEqual(at_offset.logical_start, 12)
        self.assertEqual(at_zero.content_id, at_offset.content_id)
        self.assertEqual(at_zero.checksum, at_offset.checksum)
        self.assertEqual(self.codec.decode_block(at_offset), self.codec.decode_block(at_zero))
        decoded = self.codec.decode_block(at_offset)
        self.assertEqual(decoded[3], 100.0)

    def test_equivalent_outlier_order_has_canonical_identity(self):
        block = self.codec.encode_candidate(self.values, 0, "layout")
        self.assertEqual([o.index for o in block.outliers], sorted(o.index for o in block.outliers))

        document = block.to_dict()
        document["outliers"] = list(reversed(document["outliers"]))
        reordered = EncodedBlock.from_dict(document)

        self.assertEqual(reordered.content_id, block.content_id)
        self.assertEqual(reordered.checksum, block.checksum)
        self.assertEqual([o.index for o in reordered.outliers], sorted(o.index for o in reordered.outliers))
        self.assertEqual(self.codec.decode_block(reordered), self.codec.decode_block(block))

    def test_shuffled_outliers_constructed_directly_share_checksum(self):
        block = self.codec.encode_candidate(self.values, 0, "layout")
        shuffled = EncodedBlock(
            block.logical_start, block.logical_count, block.mode, block.codebook, block.codes,
            tuple(reversed(block.outliers)), block.raw_payload, block.checksum,
            block.content_id, block.layout_id,
        )
        self.assertEqual(shuffled.outliers, block.outliers)
        self.assertEqual(shuffled.payload_checksum(), block.payload_checksum())


class PayloadSharingPoolTests(unittest.TestCase):
    def test_identical_payloads_share_one_record_across_microbatches(self):
        pool = make_pool(block_size=2)
        first = pool.save(Tensor.from_values([0.0, 0.0, 0.0, 0.0], (2, 2)), "micro-0")
        second = pool.save(Tensor.from_values([0.0, 0.0, 0.0, 0.0], (2, 2)), "micro-1")

        # The tensor has two identical chunks at starts 0 and 2; both entries of
        # both activations resolve to the same content/layout payload record.
        self.assertEqual(pool.audit()["stored_blocks"], 1)
        self.assertEqual(pool.metrics.blocks_reused, 3)
        references = pool.audit()["references"]
        self.assertEqual(sum(item["saved"] for item in references.values()), 4)

        with pool.lease(first.activation_id) as decoded:
            self.assertEqual(decoded.values, [0.0, 0.0, 0.0, 0.0])
        with pool.lease(second.activation_id) as decoded:
            # The shared payload is materialised with this manifest's own start.
            self.assertEqual(decoded.values, [0.0, 0.0, 0.0, 0.0])

    def test_releasing_one_activation_drops_only_its_own_references(self):
        pool = make_pool(block_size=2)
        first = pool.save(Tensor.from_values([1.0, 2.0, 1.0, 2.0], (2, 2)), "m0")
        second = pool.save(Tensor.from_values([1.0, 2.0, 1.0, 2.0], (2, 2)), "m1")

        self.assertTrue(pool.release(first.activation_id))
        audit = pool.audit()
        self.assertEqual(audit["stored_blocks"], 1)
        self.assertGreater(pool.metrics.current_bytes, 0)
        saved_refs = sum(item["saved"] for item in audit["references"].values())
        self.assertEqual(saved_refs, 2)  # the two entries of the second activation

        with pool.lease(second.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0, 1.0, 2.0])
        self.assertTrue(pool.release(second.activation_id))
        self.assertEqual(pool.audit()["stored_blocks"], 0)
        self.assertEqual(pool.metrics.current_bytes, 0)

    def test_shared_payload_survives_release_while_lease_is_open(self):
        pool = make_pool(block_size=2)
        first = pool.save(Tensor.from_values([1.0, 2.0, 1.0, 2.0], (2, 2)), "m0")
        second = pool.save(Tensor.from_values([1.0, 2.0, 1.0, 2.0], (2, 2)), "m1")

        context = pool.lease(first.activation_id)
        decoded = context.__enter__()
        self.assertEqual(decoded.values, [1.0, 2.0, 1.0, 2.0])
        pool.release(first.activation_id)
        self.assertGreater(pool.metrics.current_bytes, 0)
        context.__exit__(None, None, None)

        self.assertEqual(pool.audit()["stored_blocks"], 1)
        with pool.lease(second.activation_id) as decoded:
            self.assertEqual(decoded.values, [1.0, 2.0, 1.0, 2.0])
        pool.release(second.activation_id)
        self.assertEqual(pool.audit()["stored_blocks"], 0)

    def test_layout_incompatible_manifests_do_not_borrow_payload(self):
        pool = make_pool(block_size=4)
        narrow = pool.save(Tensor.from_values([0.0, 0.0, 0.0, 0.0], (4,)), "line")
        square = pool.save(Tensor.from_values([0.0, 0.0, 0.0, 0.0], (2, 2)), "square")

        line_block = narrow.encoded.blocks[0]
        square_block = square.encoded.blocks[0]
        self.assertEqual(line_block.checksum, square_block.checksum)
        self.assertNotEqual(line_block.layout_id, square_block.layout_id)

        # Equal encoded content under incompatible layouts is stored twice.
        self.assertEqual(pool.audit()["stored_blocks"], 2)

        self.assertTrue(pool.release(narrow.activation_id))
        self.assertEqual(pool.audit()["stored_blocks"], 1)
        with pool.lease(square.activation_id) as decoded:
            self.assertEqual(decoded.layout.shape, (2, 2))
            self.assertEqual(decoded.values, [0.0, 0.0, 0.0, 0.0])
        pool.release(square.activation_id)
        self.assertEqual(pool.audit()["stored_blocks"], 0)


class SnapshotMigrationTests(unittest.TestCase):
    def test_v2_snapshot_with_legacy_position_identity_remains_readable(self):
        pool = make_pool(block_size=2)
        saved = pool.save(Tensor.from_values([0.0, 0.0, 0.0, 0.0, 0.01, 0.02], (3, 2)), "legacy-batch")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "v2.json"
            SnapshotCodec.dump(pool, path)

            # Rewrite the document the way the frozen baseline v2 writer did:
            # content_id = sha256(layout_id:logical_start:checksum).
            document = json.loads(path.read_text())
            self.assertEqual(document["version"], 2)
            for activation in document["activations"]:
                for block in activation["encoded"]["blocks"]:
                    block["content_id"] = sha256(
                        f"{block['layout_id']}:{block['logical_start']}:{block['checksum']}".encode("ascii")
                    ).hexdigest()
            path.write_text(json.dumps(document), encoding="utf-8")

            restored = SnapshotCodec.load(path)
            self.assertEqual(len(restored.active_activation_ids()), 1)
            with restored.lease(saved.activation_id) as decoded:
                self.assertEqual(decoded.values, [0.0, 0.0, 0.0, 0.0, 0.01, 0.02])

    def test_v2_round_trip_preserves_shared_payloads(self):
        pool = make_pool(block_size=2)
        first = pool.save(Tensor.from_values([0.0, 0.0, 0.0, 0.0], (2, 2)), "m0")
        second = pool.save(Tensor.from_values([0.0, 0.0, 0.0, 0.0], (2, 2)), "m1")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pool.json"
            SnapshotCodec.dump(pool, path)
            restored = SnapshotCodec.load(path)
            self.assertEqual(restored.audit()["stored_blocks"], 1)
            with restored.lease(first.activation_id) as decoded:
                self.assertEqual(decoded.values, [0.0, 0.0, 0.0, 0.0])
            with restored.lease(second.activation_id) as decoded:
                self.assertEqual(decoded.values, [0.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
