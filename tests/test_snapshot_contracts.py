import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cadencepool import ActivationPool, ReLUSignContract, Tensor
from cadencepool.budget import BudgetPolicy
from cadencepool.budget.policy import BudgetDecision
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.contracts import ContractVerdict
from cadencepool.reclaim import SnapshotCodec


CROSS_ZERO = [-0.02, 0.02, 0.02, 0.02, 0.02, 1.0, 1.0, 1.0]


def make_pool():
    codec = BlockCodec(CodecConfig(block_size=8, codebook_size=2, outlier_sigma=100.0))
    return ActivationPool(
        codec, BudgetPolicy(0.05, 2.5, 0.10, preserve_sign=False)
    )


class SnapshotContractTests(unittest.TestCase):
    def test_v3_persists_contracts_and_per_block_outcomes(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values(CROSS_ZERO, (2, 4)), "m0", [ReLUSignContract()])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            SnapshotCodec.dump(pool, path)
            document = json.loads(path.read_text())
            self.assertEqual(document["version"], 3)
            raw_activation = document["activations"][0]
            self.assertEqual(
                raw_activation["contracts"],
                [{"kind": "relu-sign", "name": "relu-sign"}],
            )
            raw_outcome = raw_activation["decisions"][0]["contract_outcomes"][0]
            self.assertEqual(raw_outcome["verdict"], ContractVerdict.REJECTED.value)
            self.assertTrue(raw_outcome["reasons"])

            restored = SnapshotCodec.load(path)
            result = restored.get(saved.activation_id)
            self.assertEqual([c.name for c in result.contracts], ["relu-sign"])
            outcome = result.decisions[0].contract_outcomes[0]
            self.assertEqual(outcome.verdict, ContractVerdict.REJECTED)
            self.assertEqual(result.decisions[0].decision, BudgetDecision.LOSSLESS_FALLBACK)
            with restored.lease(saved.activation_id) as decoded:
                self.assertEqual(decoded.values, CROSS_ZERO)

    def test_restored_pool_keeps_union_of_contract_names(self):
        pool = make_pool()
        first = pool.save(Tensor.from_values(CROSS_ZERO, (2, 4)), "m0",
                          [ReLUSignContract(name="relu-a")])
        pool.save(Tensor.from_values(CROSS_ZERO, (2, 4)), "m1",
                  [ReLUSignContract(name="relu-b")])
        block_id = first.encoded.blocks[0].content_id
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            SnapshotCodec.dump(pool, path)
            restored = SnapshotCodec.load(path)
            self.assertEqual(
                restored.audit()["references"][block_id]["contracts"],
                ["relu-a", "relu-b"],
            )

    def test_v2_snapshot_loads_with_budget_only_behaviour(self):
        pool = make_pool()
        saved = pool.save(Tensor.from_values(CROSS_ZERO, (2, 4)), "m0")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "v2.json"
            SnapshotCodec.dump(pool, path)
            document = json.loads(path.read_text())
            document["version"] = 2
            for activation in document["activations"]:
                activation.pop("contracts", None)
                for decision in activation["decisions"]:
                    decision.pop("contract_outcomes", None)
            path.write_text(json.dumps(document))
            restored = SnapshotCodec.load(path)
            result = restored.get(saved.activation_id)
            self.assertEqual(result.contracts, ())
            self.assertEqual(result.decisions[0].contract_outcomes, ())
            self.assertEqual(result.decisions[0].decision, BudgetDecision.QUANTIZED)

    def test_unknown_contract_kind_fails_load(self):
        pool = make_pool()
        pool.save(Tensor.from_values(CROSS_ZERO, (2, 4)), "m0", [ReLUSignContract()])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            SnapshotCodec.dump(pool, path)
            document = json.loads(path.read_text())
            document["activations"][0]["contracts"][0]["kind"] = "mystery-op"
            path.write_text(json.dumps(document))
            with self.assertRaises(Exception):
                SnapshotCodec.load(path)


if __name__ == "__main__":
    unittest.main()
