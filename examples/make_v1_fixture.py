from pathlib import Path
import sys

from cadencepool.budget import BudgetPolicy
from cadencepool.codec import BlockCodec, CodecConfig
from cadencepool.reclaim import ActivationPool, SnapshotCodec
from cadencepool.tensor import Tensor


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_v1_fixture.py OUTPUT")
    pool = ActivationPool(BlockCodec(CodecConfig(block_size=4, codebook_size=3)), BudgetPolicy(0.02, 0.2, 0.05))
    pool.save(Tensor.from_values([0.0, 0.1, 0.2, 0.3, 9.0, -1.0], (2, 3), "legacy"), "legacy-batch")
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    SnapshotCodec.dump_v1(pool, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

