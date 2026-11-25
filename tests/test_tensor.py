import unittest

from cadencepool.errors import LayoutError
from cadencepool.tensor import Tensor, TensorLayout


class TensorTests(unittest.TestCase):
    def test_transpose_preserves_shared_storage_and_changes_logical_order(self):
        tensor = Tensor.from_values(range(6), (2, 3))
        view = tensor.transpose()
        self.assertIs(view.storage, tensor.storage)
        self.assertEqual(view.layout.shape, (3, 2))
        self.assertEqual(view.values, [0, 3, 1, 4, 2, 5])

    def test_negative_stride_reverse(self):
        tensor = Tensor.from_values([1, 2, 3, 4], (4,))
        self.assertEqual(tensor.reverse(0).values, [4, 3, 2, 1])

    def test_layout_rejects_out_of_storage_range(self):
        with self.assertRaises(LayoutError):
            Tensor.from_values([1, 2], (2,)).view(TensorLayout((2,), (2,)))

    def test_storage_generation_changes_on_mutation(self):
        tensor = Tensor.from_values([1, 2], (2,))
        before = tensor.storage_digest()
        tensor.storage.mutate(0, 3)
        self.assertNotEqual(before, tensor.storage_digest())


if __name__ == "__main__":
    unittest.main()

