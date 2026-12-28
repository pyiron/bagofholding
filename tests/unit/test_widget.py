import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from bagofholding.h5.bag import H5Bag
from bagofholding.metadata import Metadata
from bagofholding.widget import BagTree


class TestBagTree(unittest.TestCase):
    def test_content_type_truncation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = os.path.join(tmpdir, "test.h5")
            H5Bag.save(
                {
                    "text": "hello",
                    "number": 42,
                    "array": np.array([1, 2, 3]),
                },
                bag_path,
                require_versions=False,
            )
            bag = H5Bag(bag_path)

            tree = bag.browse()
            self.assertIsInstance(tree, BagTree)
            self.assertEqual(tree.object.name, "object (StrKeyDict)")

            # Expanding the root node loads child entries lazily
            tree.object.opened = True
            child_names = {
                node.tree_metadata["path"].split("/")[-1]: node.name
                for node in tree.object.nodes
                if hasattr(node, "tree_metadata")
            }

            self.assertEqual(child_names["text"], "text (Str)")
            self.assertEqual(child_names["number"], "number (Long)")
            self.assertEqual(
                child_names["array"],
                "array (bagofholding.h5.content.Array)",
            )

    def test_non_core_content_types_not_over_truncated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = os.path.join(tmpdir, "test.h5")
            H5Bag.save("seed", bag_path, require_versions=False)
            bag = H5Bag(bag_path)
            tree = bag.browse()

            cases = [
                ("bagofholding.content.Str", "Str"),
                ("bagofholding.content.Reducible", "Reducible"),
                (
                    "bagofholding.h5.content.Array",
                    "bagofholding.h5.content.Array",
                ),
                ("foo.bar.CustomContent", "foo.bar.CustomContent"),
                (
                    "bagofholding_extra.content.Thing",
                    "bagofholding_extra.content.Thing",
                ),
            ]
            for full_content_type, expected_suffix in cases:
                with self.subTest(content_type=full_content_type):
                    with mock.patch.object(
                        H5Bag,
                        "__getitem__",
                        return_value=Metadata(full_content_type),
                    ):
                        node = tree._create_node("object")
                    self.assertEqual(node.name, f"object ({expected_suffix})")
