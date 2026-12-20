"""GGUF block layout, folded norms and the DFlash tap columns, independent of a downloaded checkpoint."""
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import museglimmer_gguf as mg  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


class GlimmerBlocks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = pathlib.Path(tmp.name) / "tiny.gguf"
        w = GGUFWriter()
        w.add("general.architecture", "muse-glimmer")
        self.q = np.arange(256*66, dtype=np.uint8).reshape(256, 66)
        w.add_raw("q", [256, 256, 1, 1], "IQ2_XXS", self.q)
        self.fc = np.arange(7*5*18, dtype=np.uint8).reshape(7, 5, 18)
        w.add_raw("fc.weight", [160, 7], "Q4_0", self.fc)
        self.norm = np.linspace(.5, 1.5, 32, dtype="<f4")
        w.add_f32("norm", self.norm)
        w.write(self.file)
        self.src = mg.Source(self.file, "muse-glimmer")
        self.plan = mg.Plan.__new__(mg.Plan)
        self.plan.items = []

    def data(self):
        n, ty, tid, shape, size, read, how = self.plan.items[-1]
        raw = b"".join(read().chunks)
        self.assertEqual(size, len(raw))
        return raw

    def test_rotary_moves_rows_only(self):
        self.plan.matrix(self.src, "q", 256, 256, rotary=True)
        self.assertEqual(self.plan.items[-1][1:4], ("IQ2_XXS", 16, [256, 256]))
        order = [head+i for head in (0, 128) for start in (0, 1) for i in range(start, 128, 2)]
        self.assertEqual(self.data(), self.q[order].tobytes())

    def test_taps_by_column(self):
        for j in range(5):
            self.plan.matrix(self.src, "fc.weight", 32, 7, draft=True, part=j)
            self.assertEqual(self.data(), self.fc[:, j].tobytes())

    def test_norm_is_already_folded(self):
        self.plan.norm(self.src, "norm", 32)
        self.assertEqual(self.data(), self.norm.tobytes())

    def test_reject_wrong_shape_type_and_truncation(self):
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(self.src, "q", 256, 128)
        with self.assertRaises(mg.S.ConvertError):
            self.plan.matrix(self.src, "q", 256, 256, draft=True)
        with self.file.open("rb+") as f:
            f.truncate(self.src.start+32)
        with self.assertRaises(mg.S.ConvertError):
            mg.Source(self.file, "muse-glimmer")
