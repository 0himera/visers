import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from visers import stellate


FIXTURES = Path(__file__).resolve().parents[3] / "tests/fixtures/stellate"
SHAPES = {"z": (384,), "z_inv": (256,), "z_eq": (64,), "z_style": (64,), "tokens": (16, 64)}


class TestStellate(unittest.TestCase):
    def test_all_fields_against_w8_oracle(self):
        images = sorted(FIXTURES.glob("*.ppm"))
        sources = [p if i % 2 else p.read_bytes() for i, p in enumerate(images)]
        oracle = np.fromfile(FIXTURES / "w8.bin", dtype="<f4").reshape(len(images), -1)
        for mode in ("full", "fast"):
            outputs = stellate.encode(sources, jobs=3, mode=mode)
            self.assertEqual(outputs.keys(), SHAPES.keys())
            single = stellate.encode_single(images[-1], mode=mode)
            offset = 0
            for key, shape in SHAPES.items():
                values = outputs[key]
                width = int(np.prod(shape))
                self.assertEqual(values.shape, (len(images), *shape))
                self.assertEqual(values.dtype, np.float32)
                self.assertTrue(values.flags.c_contiguous)
                np.testing.assert_array_equal(single[key], values[-1])
                expected = oracle[:, offset:offset + width].reshape(values.shape)
                np.testing.assert_allclose(values, expected, rtol=0, atol=2e-6)
                offset += width
            self.assertEqual(offset, oracle.shape[1])

    def test_empty_batch_and_error_index(self):
        empty = stellate.encode([])
        for key, shape in SHAPES.items():
            self.assertEqual(empty[key].shape, (0, *shape))
        with self.assertRaisesRegex(ValueError, r"image\[1\]"):
            stellate.encode([FIXTURES / "art-12177.ppm", b"bad", b"bad"], jobs=2)
        with self.assertRaisesRegex(ValueError, "jobs"):
            stellate.encode([], jobs=0)

    def test_cli_field_selection(self):
        image = FIXTURES / "photo-357081.ppm"
        outputs = stellate.encode_single(image)
        cli = os.environ.get("VISERS_NANO_CLI")
        command = [cli] if cli else ["cargo", "run", "--quiet", "--release", "--features",
                                    "image-files", "--bin", "nano_image", "--"]
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "field.bin"
            for key, expected in outputs.items():
                subprocess.run([*command, "--model", "stellate-v1", "--head", key, "-o", dest, image],
                               cwd=FIXTURES.parents[2], check=True)
                np.testing.assert_array_equal(np.fromfile(dest, "<f4").reshape(expected.shape), expected)


if __name__ == "__main__":
    unittest.main()
