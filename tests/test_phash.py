"""Hard gate from handbook section 10: the hand-written pHash must agree with
``imagehash.phash`` to at least 99% of its bits.

``imagehash`` is only a reference implementation (handbook 3.2: libraries are
allowed for cross-checking, never in the main path), so the comparison is
skipped when the package is missing instead of failing the whole suite.
"""

import sys
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import imagehash
except ImportError:                     # pragma: no cover - optional reference
    imagehash = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.phash import (
    BITS,
    cosine_basis,
    dct2d,
    phash_bits,
    phash_from_bytes,
    phash_from_path,
    phash_int,
)
from lsh.mih import hamming_distance

MEDIA = ROOT / "demo" / "media"
IMAGES = sorted(MEDIA.glob("*.png"))
MIN_AGREEMENT = 0.99


class PHashReferenceTests(unittest.TestCase):
    @unittest.skipUnless(imagehash is not None, "需要 imagehash 作对照：pip install imagehash")
    def test_matches_imagehash_bit_for_bit(self):
        self.assertTrue(IMAGES, "仓库自带的 8 张样例图必须存在")
        equal = total = 0
        worst = None
        for path in IMAGES:
            with Image.open(path) as image:
                mine = phash_bits(image)
                reference = imagehash.phash(image).hash
            agreement = float((mine == reference).mean())
            if worst is None or agreement < worst[1]:
                worst = (path.name, agreement)
            equal += int((mine == reference).sum())
            total += mine.size
        rate = equal / total
        self.assertGreaterEqual(
            rate, MIN_AGREEMENT,
            msg=f"与 imagehash.phash 的逐位一致率 {rate:.4f}，最差 {worst[0]}={worst[1]:.4f}",
        )


class PHashPropertyTests(unittest.TestCase):
    def test_hash_is_64_bits_and_deterministic(self):
        with Image.open(IMAGES[0]) as image:
            first = phash_int(image)
            second = phash_int(image)
        self.assertEqual(first, second)
        self.assertTrue(0 <= first < (1 << BITS))
        self.assertEqual(hamming_distance(first, first), 0)

    def test_distinct_images_do_not_collide(self):
        codes = {path.name: phash_from_path(path) for path in IMAGES}
        self.assertEqual(len(set(codes.values())), len(codes), "样例图不应出现哈希碰撞")

    def test_path_and_bytes_paths_agree(self):
        path = IMAGES[1]
        self.assertEqual(phash_from_path(path), phash_from_bytes(path.read_bytes()))

    def test_dct_of_constant_block_is_dc_only(self):
        block = np.full((8, 8), 3.5)
        transformed = dct2d(block)
        self.assertAlmostEqual(transformed[0, 0], 64 * 3.5, places=9)
        np.testing.assert_allclose(transformed[1:, :], 0.0, atol=1e-9)
        np.testing.assert_allclose(transformed[:, 1:], 0.0, atol=1e-9)

    def test_cosine_basis_is_orthogonal(self):
        basis = cosine_basis(8)
        self.assertFalse(basis.flags.writeable)
        gram = basis @ basis.T
        scaled = gram / np.diag(gram)
        np.testing.assert_allclose(scaled, np.eye(8), atol=1e-12)

    def test_grayscale_and_rgb_inputs_agree(self):
        with Image.open(IMAGES[2]) as image:
            rgb = image.convert("RGB")
            gray = image.convert("L")
        self.assertEqual(phash_int(rgb), phash_int(gray))


class PHashValidationTests(unittest.TestCase):
    def test_rejects_non_image_input(self):
        with self.assertRaises(TypeError):
            phash_bits("demo/media/ref-02.png")
        with self.assertRaises(TypeError):
            phash_from_bytes(b"")

    def test_rejects_bad_sizes(self):
        with Image.open(IMAGES[0]) as image:
            with self.assertRaises(ValueError):
                phash_bits(image, hash_size=0)
            with self.assertRaises(ValueError):
                phash_bits(image, highfreq_factor=0)
            with self.assertRaises(TypeError):
                phash_bits(image, hash_size=8.0)

    def test_dct_rejects_bad_blocks(self):
        with self.assertRaises(ValueError):
            dct2d(np.zeros(8))
        with self.assertRaises(ValueError):
            dct2d(np.zeros((8, 9)))
        with self.assertRaises(ValueError):
            dct2d(np.array([[np.nan, 0.0], [0.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
