"""Copies de rangées et de colonnes des pages 1 et 2."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outils"))
from dedouble import FIN, SansCopies, dedoubler, redoubler, reduire      # noqa: E402

PAS = 6.8874


def agrandir(image, depart):
    """Image agrandie par copies, une rangée et une colonne sur PAS."""
    for _ in range(2):
        n = len(image)
        x = np.arange(int(n * PAS / (PAS - 1)) + 2)
        copie = np.floor(x / PAS + depart) != np.floor((x - 1) / PAS + depart)
        rang = np.cumsum(~copie) - 1
        image = image[rang[rang < n]].transpose(1, 0, 2)
    return image


class Dedoubler(unittest.TestCase):
    def setUp(self):
        self.petite = np.repeat(np.random.default_rng(1).integers(0, 2, (420, 300, 1)) * 255, 3, 2).astype(np.uint8)

    def test_retrouve_l_image_d_avant_l_agrandissement(self):
        grande = agrandir(self.petite, .37)
        z, r, c = dedoubler(grande)
        self.assertEqual(z.shape, self.petite.shape)
        self.assertTrue((z == self.petite).all())
        self.assertTrue((redoubler(z, r, c) == grande).all())

    def test_la_reduction_garde_les_bords_a_mi_gris(self):
        fine = np.ones((40 * FIN, 40 * FIN), np.float32)
        fine[:, 20 * FIN:] = 0
        z = reduire(fine)
        self.assertEqual(z.shape, (40, 40))
        self.assertAlmostEqual(float(z[20, 19] + z[20, 20]), 1, places=5)
        self.assertAlmostEqual(float(z[20, 10]), 1, places=5)
        self.assertGreater(float(z[20, 19]), .7)

    def test_une_image_sans_copies_est_refusee(self):
        self.assertRaises(SansCopies, dedoubler, self.petite)


if __name__ == "__main__":
    unittest.main()
