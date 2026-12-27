"""Lecture des coupes de couleur, des carrés d'arrêt et des fentes : cas construits, dont la réponse est connue."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outils"))
from comptes import COTE, GAMMA                                         # noqa: E402
from couleurs import PALETTE, _restes, _simplifier                               # noqa: E402
from coupes import droite, encre, parts                                 # noqa: E402
from exactitude import aire_filet, recouvert, sans_fentes, sans_filets  # noqa: E402

NOIR, GRIS, BLEU, ORANGE, ROSE, BLANC = (*(PALETTE[n] for n in ("noir", "gris", "qalqala", "madd_246", "madd_4_5")), (255, 255, 255))


def melange(*encres):
    """Couleur d'un pixel où chaque (couleur, part) couvre une part des points."""
    v = sum(p * (np.array(c) / 255) ** GAMMA for c, p in encres)
    return np.round(v ** (1 / GAMMA) * 255).astype(np.uint8)


def image(h, l, angle, d, ci, cj):
    """Image de deux encres séparées par une droite, rendue sur la grille de l'éditeur ; (pixels, valeurs)."""
    p = (np.arange(COTE) + .5) / COTE
    q = np.stack(np.meshgrid(np.arange(l), np.arange(h)), -1).reshape(-1, 2)
    x, y = (q[:, 0, None, None] + p[None, None]), (q[:, 1, None, None] + p[None, :, None])
    part = (x * np.cos(angle) + y * np.sin(angle) > d).mean((1, 2))
    return q, np.array([melange((ci, 1 - t), (cj, t)) for t in part]), part


class Coupes(unittest.TestCase):
    def test_retrouve_une_coupe_verticale_au_huitieme_de_pixel(self):
        q, v, _ = image(8, 6, 0, 3.3, GRIS, NOIR)
        nx, ny, d = droite(q, parts(v, GRIS, NOIR))
        self.assertAlmostEqual(nx, 1, 6)
        self.assertAlmostEqual(d, 3.3, delta=.13)

    def test_retrouve_une_coupe_oblique(self):
        q, v, vraies = image(8, 6, .3, 4, BLEU, NOIR)
        nx, ny, d = droite(q, parts(v, BLEU, NOIR))
        self.assertAlmostEqual(np.arctan2(ny, nx), .3, delta=.06)

    def test_lit_la_part_de_chaque_encre_malgre_le_papier(self):
        v = np.array([melange((ROSE, .5), (NOIR, .375), (BLANC, .125))])
        self.assertAlmostEqual(float(parts(v, ROSE, NOIR)[0]), .375 / .875, delta=.03)
        self.assertAlmostEqual(float(encre(v, ROSE, NOIR)[0]), .875, delta=.03)

    def test_refuse_des_pixels_qu_aucune_droite_n_explique(self):
        q = np.stack(np.meshgrid(np.arange(6), np.arange(6)), -1).reshape(-1, 2)
        self.assertIsNone(droite(q, ((q.sum(1) % 2) == 0).astype(float)))

    def test_le_bord_reste_a_sa_couleur_au_dela_de_la_coupe(self):
        im = np.full((8, 12, 3), 255, np.uint8)
        im[2:5, :6], im[2:5, 6:] = BLEU, NOIR
        im[5, 6:8] = melange((BLEU, .5), (BLANC, .5))        # bord du bleu, du côté noir
        z = _restes(im, (1.0, 0.0, 6.0), BLEU, NOIR, np.arange(12) + .5, np.arange(8) + .5)
        self.assertEqual([tuple(map(int, p)) for p in np.argwhere(z)], [(5, 6), (5, 7)])
        self.assertEqual(int(z.max()), 1)

    def test_le_polygone_suit_exactement_la_coupe(self):
        t = np.linspace(0, 1, 200, endpoint=False)
        carre = np.vstack([np.column_stack(c) for c in ((10 * t, 0 * t), (10 + .2 * np.sin(20 * t), 10 * t), (10 - 10 * t, 10 + 0 * t), (0 * t, 10 - 10 * t))])
        p = _simplifier(carre, [(1.0, 0.0, 10.0)], lambda p: np.where(np.abs(p[:, 0] - 10) < 1, 0, -1))
        self.assertTrue(all(abs(x - 10) < 1e-9 for x, y in p if x > 9.5 and 1 < y < 9))


class Carres(unittest.TestCase):
    COTES = [(4.0, 5.75), (4.0, 5.75), (16.0, 14.25), (16.0, 14.25)]

    def test_l_aire_du_filet_est_exacte(self):
        self.assertAlmostEqual(float(aire_filet(self.COTES, (20, 20)).sum()), 12 ** 2 - 8.5 ** 2, places=6)

    def test_la_lettre_reste_lisible_au_ras_du_filet(self):
        comptes = np.round(16 * aire_filet(self.COTES, (20, 20))).astype(np.int16)
        comptes[3, 6:12] = 16                       # lettre posée juste au-dessus
        lettres, surs = sans_filets(comptes, np.ones((20, 20), bool), [self.COTES])
        self.assertTrue((lettres[3, 6:12] == 16).all() and surs[3, 6:12].all())
        self.assertEqual(int(lettres[4:16, 4:16].sum()), 0)
        self.assertFalse(surs[4, 8])

    def test_reconnait_une_lettre_posee_sur_le_filet(self):
        im = np.full((20, 20, 3), 255, np.uint8)
        im[4:16, 4:16] = 0
        self.assertFalse(recouvert(im, self.COTES))
        im[8:11, 4] = ROSE
        self.assertTrue(recouvert(im, self.COTES))


class Fentes(unittest.TestCase):
    def trait(self, papier):
        im, comptes = np.full((9, 12, 3), 255, np.uint8), np.zeros((9, 12), np.int16)
        im[2:7, :5], im[2:7, 6:] = BLEU, ORANGE
        comptes[2:7] = 16
        im[2:7, 5], comptes[2:7, 5] = melange((BLEU, 1 - papier), (BLANC, papier)), round(16 * (1 - papier))
        return im, comptes

    def test_comble_une_fente_de_decoupe(self):
        im, comptes = self.trait(.3)
        self.assertTrue((sans_fentes(im, comptes, np.ones((9, 12), bool))[0][2:7] == 16).all())

    def test_garde_un_vrai_espace_entre_deux_signes(self):
        im, comptes = self.trait(.8)
        np.testing.assert_array_equal(sans_fentes(im, comptes, np.ones((9, 12), bool))[0], comptes)


if __name__ == "__main__":
    unittest.main()
