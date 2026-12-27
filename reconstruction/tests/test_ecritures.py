"""Écritures hors du texte : un signe oublié ou un anneau bouché est retracé d'après l'original, le reste n'est pas touché."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outils"))
from comptes import assembler_contours, compter, points_couverts        # noqa: E402
from ecritures import _filets, completer, rendre, reprendre_signes                                 # noqa: E402

H, L = 40, 70


def polygone(pts):
    p = np.asarray(pts, float)
    q = np.roll(p, -1, 0)
    return np.stack([p, p + (q - p) / 3, q - (q - p) / 3, q], 1)


def image(*contours):
    return compter(points_couverts(*assembler_contours([np.asarray(c, float) for c in contours]), H, L)).astype(np.int16)


TRAIT = [(8, 10), (30, 12), (29, 17), (8, 15)]
SIGNE = [(40, 22), (49, 18), (50, 20.5), (41, 25)]
ANNEAU = [(12, 25), (18, 25), (18, 31), (12, 31)]
TROU = [(14, 27), (14, 29), (16, 29), (16, 27)]


class Ecritures(unittest.TestCase):
    def pire(self, comptes, signes):
        return int(np.abs(comptes - rendre([c for s in signes for c in s], 0, 0, H, L)).max())

    def test_un_signe_oublie_est_retrace(self):
        comptes = image(TRAIT, SIGNE)
        signes, n = completer(comptes, [[polygone(TRAIT)]], (0, 0, L, H))
        self.assertEqual((n, len(signes)), (1, 2))
        self.assertLessEqual(self.pire(comptes, signes), 2)

    def test_un_anneau_bouche_est_rouvert(self):
        comptes = image(ANNEAU, TROU)
        signes, n = completer(comptes, [[polygone(ANNEAU)]], (0, 0, L, H))
        self.assertEqual((n, len(signes), len(signes[0])), (1, 1, 2))
        self.assertLessEqual(self.pire(comptes, signes), 3)

    def test_un_signe_isole_du_texte_est_retrace_mais_pas_deux_signes_qui_se_touchent(self):
        surs = np.ones((H, L), bool)
        comptes = image(ANNEAU, TROU)
        bouche = [[polygone(ANNEAU)]]
        e = (comptes - rendre(bouche[0], 0, 0, H, L)).astype(np.int8)
        signes, reste = reprendre_signes(comptes, surs, bouche, e, surs)
        self.assertEqual(len(signes[0]), 2)
        self.assertLessEqual(int(np.abs(reste).max()), 3)
        deux = [[polygone([(12, 25), (15, 25), (15, 31), (12, 31)])], [polygone([(15, 25), (18, 25), (18, 31), (15, 31)])]]
        self.assertEqual([len(s) for s in reprendre_signes(comptes, surs, deux, e, surs)[0]], [1, 1])

    def test_la_rosace_garde_ses_deux_signes_et_retrouve_ses_filets(self):
        global H, L
        h, l, (H, L) = H, L, (90, 90)
        try:
            cote = lambda r: [(45 - r, 45 - r), (45 + r, 45 - r), (45 + r, 45 + r), (45 - r, 45 + r)]
            blancs = [[(12, 12), (12, 44.8), (78, 44.8), (78, 12)], [(12, 45.2), (12, 78), (78, 78), (78, 45.2)]]          # deux jours séparés par un filet
            milieu = [cote(12), cote(9)[::-1], cote(4)]                     # le point du centre est une tache à part
            comptes = compter(points_couverts(*assembler_contours([np.asarray(c, float) for c in (cote(36), *blancs, *milieu)]), H, L)).astype(np.int16)
            surs = np.ones((H, L), bool)
            avant = [[polygone(c) for c in (cote(36), cote(33)[::-1])], [polygone(c) for c in milieu]]                    # le filet manque
            signes, _ = reprendre_signes(comptes, surs, avant, np.zeros((H, L), np.int8), surs)
            self.assertTrue(all(signes))
            reste = np.abs(comptes - rendre([c for s in signes for c in s], 0, 0, H, L))
            self.assertLessEqual(int(reste.max()), 5)
        finally:
            H, L = h, l

    def test_deux_signes_relies_par_un_filet_le_recoivent_et_restent_deux(self):
        gros, petit = [(6, 6), (30, 6), (30, 34), (6, 34)], [(31, 16), (60, 16), (60, 24), (31, 24)]
        filet = [(29.9, 19.6), (31.1, 19.6), (31.1, 20.3), (29.9, 20.3)]
        ajouts = _filets([polygone(c) for c in (gros, petit, filet)], [polygone(gros), polygone(petit)], 0, 0, H, L)
        self.assertEqual(len(ajouts), 1)
        self.assertEqual(self.pire(image(gros, petit, filet), [[polygone(gros), *ajouts], [polygone(petit)]]) <= 2, True)

    def test_un_signe_en_deux_taches_n_en_perd_aucune(self):
        point = [(40, 28), (44, 28), (44, 32), (40, 32)]
        comptes = image(TRAIT, SIGNE, point)
        surs = np.ones((H, L), bool)
        court = [polygone([(8, 10), (24, 11.5), (23, 16.5), (8, 15)]), polygone(point)]            # un seul signe, dont une tache est fausse et l'autre juste
        signes, _ = reprendre_signes(comptes, surs, [court, [polygone(SIGNE)]], np.zeros((H, L), np.int8), surs)
        self.assertLessEqual(self.pire(comptes, signes), 2)
        signes, _ = completer(comptes, [court, [polygone(SIGNE)]], (0, 0, L, H))
        self.assertLessEqual(self.pire(comptes, signes), 2)

    def test_ce_qui_est_juste_n_est_pas_touche(self):
        juste = [[polygone(TRAIT)], [polygone(SIGNE)]]
        signes, n = completer(image(TRAIT, SIGNE), juste, (0, 0, L, H))
        self.assertEqual(n, 0)
        self.assertIs(signes, juste)

    def test_un_trait_qui_sort_de_la_fenetre_est_laisse(self):
        signes, n = completer(image(TRAIT, SIGNE), [[polygone(SIGNE)]], (20, 0, L, H))
        self.assertEqual((n, len(signes)), (0, 1))


if __name__ == "__main__":
    unittest.main()
