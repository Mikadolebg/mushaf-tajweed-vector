"""Tests de l'ajustement exact et de la superposition : python -m unittest tests.test_exact"""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACINE / "outils"), str(RACINE)]
import superposer                                                   # noqa: E402
from cadre import BLANC, BLEU, CREME, VERT, trait                   # noqa: E402
from comptes import GAMMA, GRIS_PLEIN, assembler_contours, compter, lineaire, lire_comptes, points_couverts     # noqa: E402
from contour_sain import defauts                                    # noqa: E402
from exactitude import _affiner, comptes_blancs, filets_droits, insister, lire_page       # noqa: E402
from exactitude import REGLAGES                                     # noqa: E402
from interprete import Livre, lettres_posees, rendre_page           # noqa: E402
from pdf import Pdf, couleur, deballer, emballer, rect              # noqa: E402
from police_page import CADRATIN, UNITES, fabriquer                 # noqa: E402


def gris(compte, plein=0.0):
    """Valeur de pixel de l'éditeur pour `compte` points couverts sur 16."""
    t = np.asarray(compte) / 16
    return np.round(255 * ((1 - t) + t * (plein / 255) ** GAMMA) ** (1 / GAMMA)).astype(np.uint8)


def polygone(pts):
    """Courbes (k, 4, 2) des côtés d'un polygone."""
    p = np.asarray(pts, float)
    q = np.roll(p, -1, 0)
    return np.stack([p, p + (q - p) / 3, q - (q - p) / 3, q], 1)


def ellipse(cx, cy, a, b, n=80):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + a * np.cos(t), cy + b * np.sin(t)])


class Comptes(unittest.TestCase):
    def test_chaque_palier_de_gris_est_relu_sans_erreur(self):
        for plein in (0.0, GRIS_PLEIN):
            q, e = lire_comptes(gris(np.arange(17), plein).astype(float), plein)
            self.assertEqual(q.tolist(), list(range(17)))
            self.assertLess(e.max(), 0.51)

    def test_un_rectangle_au_quart_de_pixel(self):
        q = compter(points_couverts(*assembler_contours([np.array([(1.25, 1), (3.5, 1), (3.5, 2.75), (1.25, 2.75)])]), 4, 5))
        self.assertEqual(q.tolist(), [[0] * 5, [0, 12, 16, 8, 0], [0, 9, 12, 6, 0], [0] * 5])

    def test_lettre_grise_et_lettre_noire_voisines(self):
        im = np.full((20, 40, 3), 255, np.uint8)
        im[5:15, 5:15], im[5:15, 25:35] = int(GRIS_PLEIN), 0
        q, _, surs = lire_page(im)
        self.assertTrue((q[5:15, 5:15] == 16).all() and (q[5:15, 25:35] == 16).all() and surs.all())

    def test_blanc_sur_vert(self):
        im = np.full((4, 4, 3), VERT, np.uint8)
        im[1, 1] = 255
        self.assertEqual((comptes_blancs(im)[1, 1], comptes_blancs(im)[0, 0]), (16, 0))


class Ajustement(unittest.TestCase):
    def test_retrouve_une_lettre_a_partir_d_un_trace_decale(self):
        vrai, trou = ellipse(30.3, 25.7, 18, 11), ellipse(30.1, 25.2, 8, 4)[::-1]
        comptes = compter(points_couverts(*assembler_contours([vrai, trou]), 50, 60))
        (courbes,), e, vus = _affiner(comptes, np.ones(comptes.shape, bool), [[vrai + (.3, -.25), trou + (.3, -.25)]], REGLAGES, 2)
        bord = (comptes > 0) & (comptes < 16)
        self.assertEqual(len(courbes), 2)
        self.assertLessEqual(np.abs(e[vus]).max(), 1)
        self.assertLess((e[bord] != 0).mean(), 0.1)
        self.assertEqual([d for c in courbes for d in defauts(c)], [])


def _gpu():
    """Module GPU prêt à servir, ou None (ni carte, ni compilation)."""
    try:
        import rapide_gpu
        rapide_gpu._modules()
        return rapide_gpu
    except (FileNotFoundError, OSError, ImportError):
        return None


@unittest.skipUnless(_gpu(), "pas de carte graphique utilisable")
class CarteGraphique(unittest.TestCase):
    """Le GPU doit tenir les mêmes exigences que le processeur, sur des signes simples, troués, voisins ou allongés."""

    def test_aussi_juste_que_le_processeur(self):
        import rapide
        from noeuds import premiers_noeuds
        groupes = []
        for k in range(24):
            formes = [[ellipse(30 + .37 * k, 26 + .21 * k, 17, 9 + k % 5), ellipse(30 + .37 * k, 26 + .21 * k, 7, 4)[::-1]], [ellipse(62 + .1 * k, 25, 8, 12)]]
            if k % 6 == 0:                              # un long trait : hors des tableaux courants du GPU
                formes = [[np.array([(6, 20), (110, 14 + .3 * k), (111, 20 + .3 * k), (6, 27.0)])]]
            tout = [points_couverts(*assembler_contours(s), 60, 120) for s in formes]
            comptes = compter(np.maximum.reduce(tout))
            contours = [(i, *c) for i, s in enumerate(formes) for c in premiers_noeuds([p + (.25, -.2) for p in s])]
            groupes.append((comptes, np.ones(comptes.shape, bool), contours))
        cpu, gpu = rapide.ajuster_groupes(groupes, REGLAGES), _gpu().ajuster_groupes(groupes, REGLAGES)
        faux = [sum(int((np.abs(e) > 0).sum()) for _, e in r) for r in (cpu, gpu)]
        self.assertLessEqual(max(int(np.abs(e).max()) for _, e in gpu), 2)
        self.assertLessEqual(faux[1], 1.25 * faux[0] + 10)
        self.assertEqual([len(n) for n, _ in gpu], [len(n) for n, _ in cpu])


class Contours(unittest.TestCase):
    def test_une_forme_simple_est_saine(self):
        self.assertEqual(defauts(polygone([(0, 0), (20, 0), (20, 9), (0, 9)])), [])

    def test_epine_et_repli_sont_signales(self):
        epine = defauts(polygone([(0, 0), (9, 0), (9.03, -4), (9.06, 0), (20, 0), (20, 9), (0, 9)]))
        repli = defauts(polygone([(0, 0), (10, 0), (9, -1), (9.5, 1.5), (20, 0), (20, 9), (0, 9)]))
        self.assertTrue(epine and repli)


class Filets(unittest.TestCase):
    def test_filet_vert_lu_au_quart_de_pixel(self):
        lin = lambda c: (np.array(c) / 255) ** GAMMA
        v = np.vstack([lin(CREME)] * 2 + [.75 * lin(CREME) + .25 * lin(VERT)] + [lin(VERT)] * 2 + [lin(BLEU)] * 3)
        d, f, e = trait(255 * v ** (1 / GAMMA), CREME, BLEU)
        self.assertEqual((d, f), (2.75, 5.0))
        self.assertLess(e, 0.01)

    def test_cadre_noir_dont_une_lettre_touche_un_cote(self):
        q = compter(points_couverts(*assembler_contours([np.array([(5.25, 5.5), (45, 5.5), (45, 40.75), (5.25, 40.75)]), np.array([(9, 9), (9, 37.5), (41.5, 37.5), (41.5, 9)])]), 50, 55))
        q[20:24, 9:16] = 16
        self.assertEqual([tuple(map(float, c)) for c in filets_droits(q, (9.3, 9.2, 41.2, 37.2), 3.6)], [(5.25, 9.0), (5.5, 9.0), (45.0, 41.5), (40.75, 37.5)])

    def test_cadre_dont_une_lettre_longe_presque_tout_un_cote(self):
        q = compter(points_couverts(*assembler_contours([np.array([(5.25, 5.5), (45, 5.5), (45, 40.75), (5.25, 40.75)]), np.array([(9, 9), (9, 37.5), (41.5, 37.5), (41.5, 9)])]), 50, 55))
        q[2:6, 12:36] = 16                      # posée sur le haut
        self.assertEqual(tuple(map(float, filets_droits(q, (9.3, 9.2, 41.2, 37.2), 3.6)[1])), (5.5, 9.0))

    def test_une_lettre_coloree_sur_le_filet_ne_compte_pas(self):
        q = compter(points_couverts(*assembler_contours([np.array([(5.25, 5.5), (45, 5.5), (45, 40.75), (5.25, 40.75)]), np.array([(9, 9), (9, 37.5), (41.5, 37.5), (41.5, 9)])]), 50, 55))
        vives = np.zeros(q.shape, bool)
        q[12:30, 4:10], vives[12:30, 4:10] = 3, True
        self.assertEqual(tuple(map(float, filets_droits(q, (9.3, 9.2, 41.2, 37.2), 3.6, vives)[0])), (5.25, 9.0))


class Insister(unittest.TestCase):
    def test_un_mauvais_creux_est_quitte(self):
        vrai, court = (np.array([(6, 6), (x, 8), (x - 1, 20), (8, 18)], float) for x in (30, 25))     # `court` : un bout du trait manque, descente mal finie
        comptes, lus = (compter(points_couverts(*assembler_contours([p]), 28, 38)).astype(np.int16) for p in (vrai, court))
        surs = np.ones(comptes.shape, bool)
        faux = ([[polygone(court)]], (comptes - lus).astype(np.int8), surs)
        courbes, e, _ = insister(comptes, surs, [[vrai]], faux)
        self.assertLessEqual(int(np.abs(e).max()), 1)
        self.assertEqual(len(courbes[0]), 1)

    def test_une_poussiere_ne_cache_pas_un_coin_invente(self):
        vrai, pointu = np.array([(6, 6), (30, 8), (29, 20), (8, 18)], float), np.array([(6, 6), (28, 7.8), (35, 5), (29, 20), (8, 18)], float)
        comptes, lus = (compter(points_couverts(*assembler_contours([p]), 28, 40)).astype(np.int16) for p in (vrai, pointu))
        comptes[7, 33] = 1
        vus = np.ones(comptes.shape, bool)
        vus[5:10, 30:36] = False
        _, e, v = insister(comptes, np.ones(comptes.shape, bool), [[vrai]], ([[polygone(pointu)]], ((comptes - lus) * vus).astype(np.int8), vus))
        self.assertTrue(v[7, 30])
        self.assertLessEqual(int(np.abs(e[:, :31]).max()), 1)

    def test_un_resultat_juste_est_rendu_tel_quel(self):
        vrai = np.array([(6, 6), (30, 8), (29, 20), (8, 18)], float)
        comptes = compter(points_couverts(*assembler_contours([vrai]), 28, 38))
        juste = ([[polygone(vrai)]], np.zeros(comptes.shape, np.int8), np.ones(comptes.shape, bool))
        self.assertIs(insister(comptes, juste[2], [[vrai]], juste), juste)


class PageComplete(unittest.TestCase):
    """Une petite page écrite, relue et superposée : la chaîne entière, hors dessin."""

    def setUp(self):
        self.lettre = [polygone([(40.25, 30.5), (60, 33), (52, 55.75), (38, 50)])]
        donnees, boite = fabriquer([(np.array([50.0, 40.0]), [self.lettre])])
        m = 10 * CADRATIN / UNITES
        contenu = f"{couleur((255, 255, 255))} {rect(0, 0, 100, 80)} f 0 0 0 rg BT /P0 1 Tf {m:.4f} 0 0 {m:.4f} 500 400 Tm <01> Tj ET"
        texte, polices = deballer(emballer(contenu, [(donnees, boite, 1)]))
        self.assertEqual((texte, polices[0][0]), (contenu, donnees))
        pdf = Pdf()
        pdf.page(texte, 100, 80, polices)
        dossier = tempfile.TemporaryDirectory()
        self.addCleanup(dossier.cleanup)
        fichier = Path(dossier.name) / "p.pdf"
        pdf.ecrire(fichier)
        self.livre, self.m = Livre(fichier), np.array([[1.0, 0, 0], [0, 1.0, 0]])
        self.addCleanup(self.livre.pdf._f.close)
        self.addCleanup(self.livre.pdf.m.close)

    def test_le_fichier_rend_exactement_les_memes_points(self):
        attendu = compter(points_couverts(*assembler_contours([self.lettre[0][:, 0]]), 80, 100))
        toile = rendre_page(self.livre, 0, self.m, (80, 100), 80)
        lu = np.round(16 * (1 - toile.lineaire()[..., 0])).astype(int)
        self.assertLessEqual(np.abs(lu - attendu).max(), 1)
        self.assertGreater((lu == attendu).mean(), 0.995)

    def test_les_courbes_relues_sont_a_leur_place(self):
        (c,) = lettres_posees(self.livre, 0, self.m, 80)
        self.assertLess(np.abs(np.sort(c[:, 0], 0) - np.sort(self.lettre[0][:, 0], 0)).max(), 0.02)

    def test_un_signe_manquant_est_une_alerte(self):
        toile = rendre_page(self.livre, 0, self.m, (80, 100), 80)
        original = np.round(255 * toile.lineaire() ** (1 / GAMMA)).astype(np.uint8)
        tout = np.ones((80, 100), bool)
        self.assertEqual(superposer.alertes(superposer.ecart(original, toile), tout, 60), [])
        original[10:14, 70:75] = 0                                   # un point de plus dans l'original
        ((x, y, l, h, bilan),) = superposer.alertes(superposer.ecart(original, toile), tout, 60)
        self.assertEqual((x, y, l, h), (70, 10, 5, 4))
        self.assertAlmostEqual(bilan, -320, delta=2)


class Couleurs(unittest.TestCase):
    def test_echelle_lineaire(self):
        self.assertEqual(lineaire(np.array([0, 255], np.uint8)).tolist(), [0, 255])
        self.assertEqual(int(lineaire(np.array([gris(8)], np.uint8))[0]) // 2 * 2, 128 // 2 * 2)
        self.assertEqual(BLANC, (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
