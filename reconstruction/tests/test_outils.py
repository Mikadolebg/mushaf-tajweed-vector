"""Tests rapides, sans le PDF source : python -m unittest discover -s tests"""
import json
import sys
import unittest
import zlib
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACINE / "outils"), str(RACINE)]
import produire                                                       # noqa: E402
from appariement import apparier                                    # noqa: E402
from calage import genre                                            # noqa: E402
from controle import inattendus, manquants, masque_page, meme_lettre, partages   # noqa: E402
from medaillon import TAILLE, decalage, numero                      # noqa: E402
from couleurs import NOMS, PALETTE, _classer_exact, classer, est_grise, regions     # noqa: E402
from decor import carres                                            # noqa: E402
from lettres import couverture                                      # noqa: E402
from glyphes import Contour, decaler, mots_de_page, remplir         # noqa: E402
from morceaux import Trace, transformer                             # noqa: E402
from pdf import Pdf, chemin                                         # noqa: E402
from trace import polyligne, tracer                                 # noqa: E402
from verifier import adoucir, comparer, ecarts_teinte                                       # noqa: E402


def carre(x, y, c):
    p = [(x, y), (x + c, y), (x + c, y + c), (x, y + c)]
    return Contour((("M", p[0]), *(("L", q) for q in p[1:])), np.array(p, float))


def disque(r, cx=50.3, cy=50.3, n=100):
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    return np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1)


class Geometrie(unittest.TestCase):
    def test_remplissage_ne_deborde_pas(self):
        m = remplir([carre(10, 10, 20).pts], (50, 50)) / 255
        self.assertAlmostEqual(m.sum(), 400, delta=12)

    def test_trace_un_cercle_au_dixieme_de_pixel(self):
        q = polyligne(tracer(disque(20))[0])
        r = np.hypot(q[:, 0] - 50.3, q[:, 1] - 50.3)
        self.assertAlmostEqual(r.mean(), 20, delta=0.1)
        self.assertLess(r.std(), 0.2)

    def test_trace_conserve_la_boucle_ouverte(self):
        self.assertEqual(len(tracer(disque(20) - disque(6))), 2)

    def test_amincir_retire_la_meme_epaisseur_de_chaque_cote(self):
        p = decaler(carre(0, 0, 100), 10, False).pts
        np.testing.assert_allclose([p.min(), p.max()], [10, 90])

    def test_amincir_agrandit_les_trous(self):
        p = decaler(carre(0, 0, 100), 10, True).pts
        np.testing.assert_allclose([p.min(), p.max()], [-10, 110])

    def test_transformer_ne_modifie_pas_l_original(self):
        c = carre(0, 0, 10)
        transformer((c,), lambda q: q + 5)
        self.assertEqual(c.pts.min(), 0)


class Couleurs(unittest.TestCase):
    def test_chaque_couleur_nominale_est_reconnue(self):
        im = np.array([list(PALETTE.values())], np.uint8)
        self.assertEqual([NOMS[i] for i in classer(im)[0]], list(NOMS))

    def test_table_rapide_fidele_au_calcul_exact(self):
        im = np.random.default_rng(1).integers(0, 256, (200, 200, 3), dtype=np.uint8)
        self.assertGreater((classer(im) == _classer_exact(im)).mean(), 0.96)

    def test_pixel_neutre_jamais_colore(self):
        im = np.array([[(60, 62, 70), (90, 95, 100), (150, 146, 140)]], np.uint8)
        self.assertEqual([NOMS[i] for i in classer(im)[0]], ["noir", "noir", "gris"])

    def test_signe_gris_net_reconnu(self):
        im = np.full((20, 20, 3), 168, np.uint8)
        im[:2] = im[-2:] = 215                          # bord adouci
        self.assertTrue(est_grise(im, np.ones((20, 20), bool)))

    def test_trait_noir_fin_aux_bords_adoucis_n_est_pas_gris(self):
        im = np.full((6, 60, 3), 160, np.uint8)         # surtout des pixels de bord...
        im[2:4] = 10                                    # ...et un coeur noir
        self.assertFalse(est_grise(im, np.ones((6, 60), bool)))

    def test_lettre_bicolore_decoupee_en_deux(self):
        im = np.full((60, 140, 3), 255, np.uint8)
        im[15:45, 20:70], im[15:45, 70:120] = PALETTE["ghunna"], PALETTE["noir"]
        p = [(20, 15), (120, 15), (120, 45), (20, 45)]
        c = Contour((("M", p[0]), *(("L", q) for q in p[1:])), np.array(p, float))
        self.assertEqual({n for n, _ in regions(im, [c], 1, -1, 0, 0)[0]}, {"ghunna", "noir"})

    @staticmethod
    def _trait_a_trois_encres(jonction):
        """Trait bleu foncé, puis bleu clair, puis noir ; `jonction` px de bleu foncé entre les deux derniers."""
        im = np.full((60, 260, 3), 255, np.uint8)
        im[15:45, 20:80], im[15:45, 80:160], im[15:45, 160:240] = PALETTE["tafkhim"], PALETTE["qalqala"], PALETTE["noir"]
        im[15:45, 160 - jonction:160] = PALETTE["tafkhim"]
        p = [(20, 15), (240, 15), (240, 45), (20, 45)]
        c = Contour((("M", p[0]), *(("L", q) for q in p[1:])), np.array(p, float))
        polys = dict(regions(im, [c], 1, -1, 0, 0)[0])
        return {n: max(int(p[:, 0].max()) for p in ps) for n, ps in polys.items()}

    def test_melange_de_noir_et_de_bleu_clair_n_est_pas_du_bleu_fonce(self):
        droite = self._trait_a_trois_encres(6)
        self.assertEqual(set(droite), {"tafkhim", "qalqala", "noir"})
        self.assertLess(droite["tafkhim"], 90)          # seul le vrai bleu foncé reste

    def test_vrai_bleu_fonce_entre_noir_et_bleu_clair_est_garde(self):
        self.assertGreater(self._trait_a_trois_encres(20)["tafkhim"], 150)


class Controle(unittest.TestCase):
    def setUp(self):
        self.a, self.b = Trace(0, 0, (carre(10, 10, 20),), 1), Trace(0, 1, (carre(60, 60, 8),), 1)

    def test_point_manquant_signale(self):
        encre = masque_page([self.a.contours], (100, 100))
        self.assertEqual([m[:2] for m in manquants([self.a, self.b], encre)], [(0, 1)])

    def test_point_en_trop_signale(self):
        police = masque_page([self.a.contours], (100, 100))
        self.assertEqual([i[0] for i in inattendus([self.a, self.b], police, [])], [1])


    def test_nun_long_ou_court_est_la_meme_lettre(self):
        def nun(droite, largeur, haut=100):
            t = np.linspace(0, np.pi, 40)
            ext, inte = [np.stack([droite - largeur / 2 + (largeur / 2 - e) * np.cos(t), haut + (70 - e) * np.sin(t)], 1) for e in (0, 14)]
            return Trace(0, 0, (Contour((), np.vstack([ext, inte[::-1]])),), 1)
        self.assertTrue(meme_lettre(nun(500, 110), nun(505, 280)))
        self.assertFalse(meme_lettre(nun(500, 110), nun(800, 280)))                 # ailleurs sur la ligne
        self.assertFalse(meme_lettre(nun(500, 110), Trace(0, 0, (carre(395, 105, 105),), 1)))   # autre forme

    def test_point_absent_qui_emprunte_une_lettre_signale(self):
        point_egare = Trace(0, 1, (carre(15, 15, 8),), 1)
        self.assertEqual([p[:2] for p in partages([self.a, point_egare], (100, 100))], [(0, 1)])
        self.assertEqual(partages([self.a, self.b], (100, 100)), [])

    def test_medaillon_aligne_sur_lui_meme_sans_biais(self):
        c = disque(35, 112, 50, 300)[:TAILLE[1], :TAILLE[0]].astype(np.float32)
        np.testing.assert_allclose(decalage(c, c), (0, 0), atol=0.02)
        np.testing.assert_allclose(decalage(c, np.roll(c, 2, 1)), (2, 0), atol=0.05)


class VerificateurAvecErreursVolontaires(unittest.TestCase):
    """Le vérificateur doit refuser chaque faute injectée."""
    ZONE = {"texte": (0, 0, 300, 200)}

    def setUp(self):
        self.o = np.full((200, 300, 3), 255, np.uint8)
        self.o[40:70, 20:120] = PALETTE["noir"]         # lettre
        self.o[40:70, 120:180] = PALETTE["ghunna"]      # suite colorée
        self.o[20:40 - 5, 60:80] = PALETTE["noir"]      # point
        self.o[100:106, 20:120] = PALETTE["madd_246"]   # trait fin
        self.o[100:130, 200:240] = PALETTE["gris"]      # lettre muette

    def ecarts(self, r):
        return " ".join(str(e[1]) for e in comparer(self.o, r, self.ZONE)["ecarts"])

    def test_page_identique_acceptee(self):
        self.assertEqual(self.ecarts(self.o.copy()), "")

    def test_erreurs_encore_vues_apres_adoucissement(self):
        m = np.array([[0.45, 0, 0], [0, 0.45, 0]])
        o = adoucir(self.o, m)
        self.assertEqual(comparer(o, self.o, self.ZONE, adoucir(self.o, m))["ecarts"], [])
        r = self.o.copy(); r[20:35, 60:80] = 255
        self.assertTrue(any(e[1] == "absent" for e in comparer(o, r, self.ZONE, adoucir(r, m))["ecarts"]))

    def test_point_efface(self):
        r = self.o.copy(); r[20:35, 60:80] = 255
        self.assertIn("absent", self.ecarts(r))

    def test_point_ajoute(self):
        r = self.o.copy(); r[80:92, 60:72] = 0
        self.assertIn("ajouté", self.ecarts(r))

    def test_lettre_de_mauvaise_couleur(self):
        r = self.o.copy(); r[40:70, 120:180] = PALETTE["tafkhim"]
        self.assertIn("tafkhim au lieu de ghunna", self.ecarts(r))

    def test_trait_fin_de_couleur_voisine(self):
        r = self.o.copy(); r[100:106, 20:120] = PALETTE["madd_2"]
        self.assertIn("madd_2 au lieu de madd_246", self.ecarts(r))

    def test_partie_coloree_absorbee(self):
        r = self.o.copy(); r[40:70, 120:135] = PALETTE["noir"]
        self.assertIn("noir au lieu de ghunna", self.ecarts(r))

    def test_filet_noir_recouvert_de_vert_vu_par_la_teinte(self):
        o = self.o.copy(); o[150:190, 20:120] = PALETTE["ghunna"]; o[166:174, 20:120] = 0       # anneau noir sur vert
        r = o.copy(); r[166:174, 40:80] = PALETTE["ghunna"]
        self.assertEqual(ecarts_teinte(o, o, 0, 0, 300, 200), [])
        self.assertIn("original", [e[1] for e in ecarts_teinte(o, r, 0, 0, 300, 200)])

    def test_gris_devenu_noir(self):
        r = self.o.copy(); r[100:130, 200:240] = 0
        self.assertIn("noir au lieu de gris", self.ecarts(r))


class Rosettes(unittest.TestCase):
    def test_un_signe_qui_frole_le_medaillon_reste_entier(self):
        from reconstruire import sans_rosettes
        img = np.zeros((400, 400), np.uint8)
        cv2.ellipse(img, (200, 200), (100, 135), 0, 0, 360, 255, 8)         # ornement
        cv2.line(img, (104, 70), (128, 82), 255, 8)                         # signe dans le coin de sa boîte
        signe = np.zeros_like(img); cv2.line(signe, (104, 70), (128, 82), 255, 8)
        reste = sans_rosettes(img, img, [(96, 61, 209, 279)])
        self.assertEqual(int(((signe > 0) & (reste == 0)).sum()), 0)
        self.assertEqual(int(((signe == 0) & (reste > 0)).sum()), 0)


    def test_un_mot_de_la_taille_d_un_medaillon_n_en_est_pas_un(self):
        from reconstruire import rosettes
        img = np.zeros((400, 700), np.uint8)
        cv2.ellipse(img, (150, 200), (103, 134), 0, 0, 360, 255, 8)                             # médaillon : contour fermé
        cv2.polylines(img, [np.array([(640, 70), (440, 180), (560, 250), (440, 330)])], False, 255, 12)      # mot « نكم »
        self.assertEqual([x < 300 for x, *_ in rosettes(img)], [True])

    def test_chiffre_pres_de_l_anneau_reste_entier(self):
        modele = np.zeros((TAILLE[1], TAILLE[0]), np.float32)
        cv2.ellipse(modele, (112, 145), (88, 80), 0, 0, 360, 1, 7)
        champ = modele.copy()
        cv2.line(champ, (165, 105), (178, 125), 1, 12)                      # hors de l'ancienne ellipse du numéro
        chiffre = numero(modele, champ, (0.0, 0.0)) > 0.5
        self.assertGreater(chiffre[95:135, 155:185].sum(), 0.9 * ((champ > 0.5) & (modele < 0.5))[95:135, 155:185].sum())
        self.assertFalse((chiffre & (modele > 0.5)).any())


class Carres(unittest.TestCase):
    def test_cadre_touche_par_une_lettre_et_par_son_signe(self):
        n = np.zeros((200, 200), np.uint8)
        n[60:100, 50:120] = 255; n[68:92, 58:112] = 0                       # cadre 70 x 40, filet de 8
        n[66:80, 80:92] = 255                                               # signe collé au filet
        n[98:180, 100:112] = 255                                            # lettre collée au cadre
        self.assertEqual(carres(n), [(58, 68, 54, 24, 8)])

    def test_une_lettre_large_n_est_pas_un_cadre(self):
        n = np.zeros((200, 200), np.uint8)
        n[60:70, 50:120] = 255; n[60:100, 50:60] = 255; n[90:100, 50:120] = 255
        self.assertEqual(carres(n), [])


    def test_le_coeur_d_une_rosace_n_est_pas_un_cadre(self):
        n = np.zeros((200, 200), np.uint8)
        n[60:130, 50:120] = 255                                             # carré plein percé d'un anneau
        cv2.circle(n, (85, 95), 17, 0, 9)                               # proportions de la rosace du rub‘ (p. 22)
        self.assertEqual(carres(n), [])


    def test_la_fenetre_a_barreaux_du_mihrab_n_est_pas_un_cadre(self):
        n = np.zeros((200, 200), np.uint8)
        n[60:110, 60:64] = 255; n[60:110, 96:100] = 255
        for y in range(60, 110, 9):
            n[y:y + 4, 60:100] = 255
        self.assertEqual(carres(n), [])


    def test_un_reste_de_filet_est_ecarte_mais_jamais_un_signe(self):
        from reconstruire import est_eclat
        cadre = [(100, 100, 55, 55, 8)]
        self.assertTrue(est_eclat((102, 105, 105, 140), cadre))             # le long du bord intérieur gauche
        self.assertTrue(est_eclat((95, 163, 150, 167), cadre))              # sous le carré
        self.assertFalse(est_eclat((110, 110, 145, 135), cadre))            # fatha dans le carré
        self.assertFalse(est_eclat((125, 118, 130, 128), cadre))            # bout de tanwin
        self.assertFalse(est_eclat((300, 100, 303, 140), cadre))            # loin de tout carré


class Retouches(unittest.TestCase):
    def test_une_rayure_est_comblee_sans_toucher_le_reste(self):
        from reconstruire import retoucher
        im = np.full((40, 60, 3), 255, np.uint8); im[5:35, 20:30] = 0
        raye = im.copy(); raye[18:20] = 200
        np.testing.assert_array_equal(retoucher(raye, [{"rangees": [18, 19], "colonnes": [0, 60]}]), im)


class Lissage(unittest.TestCase):
    def test_l_escalier_d_un_trait_presque_droit_est_redresse(self):
        z = np.zeros((220, 90), np.float32)
        for y in range(10, 210):
            x = 25 + 2 * ((y - 10) // 14)                                   # marches de 2 px tous les 14 px
            z[y, x:x + 18] = 1
        ecart = {}
        for tension in (0.0, 7.0):
            q = polyligne(tracer(z, tol=0.45, lissage=2.6, pas_coin=3.5, tension=tension)[0])
            q = q[(q[:, 1] > 45) & (q[:, 1] < 175) & (q[:, 0] < 27 + 2 * (q[:, 1] - 10) / 14 + 4)]
            ecart[tension] = np.std(q[:, 0] - np.polyval(np.polyfit(q[:, 1], q[:, 0], 1), q[:, 1]))
        self.assertLess(ecart[7.0], 0.6 * ecart[0.0])

    def test_un_relief_de_lettre_est_conserve(self):
        z = np.zeros((120, 200), np.float32)
        z[60:80, 10:190] = 1
        cv2.circle(z, (100, 58), 8, 1, -1)                                  # bosse
        q = polyligne(tracer(z, tol=0.45, lissage=2.6, pas_coin=3.5, tension=7.0)[0])
        self.assertAlmostEqual(q[:, 1].min(), 50, delta=1.2)


class Appariement(unittest.TestCase):
    """Un signe attendu, une tache d'encre."""

    def setUp(self):
        self.img = np.zeros((200, 200), np.uint8)
        cv2.line(self.img, (40, 60), (90, 40), 255, 12)                     # fatha
        cv2.circle(self.img, (70, 90), 14, 255, -1)                         # point
        self.fatha = Trace(0, 0, (Contour((), np.array([(37, 55), (88, 34), (93, 45), (42, 66)], float)),), 1)
        t = np.linspace(0, 2 * np.pi, 40)
        self.point = lambda x, y: Trace(0, 1, (Contour((), np.stack([x + 14 * np.cos(t), y + 14 * np.sin(t)], 1)),), 1)

    def test_signe_pose_sur_l_encre_voisine_rejoint_la_sienne(self):
        a, b = apparier(self.img, [self.fatha, self.point(62, 52)])
        self.assertIs(a, self.fatha)
        np.testing.assert_allclose(np.mean([b.boite[:2], b.boite[2:]], 0), (70.5, 90.5), atol=1.5)

    def test_signe_vraiment_absent_n_est_pas_invente(self):
        self.img[70:110] = 0
        _, b = apparier(self.img, [self.fatha, self.point(62, 52)])
        self.assertLess(b.boite[1], 45)                                     # resté en place : le contrôle le signalera

    def test_une_encre_ne_sert_pas_deux_fois(self):
        out = apparier(self.img, [self.point(70, 90), self.point(80, 120)])
        self.assertGreater(out[1].boite[1], 100)


class Examens(unittest.TestCase):
    """Un examen ne vaut que pour l'alerte examinée."""

    def restantes(self, ecarts, flux="d1", rubrique="ecarts"):
        import examens
        f = RACINE / "sortie" / "_examens.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"5": [{"rubrique": rubrique, "type": "original", "boite": [90, 90, 130, 130], "flux": "d1", "motif": "essai"}]}), encoding="utf-8")
        ancien, examens.FICHIER = examens.FICHIER, f
        try:
            return examens.restantes(5, {"flux": flux, "ecarts": ecarts}).get("ecarts", [])
        finally:
            examens.FICHIER = ancien
            f.unlink()

    def test_l_alerte_examinee_est_levee(self):
        self.assertEqual(self.restantes([["teinte", "original", 100, 100, 10, 10, 80]]), [])

    def test_tout_le_reste_demeure(self):
        for e in (["texte", "absent", 100, 100, 10, 10, 80],                # autre type
                  ["teinte", "original", 100, 100, 200, 10, 900],           # déborde de la zone examinée
                  ["texte", "forme", 0.9]):                                 # non localisée
            self.assertEqual(self.restantes([e]), [e])
        e = ["teinte", "original", 100, 100, 10, 10, 80]
        self.assertEqual(self.restantes([e], flux="d2"), [e])             # page redessinée depuis
        self.assertEqual(self.restantes([e], rubrique="presents_mais_inattendus"), [e])


class Production(unittest.TestCase):
    V = {"dessin": "a", "verification": "b", "police": "c"}

    def test_un_controle_plus_strict_repasse_sur_les_pages_conformes(self):
        import produire
        b = {"versions": {**self.V, "verification": "ancienne"}, "ecarts": [], "anomalies": {}, "conforme": True}
        self.assertEqual(produire.a_refaire(b, self.V, True), ["verification"])
        self.assertFalse(produire.conforme(5, b, self.V))

    def test_un_dessin_change_refait_tout(self):
        import produire
        self.assertEqual(produire.a_refaire({"versions": {**self.V, "dessin": "ancien"}}, self.V, True), ["dessin", "verification", "police"])

    def test_un_dessin_refait_a_l_identique_garde_ses_controles(self):
        import produire
        neuf = {"flux": "f", "communes": "c", "lecture": "l", "lettres": "t"}
        ancien = {**neuf, "versions": {**self.V, "dessin": "ancien"}}
        self.assertEqual(produire.acquises(ancien, neuf, self.V), {"verification": "b", "police": "c"})
        self.assertEqual(produire.acquises(ancien, {**neuf, "lecture": "autre"}, self.V), {"verification": "b"})
        self.assertEqual(produire.acquises({**ancien, "versions": {**self.V, "police": "ancienne"}}, neuf, self.V), {"verification": "b"})
        for change in ({**neuf, "flux": "autre"}, {**neuf, "communes": "autres"}):       # seul le décor a changé : les lettres gardent leur contrôle
            self.assertEqual(produire.acquises(ancien, change, self.V), {"police": "c"})
        self.assertEqual(produire.acquises(ancien, {**neuf, "flux": "autre", "lettres": "autres"}, self.V), {})
        self.assertEqual(produire.acquises({**ancien, "echec": "x"}, neuf, self.V), {})

    def test_le_reglage_des_pages_1_et_2_ne_deborde_pas(self):
        import lettres
        import reconstruire_ouverture as O
        avant = lettres.LISSAGE, lettres.TENSION
        with self.assertRaises(ValueError), O.lissage(9, 9):
            raise ValueError
        self.assertEqual((lettres.LISSAGE, lettres.TENSION), avant)


class EncreGrise(unittest.TestCase):
    """L'entre-deux flou de deux traits noirs n'est pas l'encre grise des lettres muettes."""

    @staticmethod
    def image(*bandes):
        z = np.full((60, 80), 255, np.uint8)
        for y0, y1, v in bandes:
            z[y0:y1, 10:70] = v
        return np.dstack([z] * 3)

    def test_un_blanc_etroit_entre_deux_traits_noirs_reste_ouvert(self):
        c = couverture(self.image((10, 25, 0), (25, 28, 150), (28, 45, 0)))
        self.assertLess(c[26, 40], 0.5)
        self.assertEqual(c[15, 40], 1.0)

    def test_une_lettre_grise_est_pleine_meme_au_contact_du_noir(self):
        for bandes in (((10, 22, 168),), ((10, 22, 168), (22, 40, 0))):
            self.assertGreater(couverture(self.image(*bandes))[16, 40], 0.9)

    def test_un_delie_gris_isole_est_garde(self):
        self.assertGreater(couverture(self.image((10, 13, 168)))[11, 40], 0.9)


class Enluminure(unittest.TestCase):
    ROSE, VERT = (250, 200, 225), (0, 150, 63)

    def test_un_filet_mince_garde_sa_couleur(self):
        """Pages 1 et 2 : le rose passe entre un bouton vert et le cadre noir, sur un seul pixel de large."""
        import enluminure as E
        z = np.zeros((60, 60, 3), np.uint8)
        z[:, 20:40] = self.ROSE
        z[20:40, 21:50] = 0
        z[24:36, 24:46] = self.VERT
        idx, noms = E.etiqueter(z), list(E.COULEURS)
        self.assertEqual(noms[idx[30, 20]], "rose")
        self.assertEqual(noms[idx[30, 30]], "vert")

    def test_un_cerne_pale_reste_continu_et_mince(self):
        import enluminure as E
        from dedouble import FIN, reduire
        from finesse import FINESSE
        fin = np.ones((40 * FIN, 60 * FIN), np.float32)
        fin[20 * FIN] = 0                                   # cerne d'un demi-pixel, réduit comme l'a fait l'éditeur
        noir = E.cernes(1 - reduire(fin))[:, 10 * FINESSE:50 * FINESSE] > .5
        self.assertTrue(noir.any(0).all())
        self.assertAlmostEqual(float(noir.sum(0).mean()) / FINESSE, .5, delta=.2)

    def test_les_couleurs_virees_sont_retablies_avec_leur_cerne(self):
        import enluminure as E
        import reconstruire_ouverture as O
        z = np.zeros((60, 80, 3), np.uint8)
        z[:] = E.COULEURS["creme"]
        z[30:50, 10:70] = O.VIREES["bleu"]
        z[40, 10:70] = np.array(O.VIREES["bleu"]) // 2      # cerne pâle
        n = O.couleurs_retablies(z).astype(int)
        self.assertLessEqual(int(np.abs(n[35, 40] - E.COULEURS["bleu"]).max()), 3)
        self.assertLessEqual(int(np.abs(n[40, 40] - np.array(E.COULEURS["bleu"]) // 2).max()), 4)
        self.assertEqual(tuple(n[10, 40]), E.COULEURS["creme"])


class Liseres(unittest.TestCase):
    def test_le_bord_gris_d_un_trait_noir_n_est_pas_une_lettre_grise(self):
        """Page 2, basmala : le bord d'un long trait plat, étalé sur quatre pixels gris."""
        import reconstruire_ouverture as O
        z = np.full((60, 200, 3), 255, np.uint8)
        z[20:24, 10:190] = 130
        z[24:36, 10:190] = 0
        z[45:57, 10:190] = 168                              # une vraie lettre grise
        r = O.sans_liseres(z)
        self.assertEqual(int(r[22, 100].max()), 0)
        self.assertEqual(int(r[50, 100].min()), 168)


class CarrePlein(unittest.TestCase):
    def test_deux_points_larges_ne_sont_pas_des_barreaux(self):
        """p. 360 : les deux points du tâ’ occupent 86 % de la largeur du carré."""
        z = np.zeros((90, 110), np.uint8)
        z[20:66, 20:90] = 255
        z[28:58, 28:82] = 0
        z[34:48, 33:77] = 255                               # les points
        z[48:58, 40:44] = 255                               # ils touchent le filet du bas
        self.assertEqual(len(carres(z)), 1)


class Police(unittest.TestCase):
    def test_page_3_premier_mot_et_medaillon(self):
        mots = mots_de_page(3, [0xFB51, 0xFB5C])
        self.assertEqual(len(mots[0].morceaux), 7)       # إِنَّ : 2 lettres, 1 point, 4 signes
        self.assertEqual([genre(m) for m in mots], ["mot", "medaillon"])


class SortiePdf(unittest.TestCase):
    def test_structure_et_table_des_references(self):
        p, f = Pdf(), RACINE / "sortie" / "_test.pdf"
        f.parent.mkdir(exist_ok=True)
        p.page("0 0 0 rg " + chemin(carre(1, 1, 2).ops) + " f", 10, 10)
        try:
            p.ecrire(f)
            d = f.read_bytes()
        finally:
            f.unlink(missing_ok=True)
        x = int(d.split(b"startxref\n")[1].split()[0])
        for i, ligne in enumerate(d[x:].split(b"\n")[3:3 + 4], 1):
            self.assertTrue(d[int(ligne[:10]):].startswith(b"%d 0 obj" % i))
        flux = d.split(b"stream\n")[1].split(b"\nendstream")[0]
        self.assertIn(b"10 10 m 30 10 l", zlib.decompress(flux))


class EmpreinteDuCalcul(unittest.TestCase):
    """Recompiler le même code ne rend pas les pages périmées ; le changer, si."""

    def setUp(self):
        dll = bytearray(400)
        dll[60:64] = (100).to_bytes(4, "little")
        dll[108:112] = dll[200:204] = b"\x11\x22\x33\x44"          # date, et sa copie
        dll[300:324] = b"RSDS" + bytes(range(1, 21))                 # identifiant et compteur
        self.dll = dll

    def test_date_et_identifiant_sont_ignores(self):
        autre = bytearray(self.dll)
        autre[108:112] = autre[200:204] = b"\x55\x66\x77\x88"
        autre[304:324] = bytes(range(101, 121))
        self.assertEqual(produire.sans_date(bytes(self.dll)), produire.sans_date(bytes(autre)))

    def test_un_changement_de_code_est_vu(self):
        autre = bytearray(self.dll)
        autre[150] ^= 1
        self.assertNotEqual(produire.sans_date(bytes(self.dll)), produire.sans_date(bytes(autre)))


if __name__ == "__main__":
    unittest.main()
