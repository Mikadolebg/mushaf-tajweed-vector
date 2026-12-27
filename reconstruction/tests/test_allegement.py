"""Le motif du cadre rangé en police : même dessin, lettres intactes."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACINE), str(RACINE / "outils")]
import allegement as A                                  # noqa: E402
from couche_texte import couche                         # noqa: E402
from interprete import Livre, rendre_page               # noqa: E402
from livre_assemble import LivreAssemble                # noqa: E402
from livre_pdf import PdfLivre                          # noqa: E402
from pdf import ECH, Pdf                                # noqa: E402

COTE = 400
RECALAGE = np.array([[1.0, 0, 0], [0, 1.0, 0]])
ROND = "0 0 m 0 552 448 1000 1000 1000 c 1552 1000 2000 552 2000 0 c 2000 -552 1552 -1000 1000 -1000 c 448 -1000 0 -552 0 0 c h"
TROU = "500 0 m 500 -276 724 -500 1000 -500 c 1276 -500 1500 -276 1500 0 c 1500 276 1276 500 1000 500 c 724 500 500 276 500 0 c h"
FORME = f"1 0 0 rg {ROND} {TROU} f* 0 0 1 rg 900 -100 m 1900 -100 l 1900 100 l 900 100 l h f*"
BOITE = (300.0, -800.0, 1700.0, 1200.0)
# poses sans recouvrement : la police peint couleur après couleur, la forme motif après motif
PAGE = "q 1 0 0 1 500 1500 cm /Mo Do Q\nq 1 0 0 -1 500 4200 cm /Mo Do Q\nq 0 1 1 0 3100 200 cm /Mo Do Q\n0 0 0 rg 0 0 100 100 re f"


def rendre(classe):
    """Page de trois motifs, écrite par `classe` puis relue : forme répétée (Pdf) ou police partagée (PdfLivre)."""
    pdf = classe()
    pdf.forme("Mo", FORME, [v / ECH for v in BOITE])
    for _ in range(2):
        if classe is PdfLivre:
            pdf.page_du_livre(PAGE, [], couche([([("\u0628\u0650", COTE / 2, COTE / 4)], COTE / 2)], COTE / 8, ECH), (COTE, COTE))
        else:
            pdf.page(PAGE, COTE, COTE)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.pdf"
        Pdf.ecrire(pdf, f)
        livre = (LivreAssemble if classe is PdfLivre else Livre)(f)
        try:
            return rendre_page(livre, 1, RECALAGE, (COTE, COTE), COTE).lineaire(), f.read_bytes()
        finally:
            livre.pdf.m.close()
            livre.pdf._f.close()


class Motif(unittest.TestCase):
    def test_meme_image_en_police_qu_en_forme(self):
        (avant, _), (apres, fichier) = rendre(Pdf), rendre(PdfLivre)
        self.assertGreater((avant < .5).any(2).sum(), 20000)
        self.assertLess((np.abs(avant - apres).max(2) > 1 / 16 + .01).sum(), 5)
        self.assertEqual(fichier.count(b"/Type1C"), 1)          # une seule police pour les deux pages
        self.assertIn(b"/FontBBox [300 -800 1700 1200]", fichier)       # en millièmes de cadratin : un lecteur peut s'en servir pour couper

    def test_le_caractere_reste_petit_devant_son_dessin(self):
        """Au-delà d'une cinquantaine de px par cadratin, un lecteur retrace les courbes à chaque pose."""
        cadratin_a_l_ecran = A.CORPS / 100 / .448 * 1400 / 3604         # page affichée sur 1400 px
        self.assertLess(cadratin_a_l_ecran, 12)

    def test_le_vrai_motif_garde_ses_couleurs_et_perd_l_invisible(self):
        contenu, boite = json.loads((RACINE / "modeles" / "formes.json").read_text(encoding="utf-8"))["formes"]["Mo"]
        boite = [v * 10 for v in boite]
        aplats, motif = A.lire(contenu), A.en_police(contenu, boite)
        self.assertEqual(motif.couleurs, tuple(c for c, _ in aplats))
        dedans = [r for _, contours in aplats for q in contours if (r := A.rogner(q, boite)) is not None]
        p = np.vstack([q.reshape(-1, 2) for q in dedans])
        self.assertLess(sum(map(len, dedans)), sum(len(q) for _, contours in aplats for q in contours) / 2)
        for q in dedans:                                # contours fermés, sans bout qui dépasse
            np.testing.assert_allclose(q[:, 3], np.roll(q[:, 0], -1, 0), atol=1e-6)
            self.assertTrue((q[:, 0] >= np.array(boite[:2]) - 1e-6).all() and (q[:, 0] <= np.array(boite[2:]) + 1e-6).all())
        self.assertGreater(len(p), 1000)

    def test_contour_tout_dehors_ou_tout_dedans(self):
        rond = A.lire(f"0 0 0 rg {ROND} f")[0][1][0]
        self.assertIsNone(A.rogner(rond, (3000, 0, 4000, 1000)))
        np.testing.assert_array_equal(A.rogner(rond, (-5000, -5000, 5000, 5000)), rond)

    def test_une_pose_inconnue_est_refusee(self):
        with self.assertRaises(ValueError):
            A.poser("/Mo Do", A.en_police(FORME, BOITE), "P0")
        with self.assertRaises(ValueError):
            A.lire("0 0 m 1 1 l S")

    def test_le_reste_de_la_page_est_intact(self):
        motif, lettres = A.en_police(FORME, BOITE), "0 0 0 rg BT\n/P0 1 Tf 7 0 0 7 1 2 Tm <01> Tj\nET"
        self.assertEqual(A.poser(lettres, motif, "P1"), lettres)
        self.assertTrue(A.poser(PAGE + "\n" + lettres, motif, "P1").endswith("0 0 100 100 re f\n" + lettres))


if __name__ == "__main__":
    unittest.main()
