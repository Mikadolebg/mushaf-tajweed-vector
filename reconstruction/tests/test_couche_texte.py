"""Couche de texte invisible : ordre d'écriture, largeurs, découpe des mots, et preuve qu'elle ne se voit pas."""
import re
import sys
import unittest
from io import BytesIO
from pathlib import Path
from fontTools.ttLib import TTFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outils"))
import calage_lettres as C          # noqa: E402
import couche_texte as K            # noqa: E402
import livre_assemble as L          # noqa: E402
import texte_coran as T             # noqa: E402
import texte_page as X              # noqa: E402

BISMI = "\u0628\u0650\u0633\u0652\u0645\u0650"


def poser(texte, droite=3000, largeur=100):
    """Texte posé lettre par lettre, de droite à gauche."""
    return [(g, droite - i * largeur, droite - (i + 1) * largeur) for i, g in enumerate(K.grappes(texte))]


def relire(operateurs):
    """[(x, [(largeur, code)])] des morceaux écrits, dans l'ordre du flux."""
    sortie = []
    for x, chaine in re.findall(r"1 0 0 -1 (\d+) \d+ Tm \(((?:[^\\()]|\\.)*)\) Tj", operateurs, re.S):
        o = [ord(c) for c in re.sub(r"\\(.)", lambda m: "\r" if m[1] == "r" else m[1], chaine, flags=re.S)]
        sortie.append((int(x), list(zip(o[::2], o[1::2]))))
    return sortie


class Couche(unittest.TestCase):
    def test_une_lettre_garde_son_tashkil(self):
        self.assertEqual(K.grappes(BISMI), ["\u0628\u0650", "\u0633\u0652", "\u0645\u0650"])

    def test_les_lettres_sont_ecrites_de_gauche_a_droite(self):
        (_, corps), (_, fin) = relire(K.ligne_pdf(poser(BISMI), 500, 330, 10))
        self.assertEqual([chr(0x600 + c) for _, c in corps], ["\u0645", "\u0652", "\u0633", "\u0650", "\u0628"])
        self.assertEqual([chr(0x600 + c) for _, c in fin], ["\u0650"])          # tashkîl final de la ligne, à part

    def test_deux_signes_d_une_lettre_gardent_leur_ordre(self):
        lettre = "\u0644\u0651\u064e\u0627"                                     # lâm, chadda, fatha, alif
        codes = [chr(0x600 + c) for _, m in relire(K.ligne_pdf(poser(lettre), 500, 330, 10)) for _, c in m]
        self.assertEqual(codes, ["\u0627", "\u0651", "\u064e", "\u0644"])

    def test_un_nombre_se_lit_de_gauche_a_droite(self):
        ligne = [("\ufd3f", 3000, 2950), ("\u0661\u0662", 2950, 2850), ("\ufd3e", 2850, 2800)]
        codes = [c for _, m in relire(K.ligne_pdf(ligne, 500, 330, 10)) for _, c in m]
        self.assertEqual(codes, [K.SPECIAUX["\ufd3e"], 0x61, 0x62, K.SPECIAUX["\ufd3f"]])

    def test_les_arrondis_ne_s_accumulent_pas(self):
        cran, ligne = 330 * K.PAS / 1000, poser("\u0628" * 25, largeur=101.3)
        total = sum(w for _, w, _ in K._coder(ligne, cran)) * cran
        self.assertLess(abs(total - 25 * 101.3), cran)

    def test_un_caractere_inconnu_est_refuse(self):
        with self.assertRaises(ValueError):
            K.code("A")

    def test_l_espace_change_apres_un_tashkil_qui_n_ouvre_pas_de_morceau(self):
        ligne = [("\u0628\u0650", 3000, 2900), (" ", 2900, 2500), ("\u0628", 2500, 2400)]
        for coupes, code in (((), K.CODE_SERREE), ({0}, K.SPECIAUX[" "])):
            _, _, ((largeur, vu), avance, _), _ = K._coder(ligne, 4, coupes)
            self.assertEqual(vu, code)
            self.assertTrue(K.ESPACE[0] <= avance <= K.ESPACE[1] if coupes else abs(avance * K.PAS - K.SERREE) < 1e-9)


class Zones(unittest.TestCase):
    def test_la_police_garde_la_place_de_chaque_zone(self):
        """Sans le bon retrait à gauche, un lecteur recale la zone de la lettre sur celle de son tashkîl."""
        f = TTFont(BytesIO(K.fichier_police()))
        lettre, signe = (f["glyf"][f.getGlyphOrder()[K._rang_glyphe(cid)]] for cid in ((50 + K.SUIVIE) << 8 | 0x28, 50 << 8 | 0x4E))
        self.assertEqual((lettre.xMin, lettre.xMax), (round(50 * K.PAS * (1 - K.PART)), 50 * K.PAS))
        self.assertEqual((signe.xMin, signe.xMax), (0, K.PAS + round(50 * K.PAS * (1 - K.PART))))
        self.assertTrue(all(f["hmtx"][n][1] == f["glyf"][n].xMin for n in f.getGlyphOrder()))


class Invisible(unittest.TestCase):
    def setUp(self):
        self.flux = f"q 0.1 0 0 -0.1 0 5904 cm\n{K.couche([(poser(BISMI), 500)], 330, 10)}\nQ".encode("latin1")

    def test_le_texte_invisible_est_reconnu(self):
        self.assertTrue(L._TEXTE.fullmatch(self.flux))

    def test_un_texte_visible_ou_un_trait_est_refuse(self):
        for a, b in ((b"3 Tr", b"0 Tr"), (b"ET Q", b"0 0 10 10 re f ET Q"), (b"ET Q", b"0 Tr ET Q")):
            self.assertFalse(L._TEXTE.fullmatch(self.flux.replace(a, b, 1)))


class Texte(unittest.TestCase):
    def test_le_coran_est_entier(self):
        v = T.versets()
        self.assertEqual((len(v), sum(map(len, v.values()))), (T.VERSETS, T.MOTS))

    def test_les_deux_sources_ont_les_memes_lettres(self):
        """Deux mots seulement : la hamza y est notée autrement."""
        self.assertEqual([k for k, m in T.versets().items() for a, b in m if T.lettres(a) != T.lettres(b)], [(2, 72), (17, 7)])

    def test_la_basmala_n_est_pas_dans_le_premier_verset(self):
        self.assertEqual(len(T.versets()[2, 1]), 1)
        self.assertEqual(len(T.versets()[1, 1]), 4)


    def test_chaque_sourate_garde_sa_basmala(self):
        """Celles des sourates 95 et 97 portent une chadda sur le bâ', dans Tanzil comme sur la page imprimée."""
        avec = [s for s in range(2, 115) if s != 9 and "\u0651" in T.basmala(s)[0][0]]
        self.assertEqual(avec, [95, 97])
        self.assertRaises(ValueError, T.basmala, 9)


class Calage(unittest.TestCase):
    def test_un_mot_se_retrouve_lui_meme(self):
        mot = T.versets()[1, 2][3]
        contours, places, _ = C._ecrire([mot[1]])
        (lettres,), cout = C.caler(contours, [mot])
        self.assertEqual("".join(g for g, *_ in lettres), mot[0])
        self.assertLess(cout, 1e-6)
        attendues = [places[k] for k in sorted(places)]
        for (_, _, limite), (gauche, _), (_, droite) in zip(lettres, attendues, attendues[1:]):
            self.assertLess(abs(limite - (gauche + droite) / 2), C.COLONNE)

    def test_les_lettres_se_suivent(self):
        mots = T.versets()[1, 2]
        contours, _, _ = C._ecrire([m for _, m in mots])
        x = [v for lettres in C.caler(contours, mots)[0] for _, d, g in lettres for v in (d, g)]
        self.assertEqual(x, sorted(x, reverse=True))


class Composition(unittest.TestCase):
    def test_un_grand_blanc_revient_au_mot_qui_precede(self):
        a, b = [["\u0628\u0650", 3000, 2900]], [["\u0628", 2500, 2400]]
        (_, _, gauche), (espace, d, g), (_, droite, _) = X.composer([["mot", 1, 1, 1, a], ["mot", 1, 1, 2, b]])
        self.assertEqual((espace, gauche, g), (" ", d, droite))
        self.assertLess(droite - 2500, X.ESPACE)

    def test_deux_mots_qui_se_chevauchent_gardent_leurs_lettres(self):
        a, b = [["\u0628", 3000, 2900]], [["\u0628", 2960, 2890]]
        lettres = X.composer([["mot", 1, 1, 1, a], ["mot", 1, 1, 2, b]])
        self.assertTrue(all(d - g > 0 for _, d, g in lettres[1:]))


if __name__ == "__main__":
    unittest.main()
