"""Lettres d'une page rangées dans des polices CFF propres à la page : courbes exactes, bien plus légères qu'en chemins PDF.

Un glyphe réunit les signes d'une même couleur dans une case de la page : leurs places relatives ne dépendent ainsi d'aucun arrondi d'affichage."""
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen

UNITES = 48             # par px d'origine
CADRATIN = 16384        # unités : un glyphe y tient presque en entier, l'arrondi d'échelle de certains lecteurs reste invisible
CASE = (200.0, 90.0)    # px d'origine
LIMITE = 32000          # unités : coordonnées admises par le format
PAR_POLICE = 250        # glyphes : un octet par code


def cases(signes):
    """{clé de case: rangs} : `signes` = [(couleur, courbes [contour (k, 4, 2)...])]."""
    groupes = {}
    for i, (couleur, contours) in enumerate(signes):
        p = np.vstack([c.reshape(-1, 2) for c in contours])
        milieu = (p.min(0) + p.max(0)) / 2
        groupes.setdefault((couleur, *(int(v) for v in milieu // CASE)), []).append(i)
    return groupes


def _dessiner(plume, contours, origine):
    for c in contours:
        q = np.round((c - origine) * UNITES).astype(int)
        q[:, 0] = np.roll(q[:, 3], 1, 0)            # joints exacts après arrondi
        if np.abs(q).max() > LIMITE:
            raise ValueError("signe trop grand pour un glyphe")
        plume.moveTo(tuple(map(int, q[0, 0])))
        for s in q:
            plume.curveTo(*(tuple(map(int, v)) for v in s[1:]))
        plume.closePath()


def fabriquer(glyphes):
    """Octets CFF d'une police dont le glyphe g<i> (code i + 1) contient `glyphes[i]` = (origine, [contours de chaque signe])."""
    noms, chaines, boites = [".notdef"], {".notdef": T2CharStringPen(0, None).getCharString()}, []
    for i, (origine, signes) in enumerate(glyphes):
        plume, nom = T2CharStringPen(CADRATIN, None), f"g{i}"
        for contours in signes:
            _dessiner(plume, contours, origine)
            p = (np.vstack([c.reshape(-1, 2) for c in contours]) - origine) * UNITES
            boites.append((*p.min(0), *p.max(0)))
        noms.append(nom)
        chaines[nom] = plume.getCharString()
    b = np.array(boites)
    boite = [int(v) for v in (*np.floor(b[:, :2].min(0)), *np.ceil(b[:, 2:].max(0)))]
    fb = FontBuilder(CADRATIN, isTTF=False)
    fb.setupGlyphOrder(noms)
    fb.setupCharacterMap({})
    fb.setupCFF("Lettres", {"FontBBox": boite, "FontMatrix": [1 / CADRATIN, 0, 0, 1 / CADRATIN, 0, 0]}, chaines, {})
    fb.setupHorizontalMetrics({n: (CADRATIN, 0) for n in noms})
    return fb.font["CFF "].compile(fb.font), boite
