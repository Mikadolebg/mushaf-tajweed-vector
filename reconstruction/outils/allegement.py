"""Range le motif du cadre dans une police commune à tout le livre, pour que les pages s'affichent vite. Les lettres ne passent jamais ici.

Le motif est posé 230 fois par page. En forme PDF, un lecteur relit ses courbes à chaque pose ; en caractère, il les garde en mémoire.
Le corps du caractère est petit (`CORPS`) devant son dessin : les lecteurs gardent l'image toute faite d'un petit caractère, et retracent les grands.
Rien ne change à l'oeil : seul ce qui tombe hors de la boîte visible du motif est ôté, et chaque couleur devient un caractère."""
import re
from collections import namedtuple
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from police_page import CADRATIN

NOM = "Mo"              # forme du motif dans le contenu des pages
CORPS = 1000            # unités du contenu par cadratin : le motif en couvre presque quatre
ARITE = {"m", "l", "c", "h"}
VIDE = 1e-9
BOUT = 1e-7             # une coupe à moins de cette fraction du bout d'une courbe est ce bout
_NOMBRE = re.compile(r"-?\d*\.?\d+$")
_POSE = re.compile(rf"q ([-\d. ]+) cm /{NOM} Do Q")
_SUITE = re.compile(rf"(?:q [-\d. ]+ cm /{NOM} Do Q\s*)+")

Motif = namedtuple("Motif", "couleurs police")          # police : (octets CFF, boîte, nombre de caractères), comme celles des pages


def _corde(a, b):
    return np.array([a, a + (b - a) / 3, a + 2 * (b - a) / 3, b])


def lire(contenu):
    """[(couleur, [contour (k, 4, 2)])] : aplats d'une forme faite de chemins fermés, dans l'ordre où ils sont peints."""
    aplats, pile, contours, couleur, courbes, p, depart = [], [], [], None, [], None, None
    for j in contenu.split():
        if _NOMBRE.match(j):
            pile.append(j)
            continue
        if j == "rg":
            couleur = " ".join([*pile, j])
        elif j in ("f", "f*"):
            aplats.append((couleur, contours))
            contours = []
        elif j not in ARITE:
            raise ValueError(f"opérateur inattendu dans un motif : {j}")
        elif j == "h":
            if np.abs(p - depart).max() > 0:
                courbes.append(_corde(p, depart))
            contours.append(np.array(courbes))
        else:
            v = np.array(pile, float).reshape(-1, 2)
            if j == "m":
                depart, courbes = v[0], []
            else:
                courbes.append(np.vstack([p, v]) if j == "c" else _corde(p, v[0]))
            p = v[-1]
        pile = []
    return aplats


def _morceau(q, a, b):
    """Partie [a, b] d'une cubique, exactement."""
    def pole(*t):
        p = q
        for u in t:
            p = p[:-1] * (1 - u) + p[1:] * u
        return p[0]
    return np.array([pole(a, a, a), pole(a, a, b), pole(a, b, b), pole(b, b, b)])


def _couper(contour, axe, borne, sens):
    """Contour privé de ce qui dépasse la droite `borne` ; il longe la droite à la place. None s'il est tout entier au-delà."""
    morceaux = []
    for q in contour:
        k = np.array([q[0] - borne, 3 * (q[1] - q[0]), 3 * (q[2] - 2 * q[1] + q[0]), q[3] - 3 * q[2] + 3 * q[1] - q[0]])[:, axe]
        racines = np.roots(k[::-1]) if np.abs(k[1:]).max() > VIDE else ()
        t = sorted({0.0, 1.0, *(float(r.real) for r in racines if abs(r.imag) < VIDE and BOUT < r.real < 1 - BOUT)})
        for a, b in zip(t, t[1:]):
            milieu = _morceau(q, (a + b) / 2, (a + b) / 2)[0, axe]
            morceaux.append((sens * (milieu - borne) <= VIDE, _morceau(q, a, b)))
    dedans = [d for d, _ in morceaux]
    if all(dedans) or not any(dedans):
        return contour if any(dedans) else None
    k = next(i for i, d in enumerate(dedans) if d and not dedans[i - 1])       # commence là où le contour rentre
    morceaux, sortie, i = morceaux[k:] + morceaux[:k], [], 0
    while i < len(morceaux):
        j = i
        while j < len(morceaux) and not morceaux[j][0]:
            j += 1
        if j == i:
            sortie.append(morceaux[i][1])
            i += 1
            continue
        a, b = morceaux[i][1][0].copy(), morceaux[j - 1][1][3].copy()
        a[axe] = b[axe] = borne
        sortie.append(_corde(a, b))
        i = j
    return np.array(sortie)


def rogner(contour, boite):
    """Partie visible d'un contour fermé dans `boite`, ou None."""
    x0, y0, x1, y1 = boite
    for axe, borne, sens in ((0, x0, -1), (0, x1, 1), (1, y0, -1), (1, y1, 1)):
        contour = _couper(contour, axe, borne, sens)
        if contour is None:
            return None
    return contour


def _tracer(plume, contour):
    q = np.round(contour).astype(int)
    q[:, 0] = np.roll(q[:, 3], 1, 0)                    # joints exacts après arrondi
    plume.moveTo(tuple(map(int, q[0, 0])))
    for s, r in zip(q, contour):
        if np.abs(r - _corde(r[0], r[3])).max() < .5:    # droite, à l'arrondi près
            plume.lineTo(tuple(map(int, s[3])))
        else:
            plume.curveTo(*(tuple(map(int, v)) for v in s[1:]))
    plume.closePath()


def en_police(contenu, boite):
    """Motif prêt à poser ; `contenu` et `boite` (unités du contenu) sont ceux de la forme PDF."""
    aplats = [(c, [r for q in contours if (r := rogner(q, boite)) is not None]) for c, contours in lire(contenu)]
    noms = [f"g{i}" for i in range(len(aplats))]
    traces = {".notdef": T2CharStringPen(0, None).getCharString()}
    for nom, (_, contours) in zip(noms, aplats):
        plume = T2CharStringPen(CORPS, None)
        for c in contours:
            _tracer(plume, c)
        traces[nom] = plume.getCharString()
    fb = FontBuilder(CORPS, isTTF=False)
    fb.setupGlyphOrder([".notdef", *noms])
    fb.setupCharacterMap({})
    cadre = [int(v) for v in (*np.floor(boite[:2]), *np.ceil(boite[2:]))]
    fb.setupCFF("Motif", {"FontBBox": cadre, "FontMatrix": [1 / CORPS, 0, 0, 1 / CORPS, 0, 0]}, traces, {})
    fb.setupHorizontalMetrics({n: (CORPS, 0) for n in (".notdef", *noms)})
    return Motif(tuple(c for c, _ in aplats), (fb.font["CFF "].compile(fb.font), [v * CADRATIN / CORPS for v in cadre], len(noms)))      # boîte en unités des polices de page


def poser(contenu, motif, police):
    """Contenu de page où chaque suite de motifs est écrite dans la police nommée `police`, couleur après couleur."""
    def ecrire(suite):
        poses = _POSE.findall(suite[0])
        return "\n".join(f"{c} BT /{police} {CORPS} Tf " + " ".join(f"{p} Tm <{i:02x}> Tj" for p in poses) + " ET" for i, c in enumerate(motif.couleurs, 1)) + "\n"
    sortie = _SUITE.sub(ecrire, contenu)
    if f"/{NOM} Do" in sortie:
        raise ValueError("motif posé d'une manière inattendue")
    return sortie
