"""Dernière passe sur les courbes ajustées : cornes, épines et replis de moins d'un pixel, que les comptes de points tolèrent, sont remplacés par une courbe simple.

Le remplacement doit rester en accord avec l'original : il est refusé s'il coûte aux pixels plus que le virage qu'il supprime (même barème que l'ajustement)."""
from itertools import product
import numpy as np
from comptes import assembler_contours, compter, points_couverts
from contour_sain import FENETRE, defauts, _reguliers, _virages
from trace import polyligne

VIRAGE_VU = 4.6         # radians en 3 px : au-delà, l'endroit est examiné
PRIX = 5.0              # carrés d'écart (en seizièmes) qu'un radian de virage en moins peut coûter
CONTACT = 40.0          # et ce que vaut la disparition d'une épine
ETENDUE = 6             # courbes remplacées à la fois, au plus
POIGNEES = (.6, .85, 1.1, 1.4)
ESSAIS = 3              # passes sur un même contour


def _longueur(c):
    return float(np.hypot(*np.diff(c, axis=0).T).sum())


def _note(contour):
    """(plus fort virage, nombre de contacts) d'un contour."""
    p, tour = _reguliers(contour)
    if len(p) < 10:
        return 0.0, 0
    return (float(_virages(p)[0].max()) if tour > 8 else 0.0), sum(d[0] == "contact" for d in defauts(contour))


def _remplacer(contour, a, n, b1, b2):
    """Contour où les n courbes à partir de a n'en font plus qu'une, de mêmes tangentes aux bouts ; b1, b2 : longueur des poignées, en part de l'habituelle."""
    k = len(contour)
    q = np.roll(contour, -a, 0)
    anciennes, reste = q[:n], q[n:]
    total = np.array([_longueur(c) for c in anciennes])
    d, f = anciennes[0, 1] - anciennes[0, 0], anciennes[-1, 2] - anciennes[-1, 3]
    tiers = total.sum() / 3
    neuve = np.stack([anciennes[0, 0], anciennes[0, 0] + d / max(np.hypot(*d), 1e-9) * tiers * b1,
                      anciennes[-1, 3] + f / max(np.hypot(*f), 1e-9) * tiers * b2, anciennes[-1, 3]])[None]
    return (np.concatenate([neuve, reste]) if n < k else neuve), anciennes, neuve


def _cout(signe, anciennes, neuve, ecarts, vus):
    """Variation de la somme des carrés d'écart si `neuve` remplace `anciennes` (mêmes bouts) dans ce signe."""
    boucle = np.vstack([polyligne(anciennes, 32), polyligne(neuve, 48)[::-1], anciennes[:1, 0]])
    x0, y0 = np.maximum(np.floor(boucle.min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(boucle.max(0)).astype(int) + 1, ecarts.shape[::-1])
    h, l = y1 - y0, x1 - x0
    encre = points_couverts(*assembler_contours([polyligne(c, 24) - (x0, y0) for c in signe]), h, l)
    change = points_couverts(*assembler_contours([boucle - (x0, y0)]), h, l)
    plus = compter(change & (1 - encre)).astype(int) - compter(change & encre)
    z = (slice(y0, y1), slice(x0, x1))
    e = ecarts[z].astype(int)
    return int((((e - plus) ** 2 - e ** 2) * vus[z]).sum()), z, plus


def nettoyer(signes, ecarts, vus):
    """(signes nettoyés, écarts mis à jour, nombre d'endroits repris). `signes` : [[courbes (k, 4, 2)...]...] en px d'origine."""
    signes, ecarts, repris = [list(s) for s in signes], ecarts.copy(), 0
    for signe in signes:
        for r, contour in enumerate(signe):
            for _ in range(ESSAIS):
                virage, contacts = _note(contour)
                if (virage < VIRAGE_VU and not contacts) or len(contour) < 4:
                    break
                lieu = next(((x, y) for genre, x, y, _ in sorted(defauts(contour), key=lambda d: d[0] != "contact")), None)
                if lieu is None:
                    break
                proche = int(np.hypot(*(contour[:, 0] - lieu).T).argmin())
                choix = None
                for n, avant in product(range(2, min(ETENDUE, len(contour) - 2) + 1), range(1, ETENDUE)):
                    if avant > n:
                        continue
                    a = (proche - avant) % len(contour)
                    if sum(_longueur(c) for c in np.roll(contour, -a, 0)[:n]) > 4 * FENETRE + 14 * (contacts > 0):
                        continue
                    for b1, b2 in product(POIGNEES, POIGNEES):
                        essai, anciennes, neuve = _remplacer(contour, a, n, b1, b2)
                        cout, z, plus = _cout(signe, anciennes, neuve, ecarts, vus)
                        if choix is not None and cout - PRIX * virage - CONTACT * contacts >= choix[0]:
                            continue            # même sans plus aucun virage, il ne ferait pas mieux
                        v2, c2 = _note(essai)
                        bilan = cout - PRIX * (virage - v2) - CONTACT * (contacts - c2)
                        if choix is None or bilan < choix[0]:
                            choix = (bilan, essai, z, plus)
                if choix is None or choix[0] > -1:
                    break
                _, contour, z, plus = choix
                signe[r] = contour
                ecarts[z] -= (plus * vus[z]).astype(ecarts.dtype)
                repris += 1
    return signes, ecarts, repris
