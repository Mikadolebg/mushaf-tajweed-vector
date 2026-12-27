"""Médaillon de fin de verset : modèle moyen et pose au sous-pixel."""
import cv2
import numpy as np
from canaux import maxi

MARGE = 6
RAYON = 5
TAILLE = (225, 289)                 # largeur, hauteur du champ (marge comprise)
CENTRE, RAYONS = (112, 145), (71, 46)       # ellipse du numéro, exclue du modèle (l'anneau reste entier)


CORPS_MIN = 2.8                     # px : demi-épaisseur minimale d'un chiffre
NOMINAL = (213, 277)                # encre d'un médaillon de taille normale ; certains sont dessinés plus petits


def extrait(rgb, x, y, l=NOMINAL[0], h=NOMINAL[1]):
    """Champ de noirceur 0..1 du médaillon dont l'encre occupe (x, y, l, h), ramené à la taille du modèle."""
    kx, ky = l / NOMINAL[0], h / NOMINAL[1]
    m = np.float32([[kx, 0, x - MARGE * kx + 0.5 * kx - 0.5], [0, ky, y - MARGE * ky + 0.5 * ky - 0.5]])
    z = cv2.warpAffine(rgb, m, TAILLE, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return 1 - maxi(z).astype(np.float32) / 255


def _ellipse():
    m = np.zeros((TAILLE[1], TAILLE[0]), np.uint8)
    cv2.ellipse(m, CENTRE, RAYONS, 0, 0, 360, 1, -1)
    return m > 0


ELLIPSE = _ellipse()


def _sans_chiffres(champ):
    return np.where(ELLIPSE, 0, champ).astype(np.float32)


def _sommet(a, b, c):
    """Position du maximum de la parabole passant par trois valeurs voisines."""
    d = a - 2 * b + c
    return 0.0 if abs(d) < 1e-12 else 0.5 * (a - c) / d


def decalage(modele, champ):
    """(dx, dy) à ajouter au modèle pour le superposer au champ (|d| < RAYON).

    cv2.phaseCorrelate est biaisé (jusqu'à 1,5 px ici) hors tailles DFT optimales : corrélation directe."""
    r = RAYON
    t = _sans_chiffres(modele)[r:-r, r:-r]
    c = cv2.matchTemplate(_sans_chiffres(champ), t, cv2.TM_CCORR_NORMED)
    _, _, _, (x, y) = cv2.minMaxLoc(c)
    if not (0 < x < 2 * r and 0 < y < 2 * r):
        raise ValueError("médaillon hors de portée de l'alignement")
    return (x - r + _sommet(c[y, x - 1], c[y, x], c[y, x + 1]), y - r + _sommet(c[y - 1, x], c[y, x], c[y + 1, x]))


def moyenner(champs, passes=2):
    """Médiane des exemplaires recalés au sous-pixel les uns sur les autres."""
    ref = champs[0]
    for _ in range(passes):
        recales = []
        for c in champs:
            dx, dy = decalage(ref, c)
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            recales.append(cv2.warpAffine(c, m, TAILLE, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
        ref = np.median(np.stack(recales), 0).astype(np.float32)
    return _sans_chiffres(np.clip(ref, 0, 1))


def ressemblance(modele, champ, d):
    """Recouvrement entre l'ornement du modèle et celui de la page, hors numéro."""
    m = _sans_chiffres(cv2.warpAffine(modele, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), TAILLE)) > 0.5
    c = _sans_chiffres(champ) > 0.5
    return float((m & c).sum() / max(1, (m | c).sum()))


def interieur(m):
    """Cavité du médaillon : tout ce que l'anneau et les vagues entourent, jusqu'à leur bord."""
    _, lab = cv2.connectedComponents((m < 0.25).astype(np.uint8), connectivity=4)
    return lab == lab[CENTRE[1], CENTRE[0]]


def numero(modele, champ, d):
    """Champ sans l'ornement : il ne reste que les chiffres (d = décalage du modèle).

    Un nombre à trois chiffres frôle l'anneau : on garde les composantes entières, sans gabarit qui les rognerait."""
    m = _sans_chiffres(cv2.warpAffine(modele, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), TAILLE))
    cavite = interieur(m)
    libre = cavite & ~(cv2.dilate((m > 0.25).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    encre = (libre & (champ > 0.5)).astype(np.uint8)
    nb, lab, st, _ = cv2.connectedComponentsWithStats(encre)
    prof = cv2.distanceTransform(encre, cv2.DIST_L2, 3)
    chiffres = np.zeros_like(encre)
    for i in range(1, nb):
        c = lab == i                    # un liseré de l'ornement est mince ; un chiffre a un corps
        if st[i, cv2.CC_STAT_AREA] >= 60 and prof[c].max() >= CORPS_MIN:
            chiffres[c] = 1
    return np.where(cavite & (cv2.dilate(chiffres, np.ones((5, 5), np.uint8)) > 0), champ, 0).astype(np.float32)
