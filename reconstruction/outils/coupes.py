"""Limites entre deux couleurs d'un même trait.

L'éditeur a coloré ses lettres en les coupant par des lignes droites, presque toujours verticales (580 limites sur 589 mesurées, au seizième près).
Chaque coupe est donc retrouvée comme une droite, d'après la part de chaque encre lue dans les pixels d'origine. Unité : px d'origine."""
import numpy as np
from numba import njit
from comptes import COTE, lineaire

CONFONDUS = 12          # conditionnement au-delà duquel deux encres et le papier ne se séparent pas
PALE = .6               # part de papier au-delà de laquelle un px n'apprend plus rien
ASSEZ = 6               # px à lire
BON = .1                # part d'encre : écart d'un px bien expliqué par la droite
PART_BONNE = .6         # part des px bien expliqués ; les autres sont des fentes blanches laissées entre deux morceaux
PLAFOND = .15           # au-delà, un px ne pèse pas davantage
DROIT = np.radians(2)   # une coupe à moins de 2 degrés de la verticale est essayée verticale
PRIX_DROIT = .02        # carrés d'écart qu'elle peut y perdre


def parts(pixels, ci, cj, pale=PALE):
    """Part (0..1) de la couleur cj dans l'encre de pixels mêlant ci, cj et un peu de papier ; NaN là où il y a plus de papier que `pale`.

    L'éditeur additionne les encres dans une échelle droite ; son image garde les couleurs au pixel près. Entre noir et gris, le papier ne se distingue pas du gris : il est supposé absent."""
    v, li, lj = (lineaire(np.asarray(c, np.uint8)).astype(float) / 255 for c in (pixels, ci, cj))
    base = np.column_stack([1 - li, lj - li])
    if np.linalg.cond(base) > CONFONDUS:
        t = (v - li) @ (lj - li) / ((lj - li) @ (lj - li))
        return np.clip(t, 0, 1)
    papier, autre = np.linalg.lstsq(base, (v - li).T, rcond=None)[0]
    return np.where(papier < pale, np.clip(autre / np.maximum(1 - papier, .1), 0, 1), np.nan)


def encre(pixels, ci, cj):
    """Part (0..1) d'encre, quelle qu'elle soit, dans des pixels mêlant ci, cj et du papier."""
    v, li, lj = (lineaire(np.asarray(c, np.uint8)).astype(float) / 255 for c in (pixels, ci, cj))
    return np.clip(1 - np.linalg.lstsq(np.column_stack([1 - li, lj - li]), (v - li).T, rcond=None)[0][0], 0, 1)


@njit(cache=True)
def _ecarts(q, t, angle, d):
    c, s, e = np.cos(angle), np.sin(angle), np.empty(len(t))
    for i in range(len(t)):
        n = 0
        for a in range(COTE):
            for b in range(COTE):
                n += (q[i, 0] + (a + .5) / COTE) * c + (q[i, 1] + (b + .5) / COTE) * s > d
        e[i] = n / COTE ** 2 - t[i]
    return e


@njit(cache=True)
def _cout(q, t, angle, d):
    return (np.minimum(np.abs(_ecarts(q, t, angle, d)), PLAFOND) ** 2).sum()


@njit(cache=True)
def _depart(q, t):
    """Meilleure droite d'une grille large : (coût, angle, distance)."""
    mieux = (np.inf, 0.0, 0.0)
    for i in range(48):
        for j in range(-12, 13):
            a, d = i * np.pi / 24, j * .25
            k = _cout(q, t, a, d)
            if k < mieux[0]:
                mieux = (k, a, d)
    return mieux


def droite(pixels, t):
    """(nx, ny, d) de la droite nx.x + ny.y = d au-delà de laquelle règne la seconde couleur, ou None si aucune n'explique ces pixels.

    `pixels` : (n, 2) coins (colonne, rangée) des pixels ; `t` : part de la seconde couleur dans chacun."""
    lus = np.isfinite(t)
    pixels, t = pixels[lus], t[lus]
    if len(t) < ASSEZ:
        return None
    centre = pixels.mean(0) + .5
    q = pixels - centre
    k, a, d = _depart(q, t)

    def affiner(k, a, d, pa):
        pd = .125
        while pd > .01:
            c = min((_cout(q, t, a + i * pa, d + j * pd), a + i * pa, d + j * pd) for i in ((-1, 0, 1) if pa else (0,)) for j in (-1, 0, 1))
            if c[0] < k - 1e-9:
                k, a, d = c
            else:
                pa, pd = pa / 2, pd / 2
        return k, a, d

    k, a, d = affiner(k, a, d, np.pi / 48)
    axe = round(a / (np.pi / 2)) * np.pi / 2
    if abs(a - axe) < DROIT:
        k2, _, d2 = affiner(_cout(q, t, axe, d), axe, d, 0)
        if k2 <= k + PRIX_DROIT:
            a, d = axe, d2
    if np.mean(np.abs(_ecarts(q, t, a, d)) < BON) < PART_BONNE:
        return None
    n = np.round((np.cos(a), np.sin(a)), 12)
    return float(n[0]), float(n[1]), float(d + n @ centre)
