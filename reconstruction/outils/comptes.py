"""Rendu exact, au procédé de l'éditeur : chaque pixel de l'original compte combien de ses 4 x 4 points tombent dans l'encre.

Loi des gris relevée sur les pages : encre = 1 - (gris / 255) ** GAMMA, par seizièmes."""
import numpy as np
from numba import njit

COTE = 4                # points par côté de pixel
POINTS = COTE * COTE
GAMMA = 1.775
GRIS_PLEIN = 167.0      # encre pleine des lettres grises


def lineaire(rgb):
    """Image ramenée à l'échelle où les encres s'additionnent (0 à 255)."""
    return np.round(255 * (np.arange(256) / 255) ** GAMMA).astype(np.uint8)[rgb]


def lire_comptes(gris, plein=0.0):
    """(compte 0..16 le plus proche, écart au palier en unités de gris) pour une encre pleine de valeur `plein`."""
    if gris.dtype == np.uint8:                  # image entière : une table suffit
        q, e = lire_comptes(np.arange(256, dtype=np.float32), plein)
        return q[gris], e[gris]
    t = np.arange(POINTS + 1) / POINTS
    paliers = 255 * ((1 - t) + t * (plein / 255) ** GAMMA) ** (1 / GAMMA)
    y = (255.0 ** GAMMA - np.clip(gris, 0, 255).astype(np.float64) ** GAMMA) / (255.0 ** GAMMA - plein ** GAMMA)
    q = np.clip(np.round(y * POINTS), 0, POINTS).astype(np.int16)
    return q, np.abs(paliers[q] - gris)


@njit(cache=True)
def points_couverts(sommets, debuts, h, l):
    """Points 4 x 4 intérieurs (règle paire-impaire) : tableau h*4 x l*4 de 0/1. `debuts` borne les contours fermés dans `sommets`."""
    H, L = h * COTE, l * COTE
    m = np.zeros((H, L + 1), np.uint8)
    for k in range(len(debuts) - 1):
        a, b = debuts[k], debuts[k + 1]
        for i in range(a, b):
            j = i + 1 if i + 1 < b else a
            x0, y0, x1, y1 = sommets[i, 0] * COTE - .5, sommets[i, 1] * COTE - .5, sommets[j, 0] * COTE - .5, sommets[j, 1] * COTE - .5
            if y0 == y1:
                continue
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            p = (x1 - x0) / (y1 - y0)
            for r in range(max(0, int(np.ceil(y0))), min(H, int(np.ceil(y1)))):
                c = int(np.ceil(x0 + (r - y0) * p))
                m[r, min(max(c, 0), L)] ^= 1
    for r in range(H):
        for c in range(1, L):
            m[r, c] ^= m[r, c - 1]
    return m[:, :L]


@njit(cache=True)
def compter(m):
    """Somme des points par pixel."""
    h, l = m.shape[0] // COTE, m.shape[1] // COTE
    q = np.zeros((h, l), np.int16)
    for r in range(m.shape[0]):
        for c in range(m.shape[1]):
            q[r // COTE, c // COTE] += m[r, c]
    return q


def assembler_contours(contours):
    """[(n, 2)...] -> (sommets, debuts) pour `points_couverts`."""
    return np.vstack(contours).astype(np.float64), np.cumsum([0, *map(len, contours)]).astype(np.int64)
