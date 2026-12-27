"""Noeuds de Bézier d'un groupe de signes : premier jeu tiré des contours tracés, puis courbes rendues après ajustement (rapide.py)."""
import numpy as np
from numba import njit
from ajustement import contour_en_cubiques

PAS = 0.5               # px entre deux points du contour de départ
TOLERANCE = 0.8         # px : premier ajustement, volontairement lâche
ANGLE_VIF = 50.0        # degrés
PLI = 0.35              # radians : au-delà, un noeud est un angle vif


@njit(cache=True)
def aire(p):
    s = 0.0
    for i in range(len(p)):
        j = (i + 1) % len(p)
        s += p[i, 0] * p[j, 1] - p[j, 0] * p[i, 1]
    return s / 2


@njit(cache=True)
def equidistants(p, pas):
    """Points équidistants (environ `pas` px) sur le contour fermé p."""
    n = len(p)
    s = np.zeros(n + 1)
    for i in range(n):
        j = (i + 1) % n
        s[i + 1] = s[i] + np.hypot(p[j, 0] - p[i, 0], p[j, 1] - p[i, 1])
    m = max(12, int(round(s[n] / pas)))
    q = np.empty((m, 2))
    i = 0
    for k in range(m):
        x = s[n] * k / m
        while s[i + 1] < x:
            i += 1
        t = (x - s[i]) / max(s[i + 1] - s[i], 1e-12)
        j = (i + 1) % n
        q[k, 0], q[k, 1] = p[i, 0] * (1 - t) + p[j, 0] * t, p[i, 1] * (1 - t) + p[j, 1] * t
    return q


def premiers_noeuds(contours, tol=TOLERANCE):
    """[(sens, noeuds n x 7)] des contours fermés d'un signe ; un trou tourne à l'envers de son contour extérieur, et partage donc son sens."""
    contours = [equidistants(np.asarray(c, np.float64), PAS) for c in contours]
    aires = [aire(c) for c in contours]
    sens, sortie = float(np.sign(aires[int(np.argmax(np.abs(aires)))])), []
    for c in contours:
        q = np.asarray(contour_en_cubiques(c, 1 / PAS, .3, .6, 1.6, ANGLE_VIF, tol))
        p = np.roll(q, 1, 0)
        d, e = q[:, 1] - q[:, 0], p[:, 3] - p[:, 2]
        so, en = np.arctan2(d[:, 1], d[:, 0]), np.arctan2(e[:, 1], e[:, 0])
        pli = np.angle(np.exp(1j * (so - en)))
        vif = np.abs(pli) > PLI
        moyen = en + pli / 2
        sortie.append((sens, np.column_stack([q[:, 0], np.where(vif, so, moyen), np.where(vif, en, moyen), np.maximum(np.hypot(*d.T), .05), np.maximum(np.hypot(*e.T), .05), vif])))
    return sortie


def en_cubiques(n):
    """Courbes (k, 4, 2) d'un contour fermé donné par ses noeuds."""
    s = np.roll(n, -1, 0)
    depart = n[:, :2] + n[:, 4:5] * np.column_stack([np.cos(n[:, 2]), np.sin(n[:, 2])])
    arrivee = s[:, :2] - s[:, 5:6] * np.column_stack([np.cos(s[:, 3]), np.sin(s[:, 3])])
    return np.stack([n[:, :2], depart, arrivee, s[:, :2]], 1)
