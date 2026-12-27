"""Contrôle de forme des lettres dessinées, indépendant du calcul (rapide/) : ni épine, ni repli, ni boucle.

Rien de cela ne se voit dans les comptes de points quand c'est plus mince que l'espace entre deux points."""
import numpy as np
from numba import njit

PAS = 0.2               # px entre deux points examinés
FENETRE = 3.0           # px le long du trait
VIRAGE_MAX = 4.3        # radians sur cette longueur (un bout de trait : 3,1)
TOUR_MIN = 8.0          # px : le tour d'un très petit creux tourne vite partout
SERRE = 0.12            # px : deux bords d'un même contour ne se touchent pas...
LOIN = (1.0, 14.0)      # ...à cette distance le long du trait


N = 48                  # points par courbe


@njit(cache=True)
def _reguliers(courbes):
    """Points tous les PAS px le long du contour fermé, et sa longueur."""
    total = len(courbes) * N
    p, s = np.empty((total + 1, 2)), np.zeros(total + 1)
    for i in range(len(courbes)):
        for k in range(N):
            t = k / N
            u = 1 - t
            for a in range(2):
                p[i * N + k, a] = u ** 3 * courbes[i, 0, a] + 3 * t * u * u * courbes[i, 1, a] + 3 * t * t * u * courbes[i, 2, a] + t ** 3 * courbes[i, 3, a]
    p[total] = p[0]
    for i in range(total):
        s[i + 1] = s[i] + np.hypot(p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1])
    n = int(np.ceil(s[total] / PAS))
    q, i = np.empty((n, 2)), 0
    for k in range(n):
        x = k * PAS
        while i + 1 < total and s[i + 1] < x:
            i += 1
        f = (x - s[i]) / max(s[i + 1] - s[i], 1e-12)
        for a in range(2):
            q[k, a] = p[i, a] * (1 - f) + p[i + 1, a] * f
    return q, s[total]


@njit(cache=True)
def _virages(p):
    n = len(p)
    a, d, w = np.empty(n), np.empty(n), np.zeros(n)
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        a[i] = np.arctan2(p[j, 1] - p[i, 1], p[j, 0] - p[i, 0])
    for i in range(n):
        x = abs(a[i + 1 if i + 1 < n else 0] - a[i])
        d[i] = min(x, 2 * np.pi - x)
    k = int(FENETRE / PAS)
    for i in range(n):
        for j in range(k):
            w[i] += d[(i + j) % n]
    return w, k


@njit(cache=True)
def _contacts(p):
    """[(rang, distance le long du trait)] : points d'un même contour qui se touchent, un par endroit."""
    n, sortie = len(p), []
    vu = np.zeros(n, np.bool_)
    for e in range(int(LOIN[0] / PAS), min(int(LOIN[1] / PAS), n // 2) + 1):
        for i in range(n):
            j = (i + e) % n
            if not vu[i] and (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 < SERRE ** 2:
                for k in range(i - 15, i + 15 + e):
                    vu[k % n] = True
                sortie.append((i, e * PAS))
    return sortie


def defauts(courbes):
    """[(genre, x, y, mesure)] d'un contour fermé de courbes (k, 4, 2), une entrée par endroit."""
    p, tour = _reguliers(np.asarray(courbes, np.float64))
    n, sortie = len(p), []
    if n < 10:
        return sortie
    if tour > TOUR_MIN:
        w, k = _virages(p)
        while w.max() > VIRAGE_MAX:
            i = int(w.argmax())
            sortie.append(("virage", *p[(i + k // 2) % n], float(w[i])))
            w[np.arange(i - 2 * k, i + 2 * k) % n] = 0
    return sortie + [("contact", *p[i], e) for i, e in _contacts(p)]
