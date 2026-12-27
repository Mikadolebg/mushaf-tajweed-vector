"""Contours exacts : la courbe la plus régulière qui redonne, pixel par pixel, les comptes de points de l'éditeur.

Chaque contour part du tracé et se déplace le long de ses normales. Une force par pixel (multiplicateur) monte tant que le compte diffère, et se relâche
quand il est bon ; une pénalité sur la variation de courbure, levée aux angles vifs, garde le trait lisse partout où les pixels ne disent rien."""
import numpy as np
from numba import njit
from comptes import COTE, POINTS, assembler_contours, compter, points_couverts

PAS = 0.5               # px entre deux points du contour
RIGIDITE = 0.05         # poids de la régularité
ANGLE = 0.10            # variation de courbure (px) au-delà de laquelle un angle est tenu pour voulu
AMORTI = 4.0            # retenue sur chaque pas
FIGE = 40.0             # retenue hors du domaine : le tracé d'origine y est gardé
GAIN = 0.5              # montée de la force sur un pixel faux
FORCE_MAX = 1.5
RELACHE = 0.93          # part de la force gardée à chaque tour sur un pixel juste
PAS_MAX = 0.3           # px par tour
TOURS = 60
PATIENCE = 25           # tours sans progrès avant d'arrêter
APRES = 8               # tours de lissage une fois tous les pixels justes
DEMI = 8                # demi-largeur de bande du système


@njit(cache=True)
def _normales(p, sens):
    n = len(p)
    q = np.empty_like(p)
    for i in range(n):
        a, b = p[i - 1], p[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        r = max(np.hypot(dx, dy), 1e-9)
        q[i, 0], q[i, 1] = sens * dy / r, -sens * dx / r
    return q


@njit(cache=True)
def aire(p):
    s = 0.0
    n = len(p)
    for i in range(n):
        j = (i + 1) % n
        s += p[i, 0] * p[j, 1] - p[j, 0] * p[i, 1]
    return s / 2


@njit(cache=True)
def _pas(p, sens, force, ecart, domaine, rigidite, angle, amorti):
    """Déplacements normaux d'un contour pour un tour (système en bande cyclique, résolu avec recouvrement)."""
    n = len(p)
    N = _normales(p, sens)
    B = np.zeros((n, 2 * DEMI + 1))         # B[i, DEMI + k] = coefficient (i, i + k)
    g = np.zeros(n)
    # régularité : différence troisième, projetée sur la normale
    c = (-1.0, 3.0, -3.0, 1.0)
    d3 = np.empty((n, 2))
    for i in range(n):
        for a in range(2):
            d3[i, a] = sum([c[k] * p[(i + k) % n, a] for k in range(4)])
    for i in range(n):
        w = 0.0
        for k in range(-1, 2):
            w = max(w, d3[(i + k) % n, 0] ** 2 + d3[(i + k) % n, 1] ** 2)
        w = rigidite / (1 + w / angle ** 2)
        for u in range(4):
            iu = (i + u) % n
            g[iu] -= w * c[u] * (N[iu, 0] * d3[i, 0] + N[iu, 1] * d3[i, 1])
            for v in range(4):
                iv = (i + v) % n
                B[iu, DEMI + v - u] += w * c[u] * c[v] * (N[iu, 0] * N[iv, 0] + N[iu, 1] * N[iv, 1])
    # données : longueur de contour passant dans chaque pixel, répartie sur les deux points voisins
    h, l = force.shape
    S = 4
    for i in range(n):
        j = (i + 1) % n
        ds = np.hypot(p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]) / S
        for s in range(S):
            t = (s + .5) / S
            x, y = int(np.floor(p[i, 0] * (1 - t) + p[j, 0] * t)), int(np.floor(p[i, 1] * (1 - t) + p[j, 1] * t))
            dedans = 0 <= x < l and 0 <= y < h and domaine[y, x]
            f = (force[y, x] + ecart[y, x]) * ds if dedans else 0.0
            g[i] += (1 - t) * f
            g[j] += t * f
            r = (amorti if dedans else FIGE) * ds
            B[i, DEMI] += r * (1 - t) ** 2
            B[j, DEMI] += r * t * t
            B[i, DEMI + 1] += r * t * (1 - t)
            B[j, DEMI - 1] += r * t * (1 - t)
    for i in range(n):
        B[i, DEMI] += 1e-3
    # bande cyclique : on déroule avec un recouvrement
    R = min(60, n)
    m = n + 2 * R
    D = np.zeros((m, DEMI + 1))
    z = np.empty(m)
    for a in range(m):
        i = (a - R) % n
        z[a] = g[i]
        for k in range(DEMI + 1):
            D[a, k] = B[i, DEMI + k] if a + k < m else 0.0
    for a in range(m):                      # Cholesky en bande (triangle supérieur)
        v = D[a, 0]
        for k in range(1, DEMI + 1):
            if a + k >= m:
                break
            q = D[a, k] / v
            if q != 0:
                for r in range(k, DEMI + 1):
                    if a + r < m:
                        D[a + k, r - k] -= q * D[a, r]
                z[a + k] -= q * z[a]
    for a in range(m - 1, -1, -1):
        s = z[a]
        for k in range(1, DEMI + 1):
            if a + k < m:
                s -= D[a, k] * z[a + k]
        z[a] = s / D[a, 0]
    return z[R:R + n].copy(), N


@njit(cache=True)
def _compter_groupe(p, debuts, signe, h, l):
    """Comptes 0..16 de l'encre réunie des signes : chaque signe suit la règle paire-impaire, puis les signes s'ajoutent."""
    acc = np.zeros((h * COTE, l * COTE), np.uint8)
    k = 0
    while k < len(signe):
        f = k
        while f < len(signe) and signe[f] == signe[k]:
            f += 1
        a, b = debuts[k], debuts[f]
        x0, y0 = int(max(0.0, np.floor(p[a:b, 0].min()))), int(max(0.0, np.floor(p[a:b, 1].min())))
        x1, y1 = int(min(float(l), np.ceil(p[a:b, 0].max()) + 1)), int(min(float(h), np.ceil(p[a:b, 1].max()) + 1))
        if x1 > x0 and y1 > y0:
            q = p[a:b].copy()
            q[:, 0] -= x0
            q[:, 1] -= y0
            m = points_couverts(q, debuts[k:f + 1] - a, y1 - y0, x1 - x0)
            for r in range(m.shape[0]):
                for c in range(m.shape[1]):
                    acc[y0 * COTE + r, x0 * COTE + c] |= m[r, c]
        k = f
    return compter(acc)


@njit(cache=True)
def _equidistants(p, m):
    """m points équidistants sur le contour fermé p."""
    n = len(p)
    s = np.empty(n + 1)
    s[0] = 0
    for i in range(n):
        j = (i + 1) % n
        s[i + 1] = s[i] + np.hypot(p[j, 0] - p[i, 0], p[j, 1] - p[i, 1])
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


@njit(cache=True)
def _boucle(p, debuts, signe, sens, cible, domaine, tours, rigidite, angle, amorti, gain, relache):
    h, l = cible.shape
    force, ecart = np.zeros((h, l)), np.zeros((h, l))
    mieux, garde, restant = 1 << 60, p.copy(), 0
    calme = dernier = 0
    for t in range(tours + 1):
        q = _compter_groupe(p, debuts, signe, h, l)
        cout = faux = 0
        for y in range(h):
            for x in range(l):
                e = int(cible[y, x]) - int(q[y, x]) if domaine[y, x] else 0
                ecart[y, x] = e / POINTS
                if e != 0:
                    cout += abs(e)
                    faux += 1
                    force[y, x] = min(FORCE_MAX, max(-FORCE_MAX, force[y, x] + gain * e / POINTS))
                else:
                    force[y, x] *= relache
        if cout < mieux:
            dernier = t
        if cout <= mieux:
            mieux, restant = cout, faux
            garde[:] = p
        calme = calme + 1 if cout == 0 else calme
        if t == tours or calme >= APRES or t - dernier > PATIENCE:
            break
        for k in range(len(debuts) - 1):
            a, b = debuts[k], debuts[k + 1]
            d, N = _pas(p[a:b], sens[k], force, ecart, domaine, rigidite, angle, amorti)
            q2 = p[a:b].copy()
            for i in range(b - a):
                v = min(PAS_MAX, max(-PAS_MAX, d[i]))
                q2[i, 0] += v * N[i, 0]
                q2[i, 1] += v * N[i, 1]
            p[a:b] = _equidistants(q2, b - a)
    return garde, mieux, restant


def affiner(signes, cible, domaine, tours=TOURS, rigidite=RIGIDITE, angle=ANGLE, amorti=AMORTI, gain=GAIN, relache=RELACHE):
    """(signes affinés, somme des écarts, pixels encore faux) pour un groupe de signes voisins [[contour...]...], en px de `cible` (comptes 0..16)."""
    P, sens, signe = [], [], []
    for i, contours in enumerate(signes):
        C = [np.asarray(c, np.float64) for c in contours]
        A = [aire(c) for c in C]
        ext = np.sign(A[int(np.argmax(np.abs(A)))])         # un trou tourne à l'envers de son contour extérieur : sa normale aussi
        for c in C:
            P.append(_equidistants(c, max(12, int(round(np.hypot(*(np.roll(c, -1, 0) - c).T).sum() / PAS)))))
            sens.append(float(ext))
            signe.append(i)
    sommets, debuts = assembler_contours(P)
    q, cout, faux = _boucle(sommets, debuts, np.array(signe), np.array(sens), cible.astype(np.int64), domaine, tours, rigidite, angle, amorti, gain, relache)
    sortie = [[] for _ in signes]
    for k, i in enumerate(signe):
        sortie[i].append(q[debuts[k]:debuts[k + 1]])
    return sortie, cout, faux
