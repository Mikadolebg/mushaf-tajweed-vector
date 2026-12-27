"""Coeur compilé (Numba) du tracé : lissage, angles vifs, ajustement de cubiques (Schneider)."""
import numpy as np
from numba import njit


@njit(cache=True)
def _filtrer(p, k, n):
    m = len(p)
    q = np.zeros_like(p)
    for i in range(m):
        for j in range(-n, n + 1):
            w = k[j + n]
            a = (i + j) % m
            q[i, 0] += w * p[a, 0]
            q[i, 1] += w * p[a, 1]
    return q


@njit(cache=True)
def lisser(p, sigma):
    """Lissage gaussien circulaire (sigma en échantillons), résidu relissé pour ne pas rétrécir."""
    n = int(np.ceil(3 * sigma))
    if n < 1 or len(p) <= 2 * n:
        return p.copy()
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    k /= k.sum()
    q = _filtrer(p, k, n)
    return q + _filtrer(p - q, k, n)


@njit(cache=True)
def coins(p, pas, angle):
    m = len(p)
    dev = np.zeros(m)
    for i in range(m):
        a, b = p[(i - pas) % m] - p[i], p[(i + pas) % m] - p[i]
        d = max(np.hypot(a[0], a[1]) * np.hypot(b[0], b[1]), 1e-9)
        dev[i] = 180 - np.degrees(np.arccos(min(1.0, max(-1.0, (a[0] * b[0] + a[1] * b[1]) / d))))
    sortie = []
    for i in range(m):
        if dev[i] < angle:
            continue
        maxi = True
        for j in range(-pas, pas + 1):
            v = dev[(i + j) % m]
            if v > dev[i] + 1e-9 or (v > dev[i] - 1e-9 and j < 0):     # un seul angle par plateau
                maxi = False
                break
        if maxi:
            sortie.append(i)
    return np.array(sortie, dtype=np.int64) if len(sortie) else np.zeros(0, np.int64)


@njit(cache=True)
def fondre(leger, lisse, co, portee):
    """Contour lissé, sauf près des angles vifs où l'on garde le contour peu lissé."""
    if len(co) == 0:
        return lisse
    m = len(lisse)
    q = np.empty_like(lisse)
    for i in range(m):
        d = m
        for c in co:
            e = abs(i - c)
            d = min(d, e, m - e)
        t = min(1.0, d / portee)
        t = t * t * (3 - 2 * t)
        q[i] = leger[i] * (1 - t) + lisse[i] * t
    return q


@njit(cache=True)
def tendre(base, p, sigma, bas, haut):
    """Efface l'escalier des pixels sur les bords presque droits, sans toucher aux vraies formes.

    L'écart entre `base` et un lissage long (sigma) ne dépasse pas `bas` px sur un escalier ; au-delà de `haut`, c'est un relief de la lettre."""
    m = len(p)
    if m <= 6 * int(np.ceil(sigma)):
        return base
    long_ = lisser(p, sigma)
    e = np.empty(m)
    for i in range(m):
        e[i] = np.hypot(long_[i, 0] - base[i, 0], long_[i, 1] - base[i, 1])
    r = int(np.ceil(sigma))
    w = np.empty((m, 2))
    for i in range(m):
        pic = 0.0
        for j in range(-r, r + 1):
            pic = max(pic, e[(i + j) % m])
        w[i, 0] = w[i, 1] = min(1.0, max(0.0, (haut - pic) / (haut - bas)))
    n = int(np.ceil(1.5 * r))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / (0.5 * r)) ** 2)
    k /= k.sum()
    w = _filtrer(w, k, n)
    q = np.empty_like(base)
    for i in range(m):
        q[i] = base[i] + w[i, 0] * (long_[i] - base[i])
    return q


@njit(cache=True)
def _unite(x, y):
    n = np.hypot(x, y)
    return (x / n, y / n) if n > 1e-9 else (1.0, 0.0)


@njit(cache=True)
def _une_cubique(p, t1x, t1y, t2x, t2y, tol2):
    """(cubique, erreur carrée max, rang du pire point)."""
    n = len(p)
    c = np.empty((4, 2))
    c[0], c[3] = p[0], p[-1]
    corde = np.hypot(p[-1, 0] - p[0, 0], p[-1, 1] - p[0, 1])
    if n < 3:
        c[1, 0], c[1, 1] = p[0, 0] + t1x * corde / 3, p[0, 1] + t1y * corde / 3
        c[2, 0], c[2, 1] = p[-1, 0] + t2x * corde / 3, p[-1, 1] + t2y * corde / 3
        return c, 0.0, 0
    u = np.zeros(n)
    for i in range(1, n):
        u[i] = u[i - 1] + np.hypot(p[i, 0] - p[i - 1, 0], p[i, 1] - p[i - 1, 1])
    long = u[-1]
    u /= long
    pire, rang = 1e30, n // 2
    for _ in range(4):
        c11 = c12 = c22 = x1 = x2 = 0.0
        for i in range(n):
            t, s = u[i], 1 - u[i]
            b0, b1, b2, b3 = s ** 3, 3 * t * s * s, 3 * t * t * s, t ** 3
            a1x, a1y, a2x, a2y = b1 * t1x, b1 * t1y, b2 * t2x, b2 * t2y
            rx = p[i, 0] - (b0 + b1) * p[0, 0] - (b2 + b3) * p[-1, 0]
            ry = p[i, 1] - (b0 + b1) * p[0, 1] - (b2 + b3) * p[-1, 1]
            c11 += a1x * a1x + a1y * a1y; c12 += a1x * a2x + a1y * a2y; c22 += a2x * a2x + a2y * a2y
            x1 += a1x * rx + a1y * ry; x2 += a2x * rx + a2y * ry
        det = c11 * c22 - c12 * c12
        al = be = 0.0
        if abs(det) > 1e-9:
            al, be = (x1 * c22 - x2 * c12) / det, (c11 * x2 - c12 * x1) / det
        if not (1e-3 * long < al < 3 * long and 1e-3 * long < be < 3 * long):
            al = be = max(corde, long * 0.5) / 3
        c[1, 0], c[1, 1] = p[0, 0] + t1x * al, p[0, 1] + t1y * al
        c[2, 0], c[2, 1] = p[-1, 0] + t2x * be, p[-1, 1] + t2y * be
        pire, rang = -1.0, 1
        nv = np.empty(n)
        for i in range(n):
            t, s = u[i], 1 - u[i]
            qx = s ** 3 * c[0, 0] + 3 * t * s * s * c[1, 0] + 3 * t * t * s * c[2, 0] + t ** 3 * c[3, 0] - p[i, 0]
            qy = s ** 3 * c[0, 1] + 3 * t * s * s * c[1, 1] + 3 * t * t * s * c[2, 1] + t ** 3 * c[3, 1] - p[i, 1]
            e = qx * qx + qy * qy
            if e > pire:
                pire, rang = e, i
            dx = 3 * (s * s * (c[1, 0] - c[0, 0]) + 2 * t * s * (c[2, 0] - c[1, 0]) + t * t * (c[3, 0] - c[2, 0]))
            dy = 3 * (s * s * (c[1, 1] - c[0, 1]) + 2 * t * s * (c[2, 1] - c[1, 1]) + t * t * (c[3, 1] - c[2, 1]))
            den = dx * dx + dy * dy
            nv[i] = min(1.0, max(0.0, t - (qx * dx + qy * dy) / den)) if den > 1e-9 else t
        if pire <= tol2:
            break
        monte = True
        for i in range(1, n):
            if nv[i] < nv[i - 1]:
                monte = False
                break
        if not monte:
            break
        u = nv
    return c, pire, rang


@njit(cache=True)
def ajuster(q, t1x, t1y, t2x, t2y, tol):
    """Suite de cubiques passant à moins de `tol` des points q."""
    sortie = []
    pile = [(0, len(q) - 1, t1x, t1y, t2x, t2y)]
    while len(pile):
        a, b, ax, ay, bx, by = pile.pop()
        p = q[a:b + 1]
        c, pire, k = _une_cubique(p, ax, ay, bx, by, tol * tol)
        n = b - a + 1
        if n < 3 or pire <= tol * tol:
            sortie.append(c)
            continue
        k = min(max(k, 1), n - 2)
        g, d = max(0, k - 4), min(n - 1, k + 4)
        cx, cy = _unite(p[g, 0] - p[d, 0], p[g, 1] - p[d, 1])
        pile.append((a + k, b, -cx, -cy, bx, by))
        pile.append((a, a + k, ax, ay, cx, cy))
    res = np.empty((len(sortie), 4, 2))
    for i in range(len(sortie)):
        res[i] = sortie[i]
    return res


@njit(cache=True)
def contour_en_cubiques(p, ech, leger, lissage, pas_coin, angle, tol, tension=0.0, bas=0.8, haut=1.5):
    """p : contour fermé régulièrement échantillonné ; ech : échantillons par px ; tension : voir `tendre` (0 = sans)."""
    n = len(p)
    doux = lisser(p, min(lissage, leger) * ech)
    co = coins(doux, max(3, int(round(pas_coin * ech))), angle)
    lisse = lisser(p, lissage * ech)
    if tension > 0:
        lisse = tendre(lisse, p, tension * ech, bas, haut)
    q = fondre(doux, lisse, co, 2 * lissage * ech)
    ks = co if len(co) else np.array([0], np.int64)
    if len(ks) == 1:
        ks = np.array([ks[0], (ks[0] + n // 2) % n], np.int64)
    coin = np.zeros(n, np.bool_)
    for c in co:
        coin[c] = True
    lots = []
    for i in range(len(ks)):
        a0, a1 = ks[i], ks[(i + 1) % len(ks)]
        m = (a1 - a0) % n
        if m == 0:
            m = n
        s = np.empty((m + 1, 2))
        for j in range(m + 1):
            s[j] = q[(a0 + j) % n]
        e = min(4, m)
        if coin[a0]:
            t1 = _unite(s[e, 0] - s[0, 0], s[e, 1] - s[0, 1])
        else:
            t1 = _unite(q[(a0 + 3) % n, 0] - q[(a0 - 3) % n, 0], q[(a0 + 3) % n, 1] - q[(a0 - 3) % n, 1])
        if coin[a1]:
            t2 = _unite(s[m - e, 0] - s[m, 0], s[m - e, 1] - s[m, 1])
        else:
            t2 = _unite(q[(a1 - 3) % n, 0] - q[(a1 + 3) % n, 0], q[(a1 - 3) % n, 1] - q[(a1 + 3) % n, 1])
        lots.append(ajuster(s, t1[0], t1[1], t2[0], t2[1], tol))
    total = 0
    for x in lots:
        total += len(x)
    res = np.empty((total, 4, 2))
    i = 0
    for x in lots:
        res[i:i + len(x)] = x
        i += len(x)
    return res
