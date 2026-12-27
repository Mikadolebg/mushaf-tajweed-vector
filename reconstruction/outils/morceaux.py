"""Ajustement final de chaque morceau (lettre, point, signe) en pixels de page."""
from dataclasses import dataclass
import cv2
import numpy as np
from glyphes import Contour, remplir

IOU_BON = 0.72
TRANSITION = 24.0       # px sur lesquels un trait de liaison est raccourci/allongé


@dataclass(frozen=True)
class Trace:
    mot: int
    rang: int
    contours: tuple     # Contour en px page (y vers le bas)
    iou: float
    note: str = ""

    @property
    def boite(self):
        p = np.vstack([c.pts for c in self.contours])
        return (*p.min(0), *p.max(0))


def transformer(contours, f):
    """Applique f((n,2)->(n,2)) aux polylignes. La police ne sert qu'au contrôle : ses courbes ne sont pas conservées."""
    return tuple(Contour((), f(c.pts)) for c in contours)


def en_page(p):
    """Contours d'une pose, morceau par morceau."""
    for g, (dx, dy) in zip(p.mot.morceaux, p.decalages):
        yield transformer(g, lambda q: q * (p.sx, -p.sy) + (p.tx + dx, p.ty + dy))


def fenetre(contours, marge, forme):
    q = np.vstack([c.pts for c in contours])
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - marge, 0)
    x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + marge, (forme[1], forme[0]))
    return int(x0), int(y0), int(x1), int(y1)


def masque(contours, f, k=4):
    x0, y0, x1, y1 = f
    return remplir([c.pts - (x0, y0) for c in contours], (y1 - y0, x1 - x0), k)


def iou(m, z):
    """Recouvrement local : l'encre comptée est celle à moins de 9 px du morceau."""
    a = m > 127
    pres = cv2.dilate(m, np.ones((19, 19), np.uint8)) > 127
    b = (z > 127) & pres
    return float((a & b).sum() / max(1, (a | b).sum()))


def raccourcir(contours, encre):
    """Cherche la coupe (xc, d) : un côté est translaté de d, le trait de liaison absorbe."""
    f = fenetre(contours, 50, encre.shape)
    z = encre[f[1]:f[3], f[0]:f[2]]
    q = np.vstack([c.pts for c in contours])
    x0, x1 = q[:, 0].min(), q[:, 0].max()
    def essai(xc, d, g):
        def w(p):
            r = np.clip((p[:, 0] - xc) / max(TRANSITION, 1.8 * abs(d)) + 0.5, 0, 1)      # jamais de repli du trait sur lui-même
            return np.stack([p[:, 0] + g + r * d, p[:, 1]], 1)
        t = transformer(contours, w)
        return iou(masque(t, f, 2), z), t
    meilleur = (iou(masque(contours, f, 2), z), contours, 0.0)
    for xc in np.arange(x0 + 15, x1 - 10, 15):
        for d in range(-40, 41, 8):
            for g in ((0, -d) if d else (0,)):
                v, t = essai(xc, d, g)
                if v > meilleur[0]:
                    meilleur = (v, t, (xc, d, g))
    if meilleur[2]:
        xc, d, g = meilleur[2]
        for dd in range(-6, 7, 2):
            for gg in range(-6, 7, 2):
                v, t = essai(xc, d + dd, g + gg)
                if v > meilleur[0]:
                    meilleur = (v, t, (xc, d + dd, g + gg))
    return meilleur


def reduire_dans(contours, encre, cadre):
    """Signe redessiné en petit dans un carré d'arrêt : cherche échelle et place."""
    x, y, w, h = cadre
    z = encre[y:y + h, x:x + w]
    q = np.vstack([c.pts for c in contours])
    o, ta = q.min(0), np.ptp(q, 0)
    best = (-1.0, None)
    for s in np.arange(0.35, 1.01, 0.05):
        t = tuple(np.ceil(ta * s).astype(int) + 3)
        if t[0] >= w or t[1] >= h:
            break
        gab = remplir([(c.pts - o) * s + 1 for c in contours], (t[1], t[0]))
        _, v, _, p = cv2.minMaxLoc(cv2.matchTemplate(z, gab, cv2.TM_CCOEFF_NORMED))
        if v > best[0]:
            best = (float(v), transformer(contours, lambda a, s=s, p=p: (a - o) * s + 1 + (x + p[0], y + p[1])))
    return best
