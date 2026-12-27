"""Vectorisation : champ de couverture (0..1) -> contours en courbes de Bézier."""
import cv2
import numpy as np
from ajustement import contour_en_cubiques

SUR = 2                 # suréchantillonnage avant extraction du contour
TOLERANCE = 0.30        # écart max. courbe/contour, en px source
ANGLE_COIN = 58.0       # degrés
TAILLE_TENDUE = 60.0    # px
LEGER = 1.0             # lissage minimal, px, appliqué même aux angles


def _bezier(c, t):
    t = t[:, None]
    return (1 - t) ** 3 * c[0] + 3 * t * (1 - t) ** 2 * c[1] + 3 * t * t * (1 - t) * c[2] + t ** 3 * c[3]


def _perimetre(p):
    return float(np.hypot(*(np.roll(p, -1, 0) - p).T).sum())


def _reechantillonner(p, pas=0.5):
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = max(12, int(s[-1] / pas))
    x = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(x, s, q[:, 0]), np.interp(x, s, q[:, 1])], 1)


def tracer(champ, niveau=0.5, aire_min=4.0, tol=TOLERANCE, lissage=0.8, pas_coin=3.0, tension=0.0, bas=0.8, haut=1.5):
    """Contours fermés [(cubiques...)] ; coordonnées px (centre du pixel = +0,5).

    `lissage` : écart-type le long du contour, px ; `pas_coin` : distance d'observation des angles, px ;
    `tension` : lissage long des bords presque droits, px."""
    marge = 2
    f = cv2.copyMakeBorder(champ.astype(np.float32), marge, marge, marge, marge, cv2.BORDER_CONSTANT, value=0)
    h, w = f.shape
    M = np.float32([[1 / SUR, 0, 0.5 / SUR - 0.5], [0, 1 / SUR, 0.5 / SUR - 0.5]])
    g = cv2.warpAffine(f, M, (w * SUR, h * SUR), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    b = (g > niveau).astype(np.uint8)
    gy, gx = cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8, cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8
    sortie = []
    for c in cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0]
        if len(c) < 8 or cv2.contourArea(c) < aire_min * SUR * SUR:
            continue
        x, y = c.T                      # recale chaque point sur l'isoligne exacte
        ggx, ggy, v = gx[y, x], gy[y, x], g[y, x] - niveau
        n2 = np.maximum(ggx ** 2 + ggy ** 2, 1e-6)
        d = np.stack([-v * ggx / n2, -v * ggy / n2], 1)
        d *= np.minimum(1, 1.5 / np.maximum(np.hypot(*d.T), 1e-6))[:, None]
        p = _reechantillonner((c + 0.5 + d) / SUR - marge)
        ech = len(p) / max(_perimetre(p), 1e-9)                 # échantillons par px
        grand = float(np.ptp(p, 0).max()) > TAILLE_TENDUE       # points et petites boucles gardent leurs angles
        sortie.append(list(contour_en_cubiques(p, ech, LEGER, lissage, pas_coin, ANGLE_COIN, tol, tension if grand else 0.0, bas, haut)))
    return sortie


def polyligne(courbes, n=8):
    c, t = np.asarray(courbes), np.linspace(0, 1, n, endpoint=False)[None, :, None]
    p = (1 - t) ** 3 * c[:, None, 0] + 3 * t * (1 - t) ** 2 * c[:, None, 1] + 3 * t * t * (1 - t) * c[:, None, 2] + t ** 3 * c[:, None, 3]       # toutes les courbes à la fois
    return p.reshape(-1, 2)
