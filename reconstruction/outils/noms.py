"""Cartouche du haut de page : le nom de la sourate y est la copie réduite de celui de son bandeau, trop petite pour être décalquée. On pose donc le grand."""
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from decor import noirceur
from finesse import texte_fin
from pdf import chemin
from trace import _bezier

FICHIER = Path(__file__).resolve().parents[1] / "modeles" / "noms.json"
ECHELLES = np.arange(0.150, 0.1711, 0.002)      # du bandeau modèle à l'image native
RESSEMBLANCE = 0.9      # corrélation en dessous de laquelle le nom n'est pas celui du cartouche
MARGE = 3               # px natifs autour du nom : au-delà, le reste (rang de la sourate) est tracé
POINTS = np.linspace(0, 1, 7)[1:]


@lru_cache
def _collection():
    d = json.loads(FICHIER.read_text(encoding="utf-8"))
    return d["bandeaux"], d["noms"]


def _polyligne(contour):
    p = [np.array(contour[0][1])]
    for e in contour[1:]:
        p += [np.array(e[1])] if e[0] == "L" else list(_bezier([p[-1], *map(np.array, e[1:])], POINTS))
    return np.array(p)


@lru_cache(maxsize=8)
def _nom(rang):
    """(contours, polylignes) du nom de la sourate `rang`, ramenés à l'origine."""
    contours = _collection()[1][rang - 1]
    lignes = [_polyligne(c) for c in contours]
    o = np.vstack(lignes).min(0)
    return [[[e[0], *[(p[0] - o[0], p[1] - o[1]) for p in e[1:]]] for e in c] for c in contours], [q - o for q in lignes]


def _image(lignes, kx, ky, dx=0.0, dy=0.0, fin=4):
    """Couverture du nom réduit, un pixel de marge ; (dx, dy) : décalage en fraction de pixel."""
    l, h = np.vstack(lignes).max(0) * (kx, ky)
    m = np.zeros((int(np.ceil(h) + 3) * fin, int(np.ceil(l) + 3) * fin), np.uint8)
    cv2.fillPoly(m, [np.round(((q * (kx, ky) + (1 + dx, 1 + dy)) * fin - 0.5) * 16).astype(np.int32) for q in lignes], 255, shift=4)
    return cv2.resize(m, None, fx=1 / fin, fy=1 / fin, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _correler(y, t):
    if t.shape[0] > y.shape[0] or t.shape[1] > y.shape[1]:
        return -1.0, (0, 0)
    _, v, _, p = cv2.minMaxLoc(cv2.matchTemplate(y, t, cv2.TM_CCOEFF_NORMED))
    return v, p


def caler(y, lignes):
    """(corrélation, kx, ky, x, y) du nom dans l'image native `y`, au quart de pixel."""
    v, p, k = max(((*_correler(y, _image(lignes, k, k)), k) for k in ECHELLES), key=lambda e: e[0])
    m = (v, k, k, p[0] + 1.0, p[1] + 1.0)
    if v < 0.5:
        return m
    for pas, ecart in ((0.5, 0.001), (0.25, 0.0005)):
        _, kx, ky, x, z = m
        for ax in (-1, 0, 1):
            for ay in (-1, 0, 1):
                for ex in (-1, 0, 1):
                    for ey in (-1, 0, 1):
                        qx, qy, a, b = x + ax * pas, z + ay * pas, kx + ex * ecart, ky + ey * ecart
                        i, j = int(np.floor(qx)) - 1, int(np.floor(qy)) - 1
                        t = _image(lignes, a, b, qx - 1 - i, qy - 1 - j)
                        f = y[max(0, j):j + t.shape[0], max(0, i):i + t.shape[1]]
                        if f.shape == t.shape:
                            m = max(m, (float(np.corrcoef(f.ravel(), t.ravel())[0, 1]), a, b, qx, qy))
    return m


def cartouche(native, matrice, boite, page):
    """(contours en px page, [(sourate, corrélation)]) : noms posés, puis rang de la sourate tracé d'après l'image."""
    (mx, _, tx), (_, my, ty) = np.asarray(matrice)[:2]
    a, b, c, d = (int(round(v)) for v in (mx * boite[0] + tx, my * boite[1] + ty, mx * boite[2] + tx, my * boite[3] + ty))
    y = noirceur(native[b:d, a:c])
    debuts = _collection()[0]
    reste, traits, poses = native.copy(), [], []
    for rang in range(1, 115):
        if not debuts[rang - 1] <= page <= (debuts[rang] if rang < 114 else 604):
            continue
        contours, lignes = _nom(rang)
        v, kx, ky, x, z = caler(y, lignes)
        if v < RESSEMBLANCE:
            continue
        poses.append((rang, round(v, 3)))
        l, h = np.vstack(lignes).max(0) * (kx, ky)
        reste[b + max(0, int(z) - MARGE):b + int(z + h) + MARGE + 1, a + max(0, int(x) - MARGE):a + int(x + l) + MARGE + 1] = 255

        def page_(p):
            return (p[0] * kx + x + a - 0.5 - tx) / mx + 0.5, (p[1] * ky + z + b - 0.5 - ty) / my + 0.5
        traits.append(" ".join(chemin([(e[0], *(page_(p) for p in e[1:])) for e in q]) for q in contours))
    return " ".join([*traits, texte_fin(reste, matrice, boite)]), poses
