"""Contours des mots de la police QPC V1 (un glyphe = un mot)."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from numba import njit
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont

POLICES = Path(__file__).resolve().parents[1] / "polices-v1"
PAS_COURBE = 10
ECLAT = 900             # unités : au-delà, un morceau n'appartient plus au mot
SOUS_PIXEL = 4  # bits de précision de cv2.fillPoly


@dataclass(frozen=True)
class Contour:
    ops: tuple          # segments d'origine : ('M',p) ('L',p) ('Q',c,p)
    pts: np.ndarray     # polyligne (n,2), unités police, y vers le haut


@dataclass(frozen=True)
class Mot:
    code: int
    avance: int
    morceaux: tuple     # chaque morceau = (contour extérieur, trous...)

    @property
    def boite(self):
        p = np.vstack([c.pts for m in self.morceaux for c in m])
        return (*p.min(0), *p.max(0))


@njit(cache=True)
def _courbe(p0x, p0y, cx, cy, p1x, p1y):
    q = np.empty((PAS_COURBE, 2))
    for i in range(PAS_COURBE):
        t = (i + 1) / PAS_COURBE
        s = 1 - t
        q[i, 0] = s * s * p0x + 2 * t * s * cx + t * t * p1x
        q[i, 1] = s * s * p0y + 2 * t * s * cy + t * t * p1y
    return q


def _contours(glyphset, nom):
    plume = DecomposingRecordingPen(glyphset)
    glyphset[nom].draw(plume)
    ops, pts, sortie = [], [], []
    for op, a in plume.value:
        if op == "moveTo":
            ops, pts = [("M", a[0])], [a[0]]
        elif op == "lineTo":
            ops.append(("L", a[0])); pts.append(a[0])
        elif op == "qCurveTo":
            if a[-1] is None:      # contour sans point sur la courbe
                pc = a[:-1]
                d = tuple((np.add(pc[-1], pc[0]) / 2).tolist())
                ops, pts, a = [("M", d)], [d], (*pc, d)
            ctrl, fin = a[:-1], a[-1]
            for i, c in enumerate(ctrl):
                but = fin if i == len(ctrl) - 1 else ((c[0] + ctrl[i + 1][0]) / 2, (c[1] + ctrl[i + 1][1]) / 2)
                pts.extend(_courbe(*map(float, (*pts[-1], *c, *but))).tolist())
                ops.append(("Q", c, but))
        elif op in ("closePath", "endPath") and len(pts) > 2:
            sortie.append(Contour(tuple(ops), np.array(pts, float)))
    return sortie


def _grouper(contours):
    """Associe chaque trou au plus petit contour extérieur qui le contient."""
    ordre = sorted(contours, key=lambda c: -abs(cv2.contourArea(c.pts.astype(np.float32))))
    groupes = []
    for c in ordre:
        p = tuple(map(float, c.pts[0]))
        parents = [g for g in groupes if cv2.pointPolygonTest(g[0].pts.astype(np.float32), p, False) > 0]
        prof = len(parents) and sum(cv2.pointPolygonTest(k.pts.astype(np.float32), p, False) > 0 for g in parents for k in g)
        if prof % 2:
            parents[-1].append(c)
        else:
            groupes.append([c])
    return tuple(tuple(g) for g in groupes)


def decaler(contour, delta, trou):
    """Déplace la polyligne de `delta` unités vers l'encre (amincit le trait) ; onglet limité à 2."""
    p = contour.pts
    garde = np.hypot(*(np.roll(p, -1, 0) - p).T) > 1e-6
    r = p[garde] if garde.sum() > 2 else p
    q = np.roll(r, -1, 0)
    aire = np.sum(r[:, 0] * q[:, 1] - q[:, 0] * r[:, 1])
    sens = (1 if aire > 0 else -1) * (-1 if trou else 1)
    a = q - r
    n = np.stack([-a[:, 1], a[:, 0]], 1) / np.maximum(np.hypot(a[:, 0], a[:, 1]), 1e-9)[:, None] * sens
    m = n + np.roll(n, 1, 0)
    return Contour((), r + 2 * m / np.maximum((m ** 2).sum(1), 1.0)[:, None] * delta)


def dedoubler(mot):
    """Certaines polices contiennent deux fois le même contour : on n'en garde qu'un, puis on regroupe."""
    uniques, vus = [], []
    for c in (c for g in mot.morceaux for c in g):
        s = np.r_[c.pts.min(0), c.pts.max(0), np.sqrt(abs(cv2.contourArea(c.pts.astype(np.float32))))]
        if not any(np.abs(s - v).max() < 6 for v in vus):
            uniques.append(c); vus.append(s)
    if len(uniques) != sum(map(len, mot.morceaux)):
        mot = Mot(mot.code, mot.avance, _grouper(uniques))
    # éclat isolé loin à gauche ou à droite du mot (débris d'un mot voisin dans la police)
    boites = [(g[0].pts[:, 0].min(), g[0].pts[:, 0].max()) for g in mot.morceaux]
    proches = [g for g, (a, b) in zip(mot.morceaux, boites) if b > -ECLAT and a < mot.avance + ECLAT]
    return Mot(mot.code, mot.avance, tuple(proches)) if proches and len(proches) < len(mot.morceaux) else mot


def amincir(mot, delta):
    if not delta:
        return mot
    return Mot(mot.code, mot.avance, tuple(tuple(decaler(c, delta, i > 0) for i, c in enumerate(g)) for g in mot.morceaux))


def charger_mots(page):
    f = TTFont(POLICES / f"QCF_P{page:03d}.TTF")
    cmap, gs = f.getBestCmap(), f.getGlyphSet()
    return cmap, gs


def mots_de_page(page, codes):
    cmap, gs = charger_mots(page)
    return [Mot(c, gs[cmap[c]].width, _grouper(_contours(gs, cmap[c]))) for c in codes]


def remplir(polys, taille, k=4):
    """Couverture 0..255 (suréchantillonnée k fois ; cv2 seul déborde de 0,7 px).

    Coordonnées continues : le centre du pixel (0,0) est en (0.5, 0.5)."""
    h, w = taille
    m = np.zeros((h * k, w * k), np.uint8)
    f = 1 << SOUS_PIXEL
    cv2.fillPoly(m, [np.round((p * k - 0.5) * f).astype(np.int32) for p in polys], 255, cv2.LINE_8, SOUS_PIXEL)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)


def dessiner(contours, sx, sy, tx, ty, taille, k=4):
    """Masque 0..255 ; image y vers le bas : X = sx*x+tx ; Y = ty-sy*y."""
    return remplir([c.pts * (sx, -sy) + (tx, ty) for c in contours], taille, k)
