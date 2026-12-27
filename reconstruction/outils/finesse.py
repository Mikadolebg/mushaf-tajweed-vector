"""Petite écriture noire : retrouve la forme noire ou blanche, plus fine que les pixels, dont l'image réduite redonne les gris de l'original.

Un pixel gris mêle encre et blanc : suivre le contour à mi-noir boucherait les anneaux, les boucles et les filets plus fins qu'un pixel."""
import cv2
import numpy as np
from decor import chemins, noirceur

FINESSE = 4             # points par pixel de la source
FLOU_SOURCE = 0.2       # px source : flou de l'export, en plus de l'intégration sur le pixel
LISSE = 0.004           # poids de la longueur des contours : entre deux formes qui expliquent les pixels, la plus simple
TOURS = 120
NIVEAU = 0.42           # contour dans le champ retrouvé : un délié pâle reste d'un seul tenant
POINT = (3.0, 9.0)      # px source : largeur d'un point seul, longueur max. d'un groupe de deux ou trois points
LOBES = 1.7             # rapport max. entre les rayons des points d'un même groupe
ROND = 2.1              # aire max. d'un point, rapportée à son disque inscrit : au-delà, c'est un trait
RAYON_MIN = 1.1         # px source


def restituer(y, tours=TOURS):
    """`y` : noirceur 0..1 de la source ; champ 0..1 à FINESSE fois la définition (descente accélérée, contrainte à 0..1)."""
    h, l = y.shape
    s, k = FLOU_SOURCE * FINESSE, FINESSE

    def reduire(x):
        return cv2.resize(cv2.GaussianBlur(x, (0, 0), s), (l, h), interpolation=cv2.INTER_AREA)

    def rendre(r):
        return cv2.GaussianBlur(cv2.resize(r, (l * k, h * k), interpolation=cv2.INTER_NEAREST), (0, 0), s)

    x = np.clip(cv2.resize(y, (l * k, h * k), interpolation=cv2.INTER_CUBIC), 0, 1).astype(np.float32)
    z, t = x.copy(), 1.0
    for i in range(tours):
        gx, gy = np.zeros_like(z), np.zeros_like(z)
        gx[:, :-1], gy[:-1] = z[:, 1:] - z[:, :-1], z[1:] - z[:-1]
        n = np.sqrt(gx * gx + gy * gy + 4e-4)
        gx /= n
        gy /= n
        div = gx + gy
        div[:, 1:] -= gx[:, :-1]
        div[1:] -= gy[:-1]
        suivant = np.clip(z - rendre(reduire(z) - y) + LISSE * div, 0, 1)
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = suivant + (t - 1) / t2 * (suivant - x)
        x, t = suivant, t2
        if i % 40 == 39:
            z, t = x.copy(), 1.0
    return cv2.GaussianBlur(x, (0, 0), 0.9)


def detacher_points(champ):
    """Copie du champ où les points d'un même groupe (deux ou trois taches rondes de même taille, reliées par un fil) sont séparés."""
    c = champ.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats((champ > NIVEAU).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, l, h, aire = (int(v) for v in st[i])
        if not POINT[0] * FINESSE < max(l, h) <= POINT[1] * FINESSE * 1.0:
            continue
        m = (lab[y:y + h, x:x + l] == i).astype(np.uint8)
        m = cv2.copyMakeBorder(m, 3, 3, 3, 3, cv2.BORDER_CONSTANT)
        prof = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        lobes = _lobes(m, prof)
        if lobes is None:
            continue
        loin = np.stack([cv2.distanceTransform((lobes != q).astype(np.uint8), cv2.DIST_L2, 5) for q in range(1, int(lobes.max()) + 1)])
        loin.sort(axis=0)
        filet = np.clip(NIVEAU + 0.6 * ((loin[1] - loin[0]) / 2 - 0.9), 0, 1)[3:-3, 3:-3]        # blanc à égale distance de deux points
        z = c[y:y + h, x:x + l]
        z[:] = np.where(m[3:-3, 3:-3] > 0, np.minimum(z, filet), z)
    return c


def texte_fin(native, matrice, boite):
    """Contours, en px page, d'un petit texte noir ; `boite` : (x0, y0, x1, y1) en px page, `matrice` : page -> image native."""
    (kx, _, tx), (_, ky, ty) = np.asarray(matrice)[:2]
    a, b, c, d = (int(round(v)) for v in (kx * boite[0] + tx, ky * boite[1] + ty, kx * boite[2] + tx, ky * boite[3] + ty))
    y = noirceur(native[b:d, a:c])
    encre = np.argwhere(y > 0.15)
    if not len(encre):
        return ""
    (haut, gauche), (bas, droite) = np.maximum(encre.min(0) - 5, 0), encre.max(0) + 6          # inutile de chercher là où tout est blanc
    champ = detacher_points(restituer(y[haut:bas, gauche:droite]))
    a, b = a + int(gauche), b + int(haut)
    return chemins(champ, lambda p: ((p[0] / FINESSE + a - 0.5 - tx) / kx + 0.5, (p[1] / FINESSE + b - 0.5 - ty) / ky + 0.5),
                   niveau=NIVEAU, aire_min=10, tol=0.5, lissage=3.0, pas_coin=7.0, tension=6.0)


def _lobes(m, prof):
    """Étiquettes des coeurs de deux ou trois points ronds et semblables, ou None si la tache est autre chose (anneau, voyelle, petite lettre)."""
    if cv2.connectedComponents(1 - m, connectivity=4)[0] > 2:            # un trou
        return None
    for part in (0.45, 0.6, 0.72):
        n, lab = cv2.connectedComponents((prof > part * prof.max()).astype(np.uint8), connectivity=8)
        if n - 1 not in (2, 3):
            continue
        rayons = np.array([prof[lab == q].max() for q in range(1, n)])
        loin = np.stack([cv2.distanceTransform((lab != q).astype(np.uint8), cv2.DIST_L2, 5) for q in range(1, n)])
        aires = np.bincount(loin.argmin(0)[m > 0], minlength=n - 1)
        rond = rayons.max() <= LOBES * rayons.min() and rayons.min() >= RAYON_MIN * FINESSE and (aires <= ROND * np.pi * rayons ** 2).all()
        return lab if rond else None
    return None
