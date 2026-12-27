"""Signes voisins que l'éditeur sépare d'un filet clair plus fin qu'un pixel : le tracé à mi-noir les souderait."""
import cv2
import numpy as np

MARGE = 64              # px autour des deux signes : ils peuvent se toucher par leur queue
CREUX_MIN = 0.05        # clarté minimale du filet, par rapport au plus pâle des deux signes : en dessous, les signes se touchent à l'impression
GRADUATION = 2.6        # px : largeur du filet par unité de clarté (un pixel de la source fait 2 px)
SEPARES = 0.3           # niveau du col en dessous duquel le tracé ne peut plus réunir les deux signes ; plus près de mi-noir, son arrondi y suffirait
FILET = (1.2, 2.4)      # px : largeur dessinée


def col(f, a, b):
    """(niveau le plus haut où les deux points sont encore dans la même tache, noir du plus pâle des deux)."""
    pic = float(min(f[a[1], a[0]], f[b[1], b[0]]))
    bas, haut = 0.0, pic
    for _ in range(9):
        milieu = (bas + haut) / 2
        _, lab = cv2.connectedComponents((f >= milieu).astype(np.uint8), connectivity=8)
        if lab[a[1], a[0]] and lab[a[1], a[0]] == lab[b[1], b[0]]:
            bas = milieu
        else:
            haut = milieu
    return bas, pic


def _territoires(f, a, b, niveau):
    """Part de chaque signe : 1 ou 2, d'après les sommets séparés au-dessus du col, étendus le long de la pente."""
    _, lab = cv2.connectedComponents((f >= niveau).astype(np.uint8), connectivity=8)
    marques = np.zeros(f.shape, np.int32)
    marques[lab == lab[a[1], a[0]]], marques[lab == lab[b[1], b[0]]] = 1, 2
    gris = np.clip(255 * (1 - f), 0, 255).astype(np.uint8)
    cv2.watershed(cv2.merge([gris] * 3), marques)
    loin = [cv2.distanceTransform((marques != k).astype(np.uint8), cv2.DIST_L2, 5) for k in (1, 2)]
    return np.where(loin[0] <= loin[1], 1, 2)


def separer(champ, paires):
    """(copie du champ où chaque paire ((x, y), (x, y)) de signes est séparée le long du filet de l'original, paires qui s'y touchent vraiment)."""
    c, soudes = champ.copy(), []
    for p, q in paires:
        x0, y0 = max(0, min(p[0], q[0]) - MARGE), max(0, min(p[1], q[1]) - MARGE)
        z = c[y0:max(p[1], q[1]) + MARGE, x0:max(p[0], q[0]) + MARGE]
        a, b = (p[0] - x0, p[1] - y0), (q[0] - x0, q[1] - y0)
        niveau, pic = col(z, a, b)
        if niveau <= SEPARES:
            continue
        creux = 1 - niveau / pic
        if creux < CREUX_MIN:
            soudes.append((p, q))
            continue
        t = _territoires(z, a, b, niveau + 0.01)
        bord = np.where(t == 1, cv2.distanceTransform((t == 1).astype(np.uint8), cv2.DIST_L2, 5), cv2.distanceTransform((t == 2).astype(np.uint8), cv2.DIST_L2, 5)) - 0.5
        demi = np.clip(GRADUATION * creux, *FILET) / 2
        proche = bord < 4
        z[proche] = np.minimum(z, np.clip(0.5 + 0.8 * (bord - demi), 0, 1))[proche]
    return c, soudes
