"""Pages 1 et 2 : l'éditeur a réduit leur image, puis l'a agrandie en recopiant une rangée et une colonne sur sept. Ces copies retirées, elle redevient lisse.

Le pas des copies est constant : les rangs repérés dans l'encre donnent la règle, et la règle donne tous les autres.
La réduction, elle, est un flou symétrique de deux pixels de large, fait sur les gris affichés : le vrai bord d'une lettre est donc à mi-gris."""
import cv2
import numpy as np
from comptes import GAMMA

ENCRE, VIDE = 24, 60            # écart de canal d'un bord ; bords qu'une rangée doit porter pour qu'une copie s'y reconnaisse
COPIE = .12                     # part des bords qui changent d'une rangée à sa copie, au plus
PAS = np.arange(6.88, 6.8951, 2e-5)     # rangées d'une copie à la suivante
ACCORD = .95                    # part des copies repérées que la règle doit expliquer


FIN = 2                         # points de calcul par pixel de l'image réduite, dans chaque sens
NOYAU = (.015, .175, .31, .31, .175, .015)      # poids de ces points dans un pixel, relevés par régression sur les lettres des deux pages


class SansCopies(ValueError):
    """L'image n'est pas agrandie par copies : elle est à prendre telle quelle."""


def reperer(image):
    """Rangs r tels que la rangée r + 1 recopie la rangée r, là où il y a assez d'encre pour en juger."""
    z = image.astype(np.int16)
    change = (np.abs(np.diff(z, axis=0)).max(2) > ENCRE).sum(1)
    bords = (np.abs(np.diff(z, axis=1)).max(2) > ENCRE).sum(1)[:-1]
    return np.flatnonzero((bords > VIDE) & (change < COPIE * (bords + 1)))


def regle(copies, n):
    """Rangs de toutes les copies d'une image de n rangées, d'après celles qu'on a repérées."""
    if len(copies) < n / 20:
        raise SansCopies(f"{len(copies)} copies repérées sur {n} rangées")
    x, mieux = np.arange(n), (0, None)
    for pas in PAS:
        u, v = copies / pas, (copies + 1) / pas
        for depart in np.arange(0, 1, .01):
            justes = int((np.floor(v + depart) != np.floor(u + depart)).sum())
            if justes > mieux[0]:
                mieux = justes, (pas, depart)
    if mieux[0] < ACCORD * len(copies):
        raise SansCopies(f"copies irrégulières : {mieux[0]} sur {len(copies)}")
    pas, depart = mieux[1]
    toutes = set(np.flatnonzero(np.floor((x + 1) / pas + depart) != np.floor(x / pas + depart)).tolist())
    for v in set(copies.tolist()) - toutes:                 # arrondi de l'éditeur : la copie repérée est la voisine de celle qu'annonce la règle
        toutes = toutes - {v - 1, v + 1} | {v}
    return np.array(sorted(toutes))


def rangs(image):
    """Rang, dans l'image sans copies, de chaque rangée de `image`."""
    n = len(image)
    copie = np.zeros(n, bool)
    copie[np.minimum(regle(reperer(image), n) + 1, n - 1)] = True
    return np.cumsum(~copie) - 1


def dedoubler(image):
    """(image sans ses copies, rang de chaque rangée, rang de chaque colonne) ; une rangée et sa copie, que la compression a fait différer d'un rien, sont moyennées."""
    r, c = rangs(image), rangs(image.transpose(1, 0, 2))
    somme, nombre = np.zeros((r[-1] + 1, c[-1] + 1, 3)), np.zeros((r[-1] + 1, c[-1] + 1, 1))
    np.add.at(somme, (r[:, None], c[None]), image)
    np.add.at(nombre, (r[:, None], c[None]), 1)
    return np.round(somme / nombre).astype(np.uint8), r, c


def reduire(lineaire):
    """Image réduite (0..1, gris affichés) comme l'a fait l'éditeur, à partir d'un rendu FIN fois plus fin dans l'échelle où les encres s'additionnent (0..1)."""
    vu = np.clip(lineaire, 0, 1).astype(np.float32) ** (1 / GAMMA)
    noyau = np.array(NOYAU, np.float32)
    return cv2.sepFilter2D(vu, -1, noyau, noyau, anchor=(len(noyau) // 2 - 1,) * 2, borderType=cv2.BORDER_REPLICATE)[::FIN, ::FIN]


def matrice_fine(m):
    """Matrice page -> image de ce rendu plus fin, d'après celle qui mène à l'image réduite."""
    m = np.array(m, np.float64)
    m[:, 2] = m[:, 2] * FIN + (FIN - 1) / 2
    m[:, :2] *= FIN
    return m


def redoubler(image, r, c):
    """Inverse de `dedoubler`."""
    return image[r[:, None], c[None]]
