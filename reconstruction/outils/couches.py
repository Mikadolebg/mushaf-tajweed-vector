"""Vectorisation en couleurs par couches superposées (de l'arrière vers l'avant)."""
import cv2
import numpy as np
from comptes import lineaire
from trace import tracer


def etiquettes(rgb, couleurs):
    """Couleur la plus proche de chaque pixel, dans l'échelle où l'éditeur mélange les encres : la limite passe au milieu du mélange."""
    im, ref = (lineaire(np.asarray(c, np.uint8)).astype(np.float32) for c in (rgb, couleurs))
    return ((im[:, :, None] - ref) ** 2).sum(-1).argmin(-1)


def couches(rgb, couleurs, plan, lissage=1.0, aire_min=20.0, tension=0.0):
    """[(couleur, contours)], de l'arrière vers l'avant.

    `plan` : (indice de couleur, étiquettes couvertes) ; une couche couvre celles posées dessus, sans jour ; `tension` : voir trace.tracer."""
    e = etiquettes(rgb, couleurs)
    sortie = []
    for k, couvertes in plan:
        champ = cv2.GaussianBlur(np.isin(e, couvertes).astype(np.float32), (0, 0), lissage)
        c = tracer(champ, aire_min=aire_min, tol=0.5, tension=tension)
        if c:
            sortie.append((tuple(couleurs[k]), c))
    return sortie
