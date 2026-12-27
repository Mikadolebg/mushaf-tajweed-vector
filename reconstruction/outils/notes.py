"""Notes de lecture de la marge (« se lit à l'arrêt : … ») : cartouche noir posé sur le cadre, qui sort en partie de la page.

Sept pages en portent une (26, 64, 77, 92, 251, 268, 344). La page est un recadrage de l'édition : la note y est coupée au bord ;
elle est dessinée entière, à sa place, et la limite de la page la coupe de la même façon."""
import cv2
import numpy as np
from canaux import maxi
from source_pdf import HAUTEUR, LARGEUR

DEBORD_MARGE = 330      # px : largeur de marge examinée de chaque côté de la page
NOIR = 85
COTES = (150, 420)      # px : dimensions de l'intérieur d'une note


def etendre(native, matrice):
    """Page recalée élargie de DEBORD_MARGE px de chaque côté."""
    m = (np.vstack([matrice, [0, 0, 1]]) @ np.array([[1, 0, -DEBORD_MARGE], [0, 1, 0], [0, 0, 1.0]]))[:2]
    return cv2.warpAffine(native, m, (LARGEUR + 2 * DEBORD_MARGE, HAUTEUR), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _filet(noir, x, y, l, h):
    """Épaisseur du filet, au milieu des côtés."""
    r = (noir[y + h // 2, x - 20:x][::-1], noir[y + h // 2, x + l:x + l + 20], noir[y - 20:y, x + l // 2][::-1], noir[y + h:y + h + 20, x + l // 2])
    return int(sorted((~v).argmax() if (~v).any() else len(v) for v in r)[1])


def trouver(large, geo):
    """[(x, y, l, h, épaisseur)] : intérieur blanc de chaque note, dans la page élargie."""
    noir = maxi(large) < NOIR
    bords, arbre = cv2.findContours(noir.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    gauche, droite = geo.interieur[0] + DEBORD_MARGE, geo.interieur[2] + DEBORD_MARGE
    sortie = []
    for c, a in zip(bords, arbre[0] if arbre is not None else ()):
        if a[3] < 0:
            continue
        x, y, l, h = (int(v) for v in cv2.boundingRect(c))
        x, y, l, h = x + 1, y + 1, l - 2, h - 2
        if not (COTES[0] < l < COTES[1] and COTES[0] < h < COTES[1]) or cv2.contourArea(c) < 0.95 * l * h:
            continue
        if x < gauche - 20 < x + l + 20 or x - 20 < droite + 20 < x + l:            # à cheval sur le cadre
            sortie.append((x, y, l, h, _filet(noir, x, y, l, h)))
    return sortie
