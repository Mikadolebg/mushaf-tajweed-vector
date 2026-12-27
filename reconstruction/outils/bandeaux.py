"""Bandeaux de sourate : détection, modèle moyen, textes propres à chaque sourate."""
import cv2
import numpy as np
from canaux import maxi

HAUTEUR_MIN, HAUTEUR_MAX = 330, 430     # px
NOIR = 90
LARGEUR_MODELE, HAUTEUR_MODELE = 3272, 384      # taille commune des modèles


def trouver(rgb, interieur, hauteurs=(HAUTEUR_MIN, HAUTEUR_MAX), marge=40):
    """[(x0, y0, x1, y1)] : rectangle extérieur du filet noir de chaque bandeau (sous-pixel)."""
    ix0, iy0, ix1, iy1 = (int(v) for v in interieur)
    z = rgb[iy0:iy1, ix0 + marge:ix1 - marge]
    fonce = (maxi(z) < NOIR).mean(1)
    lignes = np.flatnonzero(fonce > 0.85)
    if not len(lignes):
        return []
    coupes = np.flatnonzero(np.diff(lignes) > 3)
    groupes = list(zip(np.r_[lignes[0], lignes[coupes + 1]], np.r_[lignes[coupes], lignes[-1]]))
    out, i = [], 0
    while i < len(groupes):
        haut = groupes[i]
        bas = [j for j in range(i + 1, len(groupes)) if hauteurs[0] < groupes[j][1] - haut[0] < hauteurs[1]]
        if not bas:
            i += 1
            continue
        y0, y1 = haut[0] + iy0, groupes[bas[-1]][1] + iy0 + 1
        bord = (maxi(rgb[y0 + 40:y1 - 40, ix0:ix1]) < NOIR).mean(0)
        x = np.flatnonzero(bord > 0.85)
        if len(x):
            out.append((ix0 + int(x[0]), int(y0), ix0 + int(x[-1]) + 1, int(y1)))
        i = bas[-1] + 1
    return out


def redresser(rgb, boite):
    """Bandeau ramené à la taille du modèle."""
    x0, y0, x1, y1 = boite
    kx, ky = (x1 - x0) / LARGEUR_MODELE, (y1 - y0) / HAUTEUR_MODELE
    m = np.float32([[kx, 0, x0 + 0.5 * kx - 0.5], [0, ky, y0 + 0.5 * ky - 0.5]])
    return cv2.warpAffine(rgb, m, (LARGEUR_MODELE, HAUTEUR_MODELE), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


# --- dessin -----------------------------------------------------------------
NOIR_RVB, VERT, OR, BLANC = (0, 0, 0), (0, 150, 63), (197, 160, 55), (255, 255, 255)
COULEURS = [NOIR_RVB, VERT, OR, BLANC]
ZONE_NOM = (850, 46, 2422, 338)                                 # intérieur blanc du cartouche
DISQUES = ((651, 191), (2618, 192))                             # centres : « ses versets », « son rang », écrits en blanc sur vert
RAYON_DISQUE = 126                                              # px : boîte autour de chaque disque


def ornement(m):
    """Masque, dans ZONE_NOM, du filet du cartouche (les traits du modèle qui touchent le bord de la zone)."""
    x0, y0, x1, y1 = ZONE_NOM
    z = (maxi(m[y0:y1, x0:x1]) < 200).astype(np.uint8)
    _, lab = cv2.connectedComponents(z, connectivity=8)
    bord = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    return np.isin(lab, bord[bord > 0])


def disques(m):
    """[(boîte, masque)] : intérieur de chaque disque vert, jusqu'à son anneau noir."""
    _, lab = cv2.connectedComponents((maxi(m) >= NOIR).astype(np.uint8), connectivity=4)
    sortie = []
    for x, y in DISQUES:
        b = (x - RAYON_DISQUE, y - RAYON_DISQUE, x + RAYON_DISQUE, y + RAYON_DISQUE)
        dedans = lab[b[1]:b[3], b[0]:b[2]] == lab[y - 100, x]           # juste sous l'anneau : jamais de texte à cet endroit
        bords, _ = cv2.findContours(dedans.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        plein = np.zeros(dedans.shape, np.uint8)
        cv2.drawContours(plein, [max(bords, key=cv2.contourArea)], -1, 1, -1)
        sortie.append((b, plein > 0))
    return sortie


def nettoyer_modele(m):
    """Efface du modèle moyen ce qui change d'une sourate à l'autre ; le filet du cartouche et l'anneau des disques restent."""
    m = m.copy()
    garde = cv2.dilate(ornement(m).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    x0, y0, x1, y1 = ZONE_NOM
    m[y0:y1, x0:x1][~garde] = BLANC
    for (x0, y0, x1, y1), dedans in disques(m):
        m[y0:y1, x0:x1][dedans] = VERT
    return m


def textes(rgb, boite, modele):
    """(champ du nom, champs du texte des deux disques) dans le repère du modèle, couverture 0..1."""
    r = redresser(rgb, boite).astype(np.float32)
    x0, y0, x1, y1 = ZONE_NOM
    nom = 1 - maxi(r[y0:y1, x0:x1]) / 255
    nom[cv2.dilate(ornement(modele).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 0
    nombres = []
    for (x0, y0, x1, y1), dedans in disques(modele):
        coeur = cv2.erode(dedans.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        nombres.append(np.where(coeur, np.clip(r[y0:y1, x0:x1, 0] / 255, 0, 1), 0).astype(np.float32))      # le vert n'a pas de rouge
    return nom, nombres
