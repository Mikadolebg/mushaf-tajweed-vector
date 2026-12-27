"""Tracé des lettres depuis l'image d'origine (la police ne sert que de contrôle)."""
import cv2
import numpy as np
from canaux import maxi, mini
from couleurs import FONCE, seuil_fonce
from glyphes import Contour
from morceaux import Trace
from pdf import ops_cubiques
from trace import polyligne, tracer

GAIN_CARRE = 1.4        # signes réduits d'un carré : leurs déliés, plus fins qu'un pixel de la source, n'atteignent pas la moitié du noir
GRIS_PLEIN = 166.0      # niveau plein des lettres grises
GRIS_CERNE = 0.35       # part de noir autour d'un gris mince : au-delà, c'est l'entre-deux flou de deux traits, pas de l'encre
COLORE = 60             # écart de canaux d'une encre colorée
AIRE_LETTRE = 25        # px ; en dessous : poussière de l'agrandissement
AIRE_VISIBLE = 8        # px ; entre les deux : consigné, non tracé
MARGE = 6
TOL_LETTRE = 0.45
LISSAGE, LISSAGE_POINT = 2.6, 1.8     # px (1 px de la source = 2,2 px) ; les points gardent leurs angles
TAILLE_POINT = 60
TENSION = 7.0           # px : redresse les bords droits crénelés par les pixels de la source (pas les petits signes : leurs angles comptent)


def _signes_gris(bas, haut):
    """Petits signes gris isolés dont l'agrandissement a noirci le bord : à normaliser en bloc."""
    nb, lab, st, _ = cv2.connectedComponentsWithStats((bas < 215).astype(np.uint8), connectivity=8)
    n = np.bincount(lab.ravel(), minlength=nb)
    fonces = np.bincount(lab[bas < FONCE], minlength=nb)
    colores = np.bincount(lab[(haut - bas) > 40], minlength=nb)
    choisi = (n > 60) & (n < 20000) & (fonces < seuil_fonce(n) * n) & (colores < 0.15 * n)
    choisi[0] = False
    return cv2.dilate(choisi[lab].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def _coeurs_gris(neutre, bas):
    """Coeur des traits gris ; sans les blancs étroits que deux traits noirs voisins assombrissent (un gris mince, cerné de noir)."""
    coeur = cv2.erode(neutre, np.ones((3, 3), np.uint8))
    nb, lab, st, _ = cv2.connectedComponentsWithStats(coeur, connectivity=8)
    epais = np.bincount(lab[cv2.erode(neutre, np.ones((5, 5), np.uint8)) > 0], minlength=nb) > 0
    for i in np.flatnonzero(~epais):
        x, y, l, h, _ = st[i]
        f = np.s_[max(0, y - 4):y + h + 4, max(0, x - 4):x + l + 4]
        ici = lab[f] == i
        autour = cv2.dilate(ici.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if i and (bas[f][autour] < 60).mean() > GRIS_CERNE:
            coeur[f][ici] = 0
    return coeur


def couverture(rgb):
    """Couverture d'encre 0..1, normalisée pour les lettres grises."""
    bas, haut = mini(rgb), maxi(rgb)
    neutre = ((bas > 124) & (bas < 182) & (haut - bas < 20)).astype(np.uint8)
    gris = cv2.dilate(_coeurs_gris(neutre, bas), np.ones((9, 9), np.uint8)) > 0
    gris |= _signes_gris(bas, haut)
    plein = np.where(gris, GRIS_PLEIN, 0.0).astype(np.float32)
    champ = np.clip((255.0 - bas) / (255.0 - plein), 0, 1)
    return champ


def normaliser_carres(champ, rgb, cadres):
    """Copie du champ où l'intérieur de chaque carré d'arrêt est ramené à son propre contraste."""
    champ, bas = champ.copy(), mini(rgb)
    for x, y, l, h, _ in cadres:
        z = bas[y + 2:y + h - 2, x + 2:x + l - 2]
        local = cv2.GaussianBlur(cv2.erode(z, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2)
        px = rgb[y:y + h, x:x + l]                          # le long du filet, seule une lettre colorée qui le traverse est gardée
        champ[y:y + h, x:x + l] = np.where(maxi(px).astype(np.int16) - mini(px) > COLORE, champ[y:y + h, x:x + l], 0)
        champ[y + 2:y + h - 2, x + 2:x + l - 2] = np.where(local < 200, np.clip(GAIN_CARRE * (255.0 - z) / (255.0 - np.minimum(local, 200)), 0, 1), 0)
    return champ


def effacer(champ, boites):
    """Copie du champ sans les zones dessinées par ailleurs (médaillons, filets des carrés)."""
    c = champ.copy()
    for x0, y0, x1, y1 in boites:
        c[y0:y1, x0:x1] = 0
    return c


def _extrait(champ, lab, i, x, y, l, h):
    """Extrait du champ où les composantes voisines sont masquées."""
    x0, y0 = max(0, x - MARGE), max(0, y - MARGE)
    z = champ[y0:y + h + MARGE, x0:x + l + MARGE]
    zl = lab[y0:y + h + MARGE, x0:x + l + MARGE]
    autre = ((zl != i) & (zl != 0)).astype(np.uint8)
    voisin = (cv2.dilate(autre, np.ones((3, 3), np.uint8)) > 0) & (zl != i)
    return np.where(voisin, 0, z).astype(np.float32), x0, y0


def _tracer_lot(lot):
    sortie = []
    for z, x0, y0 in lot:
        p, contours = np.array([x0, y0]), []
        lissage = LISSAGE if max(z.shape) - 2 * MARGE > TAILLE_POINT else LISSAGE_POINT
        for k in tracer(z, aire_min=6, tol=TOL_LETTRE, lissage=lissage, pas_coin=3.5, tension=TENSION):
            dep = [c + p for c in k]
            contours.append(Contour(tuple(ops_cubiques(dep)), polyligne(dep)))
        sortie.append(tuple(contours))
    return sortie


def tracer_lettres(champ, zone):
    """Une Trace par composante d'encre dans la zone (x0,y0,x1,y1)."""
    x0, y0, x1, y1 = zone
    b = np.zeros(champ.shape, np.uint8)
    b[y0:y1, x0:x1] = champ[y0:y1, x0:x1] > 0.5
    nb, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=4)
    ids = [i for i in range(1, nb) if st[i, cv2.CC_STAT_AREA] >= AIRE_LETTRE]
    poussieres = [tuple(int(v) for v in st[i]) for i in range(1, nb) if AIRE_VISIBLE <= st[i, cv2.CC_STAT_AREA] < AIRE_LETTRE]
    res = _tracer_lot([_extrait(champ, lab, i, *map(int, st[i, :4])) for i in ids])
    return [Trace(-1, n, c, 1.0) for n, c in enumerate(res) if c], poussieres
