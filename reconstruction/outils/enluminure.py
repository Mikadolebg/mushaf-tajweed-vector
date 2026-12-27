"""Vectorisation d'une enluminure à aplats cernés de noir (pages 1 et 2).

Chaque pixel est lu comme « couleur x opacité » sur fond noir. Le cerne est souvent plus fin qu'un pixel : sa forme est restituée, flou de la réduction défait."""
import hashlib
import cv2
import numpy as np
from exactitude import _garde as garder
import finesse as F
import trace as T

COULEURS = {
    "creme": (255, 251, 221), "blanc": (255, 255, 255), "or": (202, 152, 1), "cyan": (0, 159, 227), "rouge": (227, 7, 19),
    "vert": (0, 150, 63), "bleu": (0, 79, 159), "rose": (249, 201, 225), "magenta": (230, 0, 126), "azur": (201, 232, 252),
}
BANDEAU = {"blanc": (255, 255, 255), "vert": (0, 150, 63), "or": (197, 160, 55)}         # son or n'est pas celui de l'enluminure
MEDAILLON = {n: COULEURS[n] for n in ("blanc", "or", "azur")}
FLOU_REDUIT = .6        # px d'origine : flou de la réduction des pages 1 et 2
TUILE, RECOUVRE = 256, 16       # px d'origine : la restitution se fait par tuiles qui se recouvrent
TOURS = 40              # passes de la restitution : davantage ne déplace plus que 2 % des bords, d'un quart de pixel
AIRE_MIN = .5           # px d'origine : plus petit aplat dessiné
SUR = 0.90              # part de couleur d'un pixel de pleine couleur
RESTE_MAX = 60.0        # au-delà, un pixel ne s'explique pas par la couleur de l'aplat voisin, même mêlée au cerne
ECART_SUR = 20.0        # distance maximale d'un pixel de pleine couleur à sa couleur nominale
ECART_TROIS, SUR_TROIS = 40.0, .8        # les mêmes, là où il n'y a que trois couleurs


def _corriger(rgb, idx, coeur, bloc, C):
    """Copie des étiquettes où chaque pixel que sa couleur n'explique pas prend la mieux ajustée : un filet trop mince pour avoir son propre
    aplat (le rose entre un bouton vert et le cadre) ne doit pas prendre la couleur d'en face. Seulement s'il prolonge un aplat de cette couleur."""
    avant, idx, norme = idx, idx.copy(), (C ** 2).sum(1)
    for y in range(0, len(rgb), bloc):
        z, i = rgb[y:y + bloc].astype(np.float32), idx[y:y + bloc]
        c = C[i]
        reste = np.linalg.norm(z - np.clip((z * c).sum(-1) / norme[i], 0, 1)[..., None] * c, axis=-1)
        yy, xx = np.nonzero(reste > RESTE_MAX)
        if len(yy):
            p = z[yy, xx]
            a = np.clip(p @ C.T / norme, 0, 1)
            i[yy, xx] = np.linalg.norm(p[:, None] - a[..., None] * C[None], axis=-1).argmin(1)
    for k in np.unique(idx[idx != avant]):
        nb, lab = cv2.connectedComponents((idx == k).astype(np.uint8), connectivity=8)
        relie = np.zeros(nb, bool)
        relie[lab[coeur == k + 1]] = True
        seul = (lab > 0) & ~relie[lab] & (idx != avant)
        idx[seul] = avant[seul]
    return idx


def etiqueter(rgb, couleurs=None, bloc=512):
    """Indice de couleur de chaque pixel, dans l'ordre de `couleurs` (COULEURS par défaut) ; les pixels de cerne prennent la couleur du plus proche aplat.

    Un bandeau ou un médaillon n'a que trois couleurs, bien distinctes : de plus petits aplats y sont sûrs, et le gris de leurs cernes n'est jamais du blanc."""
    C = np.array(list((couleurs or COULEURS).values()), np.float32)
    ecart_sur, part_sure = (ECART_TROIS, SUR_TROIS) if couleurs else (ECART_SUR, SUR)
    h, l = rgb.shape[:2]
    norme = (C ** 2).sum(1)
    sur = np.full((h, l), 255, np.uint8)
    for y in range(0, h, bloc):
        z = rgb[y:y + bloc].astype(np.float32)
        a = z @ C.T / norme
        d = np.sqrt(np.maximum(((z[:, :, None] - C[None, None]) ** 2).sum(-1), 0))
        k = d.argmin(-1)
        bon = (np.take_along_axis(d, k[..., None], -1)[..., 0] < ecart_sur) & (np.take_along_axis(a, k[..., None], -1)[..., 0] > part_sure)
        sur[y:y + bloc] = np.where(bon, k, 255)
    # aplat = au moins 2 x 2 pixels sûrs de la même couleur
    coeur = np.zeros((h, l), np.uint8)
    for k in range(len(C)):
        m = cv2.morphologyEx((sur == k).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        coeur[m > 0] = k + 1
    _, lab = cv2.distanceTransformWithLabels((coeur == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    table = np.zeros(int(lab.max()) + 1, np.uint8)
    table[lab[coeur > 0]] = coeur[coeur > 0] - 1
    return table[lab] if couleurs else _corriger(rgb, table[lab], coeur, bloc, C)


def cernes(noirceur):
    """Champ 0..1, à F.FINESSE fois la définition, du noir dont la réduction donne `noirceur` ; calcul long, donc gardé."""
    cle = hashlib.sha1(np.ascontiguousarray(noirceur).tobytes() + repr((noirceur.shape, F.FINESSE, F.LISSE, FLOU_REDUIT, TUILE, RECOUVRE, TOURS)).encode())
    return garder(cle.hexdigest(), lambda: (_cernes(noirceur) * 255).round().astype(np.uint8)).astype(np.float32) / 255


def _cernes(noirceur):
    k, (h, l) = F.FINESSE, noirceur.shape
    sortie = np.zeros((h * k, l * k), np.float32)
    avant, F.FLOU_SOURCE = F.FLOU_SOURCE, FLOU_REDUIT
    try:
        for y in range(0, h, TUILE):
            for x in range(0, l, TUILE):
                a, b, c, d = max(y - RECOUVRE, 0), max(x - RECOUVRE, 0), min(y + TUILE + RECOUVRE, h), min(x + TUILE + RECOUVRE, l)
                z = noirceur[a:c, b:d]
                if z.max() < .02:
                    continue
                y1, x1 = min(y + TUILE, h), min(x + TUILE, l)
                sortie[y * k:y1 * k, x * k:x1 * k] = F.restituer(z, TOURS)[(y - a) * k:(y1 - a) * k, (x - b) * k:(x1 - b) * k]
    finally:
        F.FLOU_SOURCE = avant
    return sortie


def tracer_aplats(etiquettes, native, m, teintes):
    """[(rang de la teinte, contours en px d'origine, coin du premier pixel en 0)] des aplats, à poser sur un fond noir.

    `etiquettes` : rang de la teinte de chaque pixel de la page ; `native` : image d'origine ; `m` : page -> image d'origine."""
    k, (h, l), C = F.FINESSE, native.shape[:2], np.array(teintes, np.float32)
    rangs = lambda v, axe: np.clip(np.round((v - m[axe, 2]) / m[axe, axe]).astype(int), 0, etiquettes.shape[1 - axe] - 1)
    c = C[etiquettes[rangs(np.arange(h), 1)[:, None], rangs(np.arange(l), 0)[None]]]
    clair = 1 - cernes(1 - np.clip((native * c).sum(-1) / (c ** 2).sum(-1), 0, 1).astype(np.float32))
    fines = etiquettes[rangs((np.arange(h * k) + .5) / k - .5, 1)[:, None], rangs((np.arange(l * k) + .5) / k - .5, 0)[None]]
    agrandi, T.SUR, sortie = T.SUR, 1, []                   # le champ est déjà plus fin que l'image : le tracé n'a pas à l'agrandir encore
    try:
        for q in range(len(C)):
            contours = _contours(fines, clair, q, k)
            if contours:
                sortie.append((q, contours))
    finally:
        T.SUR = agrandi
    return sortie


def _contours(fines, clair, q, k):
    """Contours, en px d'origine, des aplats de la teinte q ; `fines`, `clair` : teinte et part de couleur de chaque point, k par pixel dans chaque sens."""
    ici = (fines == q) & (clair > .5)
    nb, lab, st, _ = cv2.connectedComponentsWithStats(ici.astype(np.uint8), connectivity=4)
    contours = []
    for i in range(1, nb):
        x, y, a, b, n = (int(v) for v in st[i])
        if n < AIRE_MIN * k * k:
            continue
        x0, y0 = max(0, x - 4), max(0, y - 4)
        f = np.s_[y0:y + b + 4, x0:x + a + 4]
        z = np.where((fines[f] == q) & ((lab[f] == i) | ~ici[f]), clair[f], 0)
        for contour in T.tracer(z, niveau=.5, aire_min=AIRE_MIN * k * k, tol=.5, lissage=2.0, pas_coin=5.0):
            contours.append([(p + np.array([x0, y0])) / k for p in contour])
    return contours
