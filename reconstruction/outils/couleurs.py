"""Relève la couleur de chaque morceau de lettre sur la page originale."""
import cv2
import numpy as np
from canaux import maxi, mini
from comptes import lineaire
from coupes import droite, parts
from glyphes import dessiner

# Couleurs du texte dans l'édition numérique (RVB) : constantes d'une page à l'autre
PALETTE = {
    "noir": (0, 0, 0),
    "gris": (168, 168, 166),            # idgham / non prononcé
    "tafkhim": (0, 106, 148),           # emphase
    "qalqala": (0, 159, 227),
    "ghunna": (0, 150, 63),
    "madd_6": (178, 0, 98),
    "madd_4_5": (230, 0, 126),
    "madd_246": (239, 125, 0),
    "madd_2": (202, 152, 1),
}
NOMS = tuple(PALETTE)
_REF = cv2.cvtColor(np.array([list(PALETTE.values())], np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0]
CHROMA_MIN = 24
FONCE = 50              # minimum des canaux sous lequel un pixel est « foncé »
PETIT_SIGNE = 1500      # px
PART_MIN = 0.02
AIRE_MIN = 60           # px : plage de couleur prise en compte dans un morceau
AIRE_SURE = 80          # px : prise en compte même dans un très grand mot (tanwin vert collé à une lettre noire)
FLOU_JONCTION = 2.0     # px : la limite entre deux couleurs suit celle de l'original
PORTEE_LIMITE = 6       # px : la frontière entre deux couleurs est cherchée à cette distance de la première estimation
FIN = 4                 # la carte des couleurs est agrandie d'autant avant d'en tirer les contours
DOUX = 1.5              # px : lissage de l'escalier de ces contours
TOLERANCE = .35         # px : écart d'un polygone à son contour, hors des coupes
SUIT = .6               # px : un contour lissé plus loin de sa coupe la quitte (coin)
EMPRISE = 8             # px : portée d'une coupe autour de la frontière estimée
PRES, PLEIN = 2.6, 2.9  # px d'origine autour d'une frontière où l'on lit la coupe ; px de page qui les séparent du bord de la lettre
SUR, CONTREDIT = 2.0, 4 # une coupe est refusée si plus de CONTREDIT px, à plus de SUR px d'elle, sont clairement de l'autre couleur
AILLEURS, LOIN, CLAIRE, BORD = .75, 1, .2, .8       # px d'origine entre une coupe et un pixel que l'autre encre a gardé, au moins, et où le chercher ; part de la première encre dans ce pixel, papier qu'il porte, au plus
RECOUVRE = 5            # px : chaque couleur passe sous la suivante
MELANGE = ("tafkhim", "noir", "qalqala")        # le flou entre le noir et le bleu clair passe par le bleu foncé
MELANGE_MAX = 8.0       # px : épaisseur d'une telle bande ; un vrai morceau bleu foncé a au moins l'épaisseur du trait


def _classer_exact(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    d = ((lab[:, :, None, :] - _REF[None, None]) ** 2 * (0.35, 1, 1)).sum(-1)
    idx = d.argmin(-1).astype(np.uint8)
    neutre = maxi(rgb) - mini(rgb) < CHROMA_MIN       # ni bleu ni vert possible
    return np.where(neutre, np.where(mini(rgb) > 100, 1, 0), idx).astype(np.uint8)


def _table():
    """Réponse de _classer_exact au centre de chaque cube de 4 x 4 x 4 couleurs."""
    v = np.arange(64, dtype=np.uint8) * 4 + 2
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    return _classer_exact(np.stack([r, g, b], -1).reshape(64, -1, 3)).reshape(64, 64, 64)


_TABLE = _table()


def classer(rgb):
    """Indice de la couleur nominale la plus proche (espace Lab) par pixel."""
    q = rgb >> 2
    return _TABLE[q[..., 0], q[..., 1], q[..., 2]]


def seuil_fonce(aire):
    """Part max. de pixels foncés d'un élément gris (un petit signe peut toucher un voisin noir)."""
    return np.where(np.asarray(aire) < PETIT_SIGNE, 0.08, 0.05)


def est_grise(rgb, masque):
    """Vrai pour un signe entièrement gris, même assombri au bord par l'agrandissement."""
    z = rgb[masque]
    if not len(z):
        return False
    chroma = z.max(1).astype(int) - z.min(1)
    return bool(np.mean(z.min(1) < FONCE) < seuil_fonce(len(z)) and np.median(chroma) < CHROMA_MIN)


def _champ(m):
    """Influence d'une couleur autour de ses pixels sûrs ; très loin d'eux, la plus proche l'emporte."""
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), FLOU_JONCTION) + 1e-7 / (1 + cv2.distanceTransform(1 - m, cv2.DIST_L2, 5))


def _partage(surs, cles):
    return np.stack([_champ(surs[k]) for k in cles]).argmax(0)


def _sans_melange(surs, cles, masque):
    """Copie des pixels sûrs sans les bandes bleu foncé, minces, qui séparent un noir d'un bleu clair : c'est leur mélange, pas une encre."""
    fonce, *voisins = (NOMS.index(n) for n in MELANGE)
    if any(k not in cles for k in (fonce, *voisins)):
        return surs
    carte = np.where(masque, _partage(surs, cles), -1)
    ici = (carte == cles.index(fonce)).astype(np.uint8)
    nb, lab = cv2.connectedComponents(ici, connectivity=8)
    prof = cv2.distanceTransform(ici, cv2.DIST_L2, 5)
    reste = surs[fonce].copy()
    for i in range(1, nb):
        bande = lab == i
        autour = cv2.dilate(bande.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if 2 * prof[bande].max() < MELANGE_MAX and all((carte[autour] == cles.index(k)).any() for k in voisins):
            reste[bande] = 0
    return {**surs, fonce: reste}


def _simplifier(p, droites, pres):
    """Polygone d'un contour fermé dense `p` (px) ; le long d'une coupe droite, là où la lettre passe, il suit exactement cette droite.

    `droites` : [(nx, ny, d)] ; `pres(p)` : rang de la coupe dont chaque point relève, ou -1."""
    rang = pres(p)
    for k, (nx, ny, d) in enumerate(droites):
        rang[(rang == k) & (np.abs(p @ (nx, ny) - d) > SUIT)] = -1
    change = np.flatnonzero(rang != np.roll(rang, 1))
    if not len(change):
        return cv2.approxPolyDP(p.astype(np.float32)[:, None], TOLERANCE, True)[:, 0]
    p, rang = np.roll(p, -change[0], 0), np.roll(rang, -change[0])
    bornes, morceaux = [*(change - change[0]), len(p)], []
    for a, b in zip(bornes, bornes[1:]):
        if rang[a] >= 0:
            nx, ny, d = droites[rang[a]]
            bouts = p[[a, b - 1]]
            morceaux.append(bouts - (bouts @ (nx, ny) - d)[:, None] * (nx, ny))
        else:
            morceaux.append(cv2.approxPolyDP(p[a:b].astype(np.float32)[:, None], TOLERANCE, False)[:, 0])
    return np.vstack(morceaux)


def _bords(z, droites, pres):
    """Contours, en px, d'un masque agrandi FIN fois : polygones sans leur escalier, sauf le long des coupes, exactes."""
    y, x = np.nonzero(z)
    a, b = max(0, x.min() - FIN), max(0, y.min() - FIN)
    cs, _ = cv2.findContours(z[b:y.max() + FIN + 1, a:x.max() + FIN + 1], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    r = int(3 * DOUX * FIN)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / (DOUX * FIN)) ** 2)
    k /= k.sum()
    sortie = []
    for c in cs:
        if cv2.contourArea(c) <= 20 * FIN * FIN:
            continue
        p = np.take(c[:, 0].astype(np.float64), np.arange(-r, len(c) + r), axis=0, mode="wrap")
        p = np.column_stack([np.convolve(p[:, i], k, "valid") for i in (0, 1)])
        sortie.append(_simplifier((p + .5 + (a, b)) / FIN, droites, pres))
    return sortie


def _limites(carte, cles, zone, masque):
    """Carte où la frontière de deux couleurs passe au milieu de leur mélange, lu dans l'échelle où l'éditeur additionne les encres.

    Au bord de la lettre, le blanc du papier s'y ajoute : on le sépare du mélange avant de juger."""
    carte, lin = carte.copy(), lineaire(zone).astype(np.float32) / 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PORTEE_LIMITE + 1,) * 2)
    for i in range(len(cles)):
        for j in range(i + 1, len(cles)):
            a, b = (cv2.dilate((carte == q).astype(np.uint8), k) > 0 for q in (i, j))
            bande = a & b & masque & np.isin(carte, (i, j))
            if not bande.any():
                continue
            ci, cj = (lineaire(np.array(PALETTE[NOMS[cles[q]]], np.uint8)).astype(np.float32) / 255 for q in (i, j))
            base = np.column_stack([1 - ci, cj - ci])
            blanc, autre = np.linalg.lstsq(base, (lin[bande] - ci).T, rcond=None)[0]
            part = np.full(carte.shape, np.nan, np.float32)
            part[bande] = np.where(blanc < .7, autre / np.maximum(1 - blanc, .3), np.where(carte[bande] == j, 1, 0))
            part = np.where(np.isnan(part), (carte == j).astype(np.float32), np.clip(part, 0, 1))
            part = cv2.GaussianBlur(part, (0, 0), .8)
            carte[bande] = np.where(part[bande] > .5, j, i)
    return carte


def _restes(native, coupe, ci, cj, xs, ys):
    """Points (ys, xs), en px d'origine, situés d'un côté de la coupe et clairement restés de la couleur de l'autre : 0 aucun, 1 couleur ci, 2 couleur cj.

    Là où deux lettres se touchent, l'éditeur n'a coupé que le trait : le bord arrondi de la lettre voisine garde sa couleur au-delà de la droite.
    Un point trop près de la coupe, dont le pixel mêle les deux encres, suit celui qui est plus loin d'elle."""
    nx, ny, d = coupe
    x, y = np.meshgrid(xs, ys)
    v = nx * x + ny * y - d
    pousse = np.where(v > 0, 1, -1) * np.maximum(LOIN - np.abs(v), 0)
    c, r = (np.clip(np.floor(q).astype(int), 0, native.shape[1 - e] - 1) for e, q in enumerate((x + nx * pousse, y + ny * pousse)))
    a, b = (c.min(), r.min()), (c.max() + 1, r.max() + 1)
    z = native[a[1]:b[1], a[0]:b[0]]
    part = parts(z.reshape(-1, 3), ci, cj, BORD).reshape(z.shape[:2])
    centre = (np.arange(a[0], b[0]) + .5)[None] * nx + (np.arange(a[1], b[1]) + .5)[:, None] * ny - d
    with np.errstate(invalid="ignore"):
        reste = np.where((centre > AILLEURS) & (part < CLAIRE), 1, np.where((centre < -AILLEURS) & (part > 1 - CLAIRE), 2, 0))
    return reste[r - a[1], c - a[0]]


def _couper(carte, surs, idx, cles, masque, prof, origine, coin):
    """(carte agrandie FIN fois dont chaque frontière est la droite où l'éditeur a coupé, ces droites en px de la carte, rang de la coupe dont relève un point).

    `surs` : pixels dont la couleur ne fait aucun doute ; `idx` : couleur la plus proche de chaque pixel ; `origine` : (image d'origine, matrice page -> original), ou None ; une frontière qu'aucune droite n'explique reste celle de `carte`."""
    fine = np.repeat(np.repeat(carte, FIN, 0), FIN, 1).astype(np.int16)
    aucune = lambda p: np.full(len(p), -1)
    if origine is None:
        return fine, [], aucune
    native, m = origine
    k, t = np.array([m[0, 0], m[1, 1]]), np.array([m[0, 2], m[1, 2]])
    bord, qui, paires = np.zeros(carte.shape, np.int32), 0, []
    for i in range(len(cles)):
        for j in range(i + 1, len(cles)):
            f = (cv2.dilate(((carte == i) & masque).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (carte == j) & masque
            nb, lab = cv2.connectedComponents(cv2.dilate(f.astype(np.uint8), np.ones((3, 3), np.uint8)))
            for c in range(1, nb):
                qui += 1
                bord[f & (lab == c)] = qui
                paires.append((i, j))
    if not qui:
        return fine, [], aucune
    loin, voisin = cv2.distanceTransformWithLabels((bord == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    table = np.zeros(voisin.max() + 1, np.int32)
    table[voisin[bord > 0]] = bord[bord > 0]
    proche = np.where(loin <= EMPRISE, table[voisin], 0)         # chaque point relève de la frontière la plus proche
    droites, rangs = [], np.full(qui + 1, -1)
    for c, (i, j) in enumerate(paires, 1):
        y, x = np.nonzero(bord == c)
        if not len(x):                                          # frontière entièrement reprise par celle d'une troisième couleur
            continue
        p = (np.column_stack([x, y]) + coin) * k + t + .5
        a, b = np.floor(p.min(0) - 3).astype(int), np.ceil(p.max(0) + 3).astype(int)
        q = np.stack(np.meshgrid(np.arange(a[0], b[0]), np.arange(a[1], b[1])), -1).reshape(-1, 2)
        d = np.sqrt(((q[:, None] + .5 - p[None]) ** 2).sum(-1)).min(1)
        u = np.clip(np.round((q - t) / k - coin).astype(int), 0, np.array(carte.shape[::-1]) - 1)
        q, u = (v[(d < PRES) & (prof[u[:, 1], u[:, 0]] > PLEIN) & np.isin(carte[u[:, 1], u[:, 0]], (i, j))] for v in (q, u))
        l = droite(q, parts(native[q[:, 1], q[:, 0]], PALETTE[NOMS[cles[i]]], PALETTE[NOMS[cles[j]]])) if len(q) else None
        if l is None:
            continue
        n = np.array(l[:2]) * k                                 # la même droite, en px de la carte
        s = np.hypot(*n)
        n, d = n / s, (l[2] - np.dot(l[:2], (np.array(coin) - .5) * k + t + .5)) / s
        gris = NOMS.index("gris") in (cles[i], cles[j])         # le bord d'une lettre noire est gris : seul le coeur du trait y fait foi
        a, b = ((surs[q] > 0) if gris else (idx == q) & masque for q in (cles[i], cles[j]))
        y, x = np.nonzero((proche == c) & (a | b))
        v = (np.column_stack([x, y]) + .5) @ n - d
        if ((np.abs(v) > SUR) & ((v > 0) != b[y, x])).sum() > CONTREDIT:       # deux signes qui se touchent, et non un trait coupé
            continue
        rangs[c] = len(droites)
        droites.append((*n, d))
        ici = (proche == c) & ((carte == i) | (carte == j))
        y, x = np.nonzero(ici)
        z = (slice(y.min() * FIN, (y.max() + 1) * FIN), slice(x.min() * FIN, (x.max() + 1) * FIN))
        ou = np.repeat(np.repeat(ici[y.min():y.max() + 1, x.min():x.max() + 1], FIN, 0), FIN, 1)
        xs, ys = ((np.arange(z[1 - e].start, z[1 - e].stop) + .5) / FIN for e in (0, 1))
        cote = np.where(n[0] * xs[None] + n[1] * ys[:, None] > d, j, i)
        restes = _restes(native, l, *(PALETTE[NOMS[cles[q]]] for q in (i, j)), *((v - .5 + coin[e]) * k[e] + t[e] + .5 for e, v in enumerate((xs, ys))))
        cote = np.where(restes == 1, i, np.where(restes == 2, j, cote))
        fine[z] = np.where(ou, cote, fine[z])
    couvre = cv2.dilate(masque.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    releve = np.where(couvre, rangs[proche], -1)

    def pres(p):
        u = np.clip(p.astype(int), 0, np.array(carte.shape[::-1]) - 1)
        return releve[u[:, 1], u[:, 0]].copy()

    return fine, droites, pres


def regions(rgb, contours, sx, sy, tx, ty, origine=None):
    """Couleurs d'un morceau : liste [(nom, polygone|None)] ; polygone en px page ; `origine` : (image d'origine, matrice page -> original), où lire les coupes."""
    pts = np.vstack([c.pts * (sx, -sy) + (tx, ty) for c in contours])
    marge = 12
    x0, y0 = np.floor(pts.min(0)).astype(int) - marge
    x1, y1 = np.ceil(pts.max(0)).astype(int) + marge
    x0, y0 = max(0, x0), max(0, y0)
    zone = rgb[y0:y1, x0:x1]
    masque = dessiner(contours, sx, sy, tx - x0, ty - y0, zone.shape[:2]) > 127
    prof = cv2.distanceTransform(masque.astype(np.uint8), cv2.DIST_L2, 5)
    locale = cv2.dilate(prof, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))       # demi-épaisseur du trait à cet endroit
    coeur = masque & (prof >= np.minimum(4.0, 0.55 * locale))       # coeur des traits : les bords mêlent deux couleurs
    idx = classer(zone)
    votes = {k: int((coeur & (idx == k)).sum()) for k in np.unique(idx[coeur])}
    total = sum(votes.values())
    if not total:
        return [("noir", None)], 0.0
    if est_grise(zone, masque):
        return [("gris", None)], 1.0
    principal = max(votes, key=votes.get)
    purete = votes[principal] / total
    surs = {}
    for k, n in votes.items():
        m = (coeur & (idx == k)).astype(np.uint8)
        nb, _, st, _ = cv2.connectedComponentsWithStats(m)
        gros = max((st[i, cv2.CC_STAT_AREA] for i in range(1, nb)), default=0)
        if k == principal or (gros >= AIRE_MIN and (n / total >= PART_MIN or gros >= AIRE_SURE)):
            surs[k] = m
    if len(surs) == 1:
        return [(NOMS[principal], None)], purete
    cles = sorted(surs, key=lambda k: -votes[k])
    surs = _sans_melange(surs, cles, masque)
    cles = [k for k in cles if surs[k].any()]
    carte = _limites(_partage(surs, cles), cles, zone, masque)
    fine, droites, pres = _couper(carte, surs, idx, cles, masque, prof, origine, (x0, y0))
    sortie, dessous = [], np.ones((RECOUVRE * FIN + 1,) * 2, np.uint8)
    for i, k in enumerate(cles):
        ici = (fine == i).astype(np.uint8)
        zone_k = np.where(fine > i, cv2.dilate(ici, dessous), ici).astype(np.uint8)       # chaque couleur passe sous les suivantes : aucun jour entre elles
        if not (zone_k[::FIN, ::FIN].astype(bool) & masque).any():
            continue
        polys = [q + (x0, y0) for q in _bords(zone_k, droites, pres)]
        sortie.append((NOMS[k], polys))
    return sortie, purete
