"""Affinage de toute une page : chaque signe est ajusté jusqu'à redonner les comptes de points de l'éditeur (comptes.py, rapide.py).

Coordonnées en px de l'image d'origine, coin du premier pixel en (0, 0)."""
import gzip
import hashlib
import os
import pickle
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np
from canaux import maxi, mini
from couleurs import PALETTE, classer
from coupes import encre
from comptes import GRIS_PLEIN, assembler_contours, compter, lire_comptes, points_couverts
from noeuds import TOLERANCE, en_cubiques, premiers_noeuds
from rapide import ajuster_groupes, ajuster_ici
from trace import polyligne

CALCUL = bytes.fromhex("7e5b949376c1b267e7cb958ea4869c74ef4cd0df")        # à changer dès que l'ajustement donne d'autres courbes : les résultats gardés ne servent plus
INSISTE = b"2"          # de même, pour ce qu'`insister` y ajoute
GARDE = Path(__file__).resolve().parents[1] / "cache-courbes"
MARGE = 3               # px gardés autour d'un signe
SOUDE = .4              # px : épaisseur en trop d'un côté de cadre
RANGEES = 4             # rangées sans couleur, au moins, pour y lire le côté d'un cadre
LIBRE = 4               # points d'un pixel que le filet d'un carré doit laisser voir pour qu'on y lise la lettre
FROLE = 2               # px entre une lettre et un pixel relu autrement, au plus, pour qu'elle soit reprise
COLORE, RECOUVERT = 60, 2       # écart de canaux d'une encre colorée ; px de filet qu'elle doit cacher
FENTE, PAPIER, HAUTE = 3, 8, 3  # px de large d'une fente de découpe, au plus ; papier qu'elle laisse voir, en seizièmes de px, au plus ; rangées, au moins
PROCHE = 12             # écart de canal d'un pixel à l'encre pure qu'il porte
NEUTRE = 14             # écart de canaux d'un gris
# réglés sur des pixels cachés au calcul : régularité, écart qui fait reprendre une courbe, gain exigé d'un noeud de plus, passes, tours d'ensemble,
# tours locaux, retrait des noeuds superflus, marge (px) dans laquelle l'accord doit tenir, coût d'un radian de virage
REGLAGES = (.3, 1, 1, 4, 14, 6, 0, .02, 5)
# autres départs d'un groupe de signes dont il reste un amas de pixels faux : [(réglages, tolérance du premier jeu de noeuds, px)]
DEPARTS = ((REGLAGES, TOLERANCE), ((.1, 1, 1, 6, 20, 8, 0, .02, 5), TOLERANCE), ((.1, 1, 1, 6, 20, 8, 0, .02, 2), .4), ((.3, 1, 1, 6, 20, 8, 0, .02, 5), TOLERANCE))
GRAIN = 2               # seizièmes : un pixel isolé si pâle est une poussière, qui ne doit pas cacher le bord de la lettre voisine
FAUX, AMAS = 2, 10      # seizièmes : écart d'un pixel faux, et somme de ceux d'un amas, qui font chercher un autre départ
CLAIR, TOUCHE = .15, 8  # part la plus claire d'un côté de cadre, où aucune lettre ne le touche ; seizièmes de plus qui trahissent une lettre


def _dilater(m, cote=3):
    return cv2.dilate(m.astype(np.uint8), np.ones((cote, cote), np.uint8)) > 0


def lire_page(native):
    """(comptes 0..16 de toute la page, écart au palier, pixels sûrs) ; l'encre pleine est noire ou vive (un canal à zéro), ou grise (lettres muettes).

    Un pixel où se mêlent encre grise et encre pleine n'a pas de compte lisible : il n'est pas sûr."""
    m = mini(native)
    neutre = maxi(native).astype(np.int16) - m < NEUTRE
    coeur = neutre & (np.abs(m.astype(np.float32) - GRIS_PLEIN) <= 4.5)
    coeur &= cv2.boxFilter(coeur.astype(np.float32), -1, (3, 3), normalize=False) >= 4.5
    sombre = m < 140
    pres_gris, pres_sombre = _dilater(coeur), _dilater(sombre)
    aucun = ~pres_gris & ~pres_sombre
    gris = (pres_gris & ~pres_sombre) | (aucun & _dilater(coeur, 5) & ~_dilater(sombre, 5))
    q0, e0 = lire_comptes(m)
    q1, e1 = lire_comptes(m, GRIS_PLEIN)
    return np.where(gris, q1, q0), np.where(gris, e1, e0), ~(pres_gris & pres_sombre)


def grouper(signes, forme):
    """(étiquette du signe le plus proche par pixel (0 : aucun), boîtes, groupes de signes dont les encres se touchent presque)."""
    H, L = forme
    lab, parent, boites = np.zeros(forme, np.int32), list(range(len(signes))), []

    def racine(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, contours in enumerate(signes):
        a = np.vstack(contours)
        x0, y0 = np.maximum(np.floor(a.min(0)).astype(int) - MARGE, 0)
        x1, y1 = np.minimum(np.ceil(a.max(0)).astype(int) + MARGE, (L, H))
        q = compter(points_couverts(*assembler_contours([c - (x0, y0) for c in contours]), y1 - y0, x1 - x0))
        d, vue = _dilater(q > 0), lab[y0:y1, x0:x1]
        for k in np.unique(vue[d]):
            if k:
                parent[racine(k - 1)] = racine(i)
        vue[d & ((q > 0) | (vue == 0))] = i + 1
        boites.append((x0, y0, x1, y1))
    groupes = {}
    for i in range(len(signes)):
        groupes.setdefault(racine(i), []).append(i)
    return lab, boites, list(groupes.values())


def domaine_de(comptes, surs, lab, membres, grain=0):
    """Pixels qui parlent de ces signes et d'eux seuls : ni encre étrangère (filet, ornement), de plus de `grain` seizièmes, ni mélange illisible."""
    propre = np.isin(lab, membres)
    etranger = (comptes > grain) & ~propre & (lab == 0)
    return propre & surs & ~_dilater(etranger)


def affiner_page(native, signes):
    """Lettres d'une page : voir `affiner_signes`."""
    comptes, _, surs = lire_page(native)
    return affiner_signes(comptes, surs, signes)


def comptes_noirs(native):
    """Comptes de l'encre noire seule, sur fond blanc ou crème : leur canal le plus clair est à 255."""
    return lire_comptes(maxi(native))[0]


def comptes_blancs(native, canal=0):
    """Comptes d'une écriture blanche sur un fond dont `canal` est à zéro (le vert des bandeaux n'a pas de rouge)."""
    return (16 - lire_comptes(native[:, :, canal])[0]).astype(np.int16)


def filets_droits(comptes, boite, epaisseur, colores=None):
    """Bords (extérieur, intérieur) de chaque côté d'un cadre rectangulaire noir, au quart de pixel près : [(x, x), (y, y), (x, x), (y, y)] pour gauche, haut, droite, bas.

    `boite` : intérieur approché du cadre, en px d'origine ; `colores` : pixels d'une encre colorée. Chaque côté est lu là où aucune lettre ne le touche,
    ce qui ne pourrait qu'y ajouter du noir ; les rangées où une lettre colorée passe ne comptent pas."""
    x0, y0, x1, y1 = boite
    sortie = []
    colores = np.zeros(comptes.shape, bool) if colores is None else colores
    for bord, signe, a, b, image, vives in ((x0, -1, y0, y1, comptes, colores), (y0, -1, x0, x1, comptes.T, colores.T), (x1, 1, y0, y1, comptes, colores), (y1, 1, x0, x1, comptes.T, colores.T)):
        milieu = bord + signe * epaisseur / 2
        m = int(np.floor(milieu))
        d, f = m - int(np.ceil(epaisseur)) - 1, m + int(np.ceil(epaisseur)) + 2
        rangees = slice(int(np.ceil(a)) + 1, max(int(np.floor(b)) - 1, int(np.ceil(a)) + 2))
        nettes = ~vives[rangees, d:f].any(1)
        cote = np.sort(image[rangees, d:f][nettes if nettes.sum() >= RANGEES else slice(None)], 0)
        libres = (cote <= cote[int(CLAIR * (len(cote) - 1))] + TOUCHE).sum(0)       # rangées qu'aucune lettre ne noircit
        profil = cote[(libres - 1) // 2, np.arange(cote.shape[1])] / 16
        plein = np.flatnonzero(profil >= .99)
        if not len(plein):                                  # filet plus fin que prévu : on garde la mesure de départ
            sortie.append((bord + signe * epaisseur, bord))
            continue
        g, h = plein[np.abs(plein + d + .5 - milieu).argmin()], 0
        h = g
        while g - 1 in plein:
            g -= 1
        while h + 1 in plein:
            h += 1
        bas, haut = d + g - (profil[g - 1] if g else 0), d + h + 1 + (profil[h + 1] if h + 1 < len(profil) else 0)
        sortie.append((bas, haut) if signe < 0 else (haut, bas))
    traits = [abs(h - b) for h, b in sortie]
    juste = sorted(traits)[1]                               # les quatre côtés ont le même trait : un côté bien plus épais est soudé à une lettre sur toute sa longueur
    return [(b + s * juste, b) if t > juste + SOUDE else (h, b) for (h, b), t, s in zip(sortie, traits, (-1, -1, 1, 1))]


def aire_filet(cotes, forme):
    """Part (0..1) de chaque pixel couverte par le filet d'un cadre ; `cotes` : résultat de `filets_droits`."""
    def plein(k):
        (a, b, c, d), (H, L) = (v[k] for v in cotes), forme
        x, y = np.arange(L), np.arange(H)
        return np.clip(np.minimum(y + 1, d) - np.maximum(y, b), 0, 1)[:, None] * np.clip(np.minimum(x + 1, c) - np.maximum(x, a), 0, 1)[None]
    return plein(0) - plein(1)


def sans_filets(comptes, surs, filets):
    """(comptes, pixels sûrs) des lettres seules : le filet noir d'un carré, toujours posé par-dessus elles, en est retiré.

    Dans un pixel que le filet couvre en partie, le reste dit encore si la lettre y passe ; dans un pixel couvert, rien n'est lisible."""
    comptes, surs = comptes.copy(), surs.copy()
    for cotes in filets:
        a, b, c, d = (int(np.floor(v[0])) for v in cotes)
        z = (slice(max(b - 1, 0), d + 2), slice(max(a - 1, 0), c + 2))
        f = np.round(16 * aire_filet([(u - (z[1 - i % 2].start), v - (z[1 - i % 2].start)) for i, (u, v) in enumerate(cotes)], comptes[z].shape))
        libre = 16 - f
        reste = np.maximum(comptes[z] - f, 0)
        lettre = np.where(reste <= 1, 0, np.where(reste >= libre - 1, 16, np.round(16 * reste / np.maximum(libre, 1))))
        comptes[z] = np.where(f == 0, comptes[z], np.where(libre >= LIBRE, lettre, 0)).astype(comptes.dtype)
        surs[z] &= (f == 0) | (libre >= LIBRE)
    return comptes, surs


def recouvert(native, cotes):
    """Vrai si une lettre colorée passe par-dessus le filet noir de ce cadre (quelques cas dans la seconde moitié du livre)."""
    a, b, c, d = (int(v[0]) for v in cotes)
    z = native[b:d + 1, a:c + 1]
    plein = aire_filet([(v[0] - (a, b)[i % 2], v[1] - (a, b)[i % 2]) for i, v in enumerate(cotes)], z.shape[:2]) > .999
    return int((plein & (maxi(z).astype(np.int16) - mini(z) > COLORE)).sum()) >= RECOUVERT


def jointures(native, comptes):
    """Comptes où sont relus les pixels à la jointure de deux encres vives qui n'ont pas le même canal à zéro (bleu et orange) : leur mélange paraît pâle, mais n'est pas du papier."""
    sortie = comptes.copy()
    vives = {n: np.array(c, np.uint8) for n, c in PALETTE.items() if max(c) - min(c) > COLORE}
    pres = {n: _dilater(np.abs(native.astype(np.int16) - c).max(2) <= PROCHE) for n, c in vives.items()}
    for (n, c), (o, d) in combinations(vives.items(), 2):
        if int(c.argmin()) == int(d.argmin()):
            continue
        ici = pres[n] & pres[o]
        if ici.any():
            sortie[ici] = np.round(16 * encre(native[ici], c, d)).astype(sortie.dtype)
    return sortie


def sans_fentes(native, comptes, surs):
    """(comptes, pixels sûrs) où est comblée la fente que la découpe de l'éditeur laisse parfois entre deux couleurs d'un même trait.

    Ce n'est pas un espace entre deux signes : moins d'un demi-pixel de papier en tout, entre deux encres pleines de couleurs différentes, sur plusieurs rangées."""
    comptes, surs = comptes.copy(), surs.copy()
    ton = np.where(comptes >= 15, classer(native).astype(np.int16), -1)
    for large in range(1, FENTE + 1):
        g, d = ton[:, :-large - 1], ton[:, large + 1:]
        manque = sum(16 - comptes[:, k:k + g.shape[1]].astype(np.int16) for k in range(1, large + 1))
        ici = (g >= 0) & (d >= 0) & (g != d) & (manque > 0) & (manque <= PAPIER)
        ici = cv2.morphologyEx(ici.astype(np.uint8), cv2.MORPH_OPEN, np.ones((HAUTE, 1), np.uint8)) > 0
        for k in range(1, large + 1):
            comptes[:, k:k + g.shape[1]][ici] = 16
            surs[:, k:k + g.shape[1]][ici] = True
    return comptes, surs


def _bouche(contour, comptes):
    """Vrai pour le contour d'un trou que l'encre remplit une fois la fente comblée."""
    (x0, y0), (x1, y1) = np.floor(contour.min(0)).astype(int), np.ceil(contour.max(0)).astype(int)
    return x1 - x0 <= FENTE + 1 and comptes[y0:y1, x0:x1].min() >= 15


def lire_lettres(native, filets):
    """(comptes, pixels sûrs) des lettres seules : ni filet de carré, ni fente de découpe, ni mélange de deux encres pris pour du papier."""
    comptes, _, surs = lire_page(native)
    return sans_filets(*sans_fentes(native, jointures(native, comptes), surs), filets)


def reprendre(native, signes, resultat, filets):
    """Résultat d'`affiner_page` où sont ajustés de nouveau les signes dont elle lit mal quelques pixels : au ras du filet d'un carré, et là où deux couleurs vives se joignent."""
    courbes, ecarts, vus = resultat
    comptes, _, surs = lire_page(native)
    justes, lisibles = lire_lettres(native, filets)
    autour = _dilater((justes != comptes) | (lisibles != surs), 2 * FROLE + 1)
    lab, _, groupes = grouper(signes, comptes.shape)
    touches = {i - 1 for i in np.unique(lab[autour & (justes > 0)]) if i}
    rangs = sorted(i for g in groupes if touches & set(g) for i in g)
    if not rangs:
        return resultat
    neuves, e2, v2 = affiner_signes(justes, lisibles, [[c for c in signes[i] if not _bouche(c, justes)] for i in rangs])
    courbes = list(courbes)
    for i, c in zip(rangs, neuves):
        courbes[i] = c
    return courbes, np.where(v2, e2, ecarts), vus | v2


def affiner_signes(comptes, surs, signes, reglages=REGLAGES, fils=1):
    """(courbes [contour (k, 4, 2)...] de chaque signe, écarts restants de toute la page en seizièmes, pixels contrôlés).

    Calcul long : le résultat est gardé, et repris tant que rien de ce qui le détermine ne change."""
    h = hashlib.sha1(CALCUL + repr(reglages).encode())
    for a in (comptes, surs, *(c for s in signes for c in s)):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr([[len(c) for c in s] for s in signes]).encode())
    premier = _garde(h.hexdigest(), lambda: _affiner(comptes, surs, signes, reglages, fils))
    h.update(INSISTE + repr((DEPARTS, FAUX, AMAS)).encode())
    return _garde(h.hexdigest(), lambda: insister(comptes, surs, signes, premier, fils))


def _garde(cle, calcul):
    """Résultat gardé sous cette clé, calculé la première fois."""
    fichier = GARDE / f"{cle}.pkl"
    if fichier.exists():
        try:
            return pickle.loads(gzip.decompress(fichier.read_bytes()))
        except PermissionError:                             # en cours de remplacement par un autre processus : on le recalcule
            pass
    resultat = calcul()
    GARDE.mkdir(exist_ok=True)
    provisoire = fichier.with_suffix(f".{os.getpid()}.tmp")
    provisoire.write_bytes(gzip.compress(pickle.dumps(resultat), 1))
    try:
        provisoire.replace(fichier)
    except PermissionError:                                 # un autre processus vient d'écrire le même résultat, ou le lit
        provisoire.unlink(missing_ok=True)
        if not fichier.exists():
            raise
    return resultat


def _fenetre(boites, g):
    """Fenêtre (lignes, colonnes) d'un groupe de signes."""
    (x0, y0), (x1, y1) = np.min([boites[i][:2] for i in g], 0), np.max([boites[i][2:] for i in g], 0)
    return slice(y0, y1), slice(x0, x1)


def _lot(comptes, surs, signes, lab, g, z, tol, grain=0):
    """Données d'un groupe pour l'ajusteur ; `tol` : tolérance du premier jeu de noeuds ; `grain` : voir `domaine_de`."""
    contours = [(s, *c) for s, i in enumerate(g) for c in premiers_noeuds([c - (z[1].start, z[0].start) for c in signes[i]], tol)]
    return comptes[z], domaine_de(comptes[z], surs[z], lab[z], [i + 1 for i in g], grain), contours


def _regarder(comptes, surs, courbes, ecarts, vus, lab, boites, groupes):
    """Contrôle aussi, sur place, les pixels qu'une poussière voisine avait fait écarter."""
    for g in groupes:
        z = _fenetre(boites, g)
        neufs = domaine_de(comptes[z], surs[z], lab[z], [i + 1 for i in g], GRAIN) & ~vus[z]
        if neufs.any():
            contours = [polyligne(c, 24) - (z[1].start, z[0].start) for i in g for c in courbes[i]]
            ecarts[z][neufs] = (comptes[z].astype(int) - compter(points_couverts(*assembler_contours(contours), *neufs.shape)))[neufs]
            vus[z][neufs] = True


def _amas_faux(ecarts, vus):
    """Pixels contrôlés des amas de désaccord trop lourds pour être laissés."""
    e = np.abs(ecarts.astype(np.int32)) * vus
    nb, lab = cv2.connectedComponents((e >= FAUX).astype(np.uint8), connectivity=8)
    lourds = np.bincount(lab.ravel(), e.ravel(), nb) >= AMAS
    lourds[0] = False
    return lourds[lab]


def _virage(courbes):
    """Somme des virages, en radians, le long de contours fermés (k, 4, 2)."""
    total, t = 0.0, np.linspace(0, 1, 12, endpoint=False)[:, None]
    for q in courbes:
        p = np.concatenate([(1 - t) ** 3 * s[0] + 3 * t * (1 - t) ** 2 * s[1] + 3 * t * t * (1 - t) * s[2] + t ** 3 * s[3] for s in q])
        d = np.roll(p, -1, 0) - p
        d = d[np.hypot(*d.T) > 1e-6]
        a = np.arctan2(d[:, 1], d[:, 0])
        total += float(np.abs(np.angle(np.exp(1j * (np.roll(a, -1) - a)))).sum())
    return total


def _cout(ecarts, dom, courbes):
    """Ce que l'ajusteur cherche à réduire : carrés des écarts, un seizième étant l'incertitude de lecture, et virages superflus."""
    return float((np.maximum(np.abs(ecarts[dom].astype(np.float64)) - 1, 0) ** 2).sum()) + REGLAGES[-1] * _virage(courbes)


def insister(comptes, surs, signes, resultat, fils=1):
    """Résultat d'`affiner_signes` où les groupes qui gardent un amas de pixels faux sont ajustés de nouveau depuis d'autres départs ; le meilleur l'emporte.

    Une descente peut s'arrêter dans un creux qui n'est pas le plus bas : pointe manquée, bosse très plate, petit coin de trop."""
    courbes, ecarts, vus = list(resultat[0]), resultat[1].copy(), resultat[2].copy()
    lab, boites, groupes = grouper(signes, comptes.shape)
    _regarder(comptes, surs, courbes, ecarts, vus, lab, boites, groupes)
    touches = {i - 1 for i in np.unique(lab[_amas_faux(ecarts, vus)]) if i}
    repris = [(g, _fenetre(boites, g)) for g in groupes if touches & set(g)]
    if not repris:
        return resultat
    domaines = [domaine_de(comptes[z], surs[z], lab[z], [i + 1 for i in g], GRAIN) for g, z in repris]
    couts = [_cout(ecarts[z], d, [c for i in g for c in courbes[i]]) for (g, z), d in zip(repris, domaines)]
    for reglages, tol in DEPARTS:
        lots = [_lot(comptes, surs, signes, lab, g, z, tol, GRAIN) for g, z in repris]
        for k, ((noeuds, e), (g, z), (_, dom, contours)) in enumerate(zip(ajuster_ici(lots, reglages, fils), repris, lots)):
            neuves = [en_cubiques(n) for n in noeuds]
            cout = _cout(e, dom, neuves)
            if cout >= couts[k]:
                continue
            couts[k] = cout
            ecarts[z][dom] = e[dom]
            for i in g:
                courbes[i] = []
            for q, (s, _, _) in zip(neuves, contours):
                courbes[g[s]].append(q + (z[1].start, z[0].start))
    return courbes, ecarts, vus


def _affiner(comptes, surs, signes, reglages, fils):
    lab, boites, groupes = grouper(signes, comptes.shape)
    lots, places = [], []
    for g in groupes:
        z = _fenetre(boites, g)
        lots.append(_lot(comptes, surs, signes, lab, g, z, TOLERANCE))
        places.append((g, z, lots[-1][2]))
    sortie, ecarts, vus = [[] for _ in signes], np.zeros(comptes.shape, np.int8), np.zeros(comptes.shape, bool)
    for (noeuds, e), (g, z, contours), (_, dom, _) in zip(ajuster_groupes(lots, reglages, fils), places, lots):
        ecarts[z][dom], vus[z][dom] = e[dom], True
        for n, (s, _, _) in zip(noeuds, contours):
            sortie[g[s]].append(en_cubiques(n) + (z[1].start, z[0].start))
    return sortie, ecarts, vus
