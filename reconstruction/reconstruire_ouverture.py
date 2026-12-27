"""Pages 1 et 2 (al-Fâtiha et début d'al-Baqara) : enluminure, bandeau, texte, légende et gloses.

L'export numérique a fait virer trois couleurs dans un rectangle en bas de la page 2 : elles sont rétablies, le dessin est le sien."""
import json
import sys
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np

OR_PASTILLE = (251, 186, 0)     # la pastille « madd 2 » est plus claire que la couleur du texte
RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import bandeaux as B                                                  # noqa: E402
import decor as D                                                     # noqa: E402
import enluminure as E                                                # noqa: E402
import finesse as F                                                   # noqa: E402
import reconstruire as R                                              # noqa: E402
from couleurs import regions                                          # noqa: E402
from canaux import maxi, mini                                               # noqa: E402
import lettres as L                                                   # noqa: E402
from dedouble import FIN, dedoubler, matrice_fine, reduire            # noqa: E402
from lettres import couverture, effacer, tracer_lettres               # noqa: E402
from pdf import chemin, couleur, emballer, ops_cubiques, polygone, rect                   # noqa: E402
from priorite import discret                                          # noqa: E402
from source_authentique import SourceAuthentique, _echelle, appliquer  # noqa: E402
from source_pdf import HAUTEUR, LARGEUR, SourcePdf                    # noqa: E402

ROUGE = np.array((227, 6, 19))
OR_MEDAILLON = np.array((202, 152, 1))
RETRAIT = 5
GRIS_SOMBRE = (80, 140)
LISSAGE = (1.2, 2.0)     # px : lissage et tension du tracé de ces deux pages
FILET_CARTOUCHE = .12    # encre au-delà de laquelle un pixel relie le filet du cartouche au bord de la fenêtre du titre
FILET_FIN = 2.5          # px : filet du petit carré d'arrêt de la page 2
FORME_MIN, FORME_MIN_GLOSES = 0.92, 0.65         # recouvrement : l'image de ces deux pages est plus floue que celle du livre
LEGENDE = (("madd_6", "madd_4_5"), ("madd_246", "madd_2"), ("ghunna", "gris"), ("tafkhim", "qalqala"))        # colonnes, de droite à gauche
TEINTE, TEINTE_PALE = 12, 4          # écart de canaux d'un pixel teinté ; du bord adouci d'un filet vert
CERNE = 3                # px : bord adouci du filet noir intérieur, laissé avec l'enluminure
VIREES = {"or": (158, 98, 1), "bleu": (41, 50, 137), "rose": (242, 157, 196)}         # ce que sont devenues ces couleurs en bas de la page 2
EPAISSIS = (822, 2021, 1191, 2046)       # px d'origine : là, les filets horizontaux sous la légende ont été imprimés deux fois ; repris sur leur voisinage
PROLONGE = 60            # px d'origine
RANGEE_VIREE = 8         # px d'une rangée, au moins, qui portent une de ces teintes


@lru_cache
def originale(n):
    """Image d'origine de la page, sans les rangées et colonnes que l'éditeur a recopiées en l'agrandissant."""
    return dedoubler(SourceAuthentique().brute(n))[0]


def boite_dessin(rgb):
    """Boîte de tout ce qui n'est pas le fond crème."""
    fond = np.median(rgb[5:60, 5:200].reshape(-1, 3), 0)
    m = (maxi(cv2.absdiff(rgb, np.full_like(rgb, fond.astype(np.uint8)))) > 40).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    y, x = np.flatnonzero(m.mean(1) > 0.02), np.flatnonzero(m.mean(0) > 0.02)
    return float(x[0]), float(y[0]), float(x[-1] + 1), float(y[-1] + 1)


def recaler(a, b):
    """Matrice 2x3 des coordonnées de b vers celles de a (deux images du même dessin)."""
    p, q = boite_dessin(a), boite_dessin(b)
    kx, ky = (p[2] - p[0]) / (q[2] - q[0]), (p[3] - p[1]) / (q[3] - q[1])
    m = np.array([[kx, 0, p[0] - kx * q[0]], [0, ky, p[1] - ky * q[1]], [0, 0, 1.0]])
    petits, echelles = [], []
    for im in (b, a):
        r = 600 / im.shape[1]
        t = (600, round(im.shape[0] * r))
        petits.append(cv2.cvtColor(cv2.resize(im, t, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
        echelles.append(_echelle(t[0] / im.shape[1], t[1] / im.shape[0]))
    sb, sa = echelles
    c, mr = cv2.findTransformECC(petits[0], petits[1], (sa @ m @ np.linalg.inv(sb))[:2].astype(np.float32), cv2.MOTION_AFFINE,
                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6), None, 5)
    return (np.linalg.inv(sa) @ np.vstack([mr, [0, 0, 1]]) @ sb)[:2], float(c)


def cadre_rouge(rgb):
    """Intérieur blanc du cadre rouge (x0, y0, x1, y1)."""
    m = (np.abs(rgb.astype(np.int16) - ROUGE).max(2) < 45)
    x, y = np.flatnonzero(m.mean(0) > 0.35), np.flatnonzero(m.mean(1) > 0.35)
    g, h = x[x < LARGEUR / 2].max(), y[y < HAUTEUR / 2].max()
    d, b = x[x > LARGEUR / 2].min(), y[y > HAUTEUR / 2].min()
    clair = lambda v, pas: next(i for i in range(0, 60) if v(i * pas) > 235) * pas
    mil_x, mil_y = (g + d) // 2 - 700, (h + b) // 2
    g += clair(lambda i: rgb[mil_y - 50:mil_y + 50, g + i].min(), 1)
    d += clair(lambda i: rgb[mil_y - 50:mil_y + 50, d + i].min(), -1)
    h += clair(lambda i: rgb[h + i, mil_x - 50:mil_x + 50].min(), 1)
    b += clair(lambda i: rgb[b + i, mil_x - 50:mil_x + 50].min(), -1)
    return int(g), int(h), int(d) + 1, int(b) + 1


def _reporter(orne, rgb, native, m):
    """Image d'origine où sont reportés les endroits de la page effacés ou remplis (`orne`, contre `rgb`)."""
    y, x = (np.clip(np.round((np.arange(n) - m[k, 2]) / m[k, k]).astype(int), 0, t - 1) for n, k, t in zip(native.shape, (1, 0), rgb.shape))
    vue = orne[y[:, None], x[None]]
    return np.where((vue != rgb[y[:, None], x[None]]).any(2)[..., None], vue, native)


def aplats_pdf(rgb, native, m, bandeaux, rosettes):
    """Aplats colorés posés sur un fond noir de la taille de la page ; ceux des bandeaux et des médaillons, donnés par leurs boîtes, ont leur propre palette."""
    teintes, idx = [*E.COULEURS.values()], E.etiqueter(rgb)
    for boites, palette in ((bandeaux, E.BANDEAU), (rosettes, E.MEDAILLON)):
        teintes += [c for c in palette.values() if c not in teintes]                # une même couleur n'a qu'un rang : aucune couture au bord de la boîte
        rangs = np.array([teintes.index(c) for c in palette.values()], idx.dtype)
        for x0, y0, x1, y1 in boites:
            z = np.s_[y0:y1, x0:x1]
            idx[z] = rangs[E.etiqueter(rgb[z], palette)]
    # la page dépasse un peu de l'image d'origine : son fond est prolongé
    native, m = cv2.copyMakeBorder(native, *(PROLONGE,) * 4, cv2.BORDER_REPLICATE), m + np.array([[0, 0, PROLONGE], [0, 0, PROLONGE]])
    o = [couleur((0, 0, 0)), rect(RETRAIT, RETRAIT, LARGEUR - RETRAIT, HAUTEUR - RETRAIT), "f"]     # jamais visible au bord
    page = lambda p: tuple((p[k] - .5 - m[k, 2]) / m[k, k] + .5 for k in (0, 1))
    for q, contours in E.tracer_aplats(idx, native, m, teintes):
        corps = " ".join(chemin([(e[0], *(page(p) for p in e[1:])) for e in ops_cubiques(c)]) for c in contours)
        o.append(couleur(teintes[q]) + " " + corps + " f*")
    return "\n".join(o)


def medaillons(rgb, zone):
    """[(boîte, masque)] des médaillons dorés : la composante entière, chiffres compris."""
    x0, y0, x1, y1 = zone
    z = rgb[y0:y1, x0:x1]
    dore = (np.abs(z.astype(np.int16) - OR_MEDAILLON).max(2) < 40).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats((mini(z) < 225).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, len(st)):
        x, y, l, h, n = (int(v) for v in st[i])
        if 150 < l < 320 and 180 < h < 380 and dore[y:y + h, x:x + l][lab[y:y + h, x:x + l] == i].mean() > 0.15:
            m = np.zeros((h, l), np.uint8)
            c, _ = cv2.findContours((lab[y:y + h, x:x + l] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(m, c, -1, 1, -1)                       # plein : l'azur et le numéro sont dedans
            out.append(((x + x0, y + y0, x + x0 + l, y + y0 + h), m))
    return out


def _fenetre_titre(m, boite):
    """Zone blanche du nom de la sourate, en px d'origine : (x0, y0, x1, y1)."""
    (x0, y0, x1, y1), (g, h, d, b) = boite, B.ZONE_NOM
    kx, ky = (x1 - x0) / B.LARGEUR_MODELE, (y1 - y0) / B.HAUTEUR_MODELE
    return tuple(int(round((v - .5) * m[k % 2, k % 2] + m[k % 2, 2])) for k, v in enumerate((x0 + g * kx, y0 + h * ky, x0 + d * kx, y0 + b * ky)))


def encre_titre(native, fenetre):
    """Encre 0..1 du seul nom de la sourate : ce qui touche le bord de la fenêtre est le filet du cartouche, dessiné avec l'ornement."""
    x0, y0, x1, y1 = fenetre
    y = 1 - maxi(native[y0:y1, x0:x1]).astype(np.float32) / 255
    _, lab = cv2.connectedComponents((y > FILET_CARTOUCHE).astype(np.uint8), connectivity=8)
    cotes = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    filet = np.isin(lab, cotes[cotes > 0]).astype(np.uint8)
    y[cv2.dilate(filet, np.ones((3, 3), np.uint8)) > 0] = 0
    return y


def fine_ecriture(encre, coin, m):
    """Chemins d'une écriture noire dont les déliés sont plus fins qu'un pixel : le flou de la réduction est défait. `coin` : place de `encre` dans l'image d'origine."""
    avant, F.FLOU_SOURCE = F.FLOU_SOURCE, E.FLOU_REDUIT
    try:
        champ = F.restituer(encre)
    finally:
        F.FLOU_SOURCE = avant
    place = lambda p: tuple((p[k] / F.FINESSE + coin[k] - .5 - m[k, 2]) / m[k, k] + .5 for k in (0, 1))
    return D.chemins(champ, place, niveau=.5, aire_min=10, tol=.5, lissage=2.0, pas_coin=5.0, tension=3.0)


def sans_nombres(rgb, boite, modele):
    """Copie du bandeau où l'intérieur de ses deux disques est tout vert : leur texte blanc est dessiné à part."""
    x0, y0, x1, y1 = boite
    kx, ky = (x1 - x0) / B.LARGEUR_MODELE, (y1 - y0) / B.HAUTEUR_MODELE
    rgb = rgb.copy()
    for (a, b, c, d), dedans in B.disques(modele):
        place = np.float32([[kx, 0, x0 + (a + .5) * kx - .5], [0, ky, y0 + (b + .5) * ky - .5]])
        rgb[cv2.warpAffine(cv2.erode(dedans.astype(np.uint8), np.ones((9, 9), np.uint8)) * 255, place, rgb.shape[1::-1]) > 127] = B.VERT
    return rgb


def couleurs_retablies(native):
    """Copie de la page 2 où l'or, le bleu et le rose que l'export a fait virer retrouvent leur teinte ; un pixel mêlé au cerne noir garde sa part de noir."""
    native = native.copy()
    x0, y0, x1, y1 = EPAISSIS
    native[y0:y1, x0:x1] = native[y0:y1, x0 - 40:x0 - 39]
    vraies, virees = (np.array(v, np.float32) for v in zip(*((E.COULEURS[n], c) for n, c in VIREES.items())))
    toutes = np.vstack([np.array(list(E.COULEURS.values()), np.float32), virees])
    plat = (cv2.dilate(native, np.ones((3, 3), np.uint8)).astype(np.int16) - cv2.erode(native, np.ones((3, 3), np.uint8))).max(2) < 5
    proche = np.abs(native[..., None, :].astype(np.float32) - virees).max(-1).min(-1) < 10
    haut = int(np.flatnonzero((plat & proche).sum(1) >= RANGEE_VIREE)[0])
    z = native[haut - 1:].astype(np.float32)
    part = np.clip(z @ toutes.T / (toutes ** 2).sum(1), 0, 1)
    qui = np.linalg.norm(z[..., None, :] - part[..., None] * toutes, axis=-1).argmin(-1) - len(E.COULEURS)
    neuf = np.where(qui[..., None] >= 0, np.take_along_axis(part, np.maximum(qui, 0)[..., None] + len(E.COULEURS), -1) * vraies[np.maximum(qui, 0)], z)
    return np.vstack([native[:haut - 1], np.clip(np.round(neuf), 0, 255).astype(np.uint8)])


def rendre_gris(rgb, zone):
    """Copie de la page où les lettres grises imprimées trop sombres (page 2 : 108 au lieu de 168) retrouvent le gris du livre."""
    x0, y0, x1, y1 = zone
    rgb = rgb.copy()
    z = rgb[y0:y1, x0:x1]
    neutre = ((maxi(z).astype(np.int16) - mini(z) < 25) & (mini(z) < 215)).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(neutre, connectivity=4)
    prof = cv2.distanceTransform(neutre, cv2.DIST_L2, 5)
    for i, (x, y, l, h, n) in enumerate(st.tolist()):
        if i == 0 or n < 250:
            continue
        ici = lab[y:y + h, x:x + l] == i
        p = prof[y:y + h, x:x + l]
        coeur = ici & (p >= min(3.0, 0.6 * float(p[ici].max())))
        teinte = float(np.median(mini(z)[y:y + h, x:x + l][coeur]))
        if GRIS_SOMBRE[0] < teinte < GRIS_SOMBRE[1] and np.mean(mini(z)[y:y + h, x:x + l][coeur] < GRIS_SOMBRE[0]) < 0.1:
            m = cv2.dilate(ici.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            v = z[y:y + h, x:x + l]
            v[m] = np.clip(v[m].astype(np.float32) * (R.PALETTE["gris"][0] / teinte), 0, 255).astype(np.uint8)
    return rgb


def _liseres(rgb):
    """Bords gris et minces des traits noirs : sur un long trait plat (kachida), ils seraient lus comme l'encre grise d'une autre lettre."""
    bas = mini(rgb)
    gris = ((bas >= 60) & (bas < 215) & (maxi(rgb).astype(np.int16) - bas < 25)).astype(np.uint8)
    mince = (gris > 0) & ~(cv2.morphologyEx(gris, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8)) > 0)
    contre_noir = cv2.dilate((bas < 60).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return mince & contre_noir


def sans_liseres(rgb):
    """Copie où ces bords sont noirs, comme le trait auquel ils appartiennent."""
    return np.where(_liseres(rgb)[:, :, None], 0, rgb).astype(np.uint8)


def couverture_texte(rgb):
    """Couverture d'encre où un bord gris compte pour sa noirceur réelle, et non pour de l'encre grise pleine."""
    return np.where(_liseres(rgb), 1 - mini(rgb).astype(np.float32) / 255, couverture(rgb)).astype(np.float32)


def page(n):
    modele = dict(np.load(R.MODELES))
    native = originale(n) if n == 1 else couleurs_retablies(originale(n))
    m, corr = recaler(native, SourcePdf().page(n))
    rgb = appliquer(native, m)
    g, h, d, b = cadre_rouge(rgb)
    boites = B.trouver(rgb, (g, h, d, b), (260, 340), 60)
    y_leg = legende(rgb, (g, h, d, b))
    texte = (g + 4, h + 4, d - 4, y_leg - 6)
    # enluminure, bandeau et médaillons : aplats cernés de noir ; le texte, la légende et les gloses sont traités à part
    fenetres = [_fenetre_titre(m, x) for x in boites]
    titres, nu = [encre_titre(native, f) for f in fenetres], native.copy()
    for (x0, y0, x1, y1), y in zip(fenetres, titres):
        nu[y0:y1, x0:x1][y > 0] = 255
    nu = appliquer(nu, m)
    med = medaillons(rgb, texte)
    orne = nu.copy()
    orne[h + CERNE:b - CERNE, g + CERNE:d - CERNE] = 255
    for x0, y0, x1, y1 in boites:
        orne[y0 - 4:y1 + 4, x0 - 4:x1 + 4] = sans_nombres(nu, (x0, y0, x1, y1), modele["bandeau"])[y0 - 4:y1 + 4, x0 - 4:x1 + 4]
    for (x0, y0, x1, y1), masque in med:
        ici = cv2.dilate(cv2.copyMakeBorder(masque, 4, 4, 4, 4, cv2.BORDER_CONSTANT), np.ones((5, 5), np.uint8)) > 0
        orne[y0 - 4:y1 + 4, x0 - 4:x1 + 4][ici] = rgb[y0 - 4:y1 + 4, x0 - 4:x1 + 4][ici]
    panneau = gloses(orne, b)
    orne[panneau[1]:panneau[3], panneau[0]:panneau[2]] = (255, 251, 221)
    fond = [couleur(D.CREME), rect(0, 0, LARGEUR, HAUTEUR), "f", aplats_pdf(orne, _reporter(orne, rgb, native, m), m, boites, [x for x, _ in med])]
    noms = [couleur((0, 0, 0)) + " " + " ".join(fine_ecriture(y, f, m) for y, f in zip(titres, fenetres)) + " f*",
            couleur(D.BLANC) + " " + " ".join(D.bandeau(rgb, x, modele["bandeau"])[1] for x in boites) + " f*"]
    rgb = rendre_gris(rgb, texte)
    champ = np.zeros(rgb.shape[:2], np.float32)
    x0, y0, x1, y1 = texte
    champ[y0:y1, x0:x1] = couverture_texte(rgb[y0:y1, x0:x1])
    champ = effacer(champ, [(x0 - 6, y0 - 4, x1 + 6, y1 + 4) for x0, y0, x1, y1 in boites])
    for (x0, y0, x1, y1), masque in med:
        champ[y0 - 4:y1 + 4, x0 - 4:x1 + 4][cv2.dilate(cv2.copyMakeBorder(masque, 4, 4, 4, 4, cv2.BORDER_CONSTANT), np.ones((7, 7), np.uint8)) > 0] = 0
    noir = np.where((maxi(rgb) < R.NOIR_PUR) & (champ > 0.5), 255, 0).astype(np.uint8)
    cadres = D.carres(noir, np.where(champ > 0.5, 255, 0).astype(np.uint8))
    champ = R.normaliser_carres(champ, rgb, cadres)
    fins = carres_fins(rgb, texte)
    for fin in fins:
        champ = effacer(champ, _bandes(fin))
    with lissage(*LISSAGE):
        lettres, poussieres = tracer_lettres(R.sans_filets(champ, rgb, cadres), texte)
    corps, journal = colorer(sans_liseres(rgb), lettres, cadres, (native, m))
    contenu = "\n".join([*fond, *noms,
                         *(D.encadre(x - e, y - e, x + l + e, y + ha + e, e, (0, 0, 0)) for x, y, l, ha, e in cadres), *(f"{couleur((0, 0, 0))} {rect(*q)} {rect(q[0] + FILET_FIN, q[1] + FILET_FIN, q[2] - FILET_FIN, q[3] - FILET_FIN)} f*" for q in fins), corps,
                         dessiner_legende(native, m, (g + 4, y_leg - 6, d - 4, b - 4)), dessiner_gloses(native, m, panneau)])
    return contenu, {
        "correlation_recalage": round(corr, 4), "interieur": (g, h, d, b), "legende": y_leg, "gloses": panneau, "bandeaux": boites, "medaillons": len(med),
        "carres": len(cadres) + len(fins), "traces": len(lettres), "poussieres_non_tracees": poussieres,
        "couleurs": dict(Counter(c for _, _, cs, _ in journal for c in cs))}


def dessiner_page(n):
    """Écrit le flux et le PDF de la page ; rend ses informations."""
    contenu, infos = page(n)
    flux, pdf, _ = R.fichiers(n)
    flux.write_bytes(emballer(contenu))
    R.ecrire_pdf(contenu, pdf)
    return infos


@contextmanager
def lissage(court, long):
    """Réglage du tracé propre à ces pages, rendu ensuite : le même processus dessine aussi des pages ordinaires."""
    avant = L.LISSAGE, L.TENSION
    L.LISSAGE, L.TENSION = court, long
    try:
        yield
    finally:
        L.LISSAGE, L.TENSION = avant


def carres_fins(rgb, zone):
    """[(x0, y0, x1, y1)] : bords extérieurs des petits carrés d'arrêt au filet d'un pixel, trop pâle pour être lu comme de l'encre noire."""
    x0, y0, x1, y1 = zone
    ombre = 255.0 - mini(rgb).astype(np.float32)
    contours, hierarchie = cv2.findContours((ombre[y0:y1, x0:x1] > 45).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    sortie = []
    for c, liens in zip(contours, hierarchie[0] if hierarchie is not None else ()):
        x, y, l, h = cv2.boundingRect(c)
        if liens[3] < 0 or not (45 <= l <= 90 and 45 <= h <= 90) or cv2.contourArea(c) < 0.93 * (l - 1) * (h - 1):
            continue
        x, y = x + x0, y + y0
        cotes = (ombre[y + 8:y + h - 8, x - 8:x + 4].T, ombre[y - 8:y + 4, x + 8:x + l - 8],
                 ombre[y + 8:y + h - 8, x + l - 4:x + l + 8].T, ombre[y + h - 4:y + h + 8, x + 8:x + l - 8])
        profils = [np.median(z, 1) for z in cotes]              # en travers du filet, de gauche à droite ou de haut en bas
        encre = [float(p.sum()) / 255.0 for p in profils]       # épaisseur équivalente en noir plein
        if max(encre) > 3.5:                                    # filet ordinaire
            continue
        axes = [float((p * (np.arange(len(p)) + 0.5)).sum() / p.sum()) for p in profils]
        e = FILET_FIN / 2
        sortie.append((x - 8 + axes[0] - e, y - 8 + axes[1] - e, x + l - 4 + axes[2] + e, y + h - 4 + axes[3] + e))
    return sortie


def _bandes(carre, large=5):
    """Boîtes qui couvrent les quatre filets d'un petit carré."""
    x0, y0, x1, y1 = (int(round(v)) for v in carre)
    return [(x0 - large, y0 - large, x1 + large, y0 + large), (x0 - large, y1 - large, x1 + large, y1 + large),
            (x0 - large, y0 - large, x0 + large, y1 + large), (x1 - large, y0 - large, x1 + large, y1 + large)]


def legende(rgb, interieur):
    """Ordonnée du filet vert supérieur de la légende."""
    g, h, d, b = interieur
    z = rgb[(h + b) // 2:b, g + 60:d - 60].astype(np.int16)
    vert = ((z[:, :, 1] - z[:, :, 0] > 60) & (z[:, :, 1] - z[:, :, 2] > 30)).mean(1)
    return int(np.flatnonzero(vert > 0.6)[0]) + (h + b) // 2


def _filets(profil):
    """[(milieu, épaisseur)], en px d'origine, des filets droits, d'après la part de vert de chaque rangée ou colonne."""
    n, lab = cv2.connectedComponents((profil > 0.3).astype(np.uint8).reshape(1, -1))
    sortie = []
    for i in range(1, n):
        p = np.flatnonzero(lab[0] == i)
        q = np.arange(max(0, p[0] - 3), min(len(profil), p[-1] + 4))
        poids = np.clip(profil[q] - min(profil[q[0]], profil[q[-1]]), 0, None)
        sortie.append((float((poids * (q + 0.5)).sum() / poids.sum()), float(poids.sum())))
    return sortie


def pastilles(z):
    """[(couleur, cx, cy, rayon)] des huit pastilles, en px de l'extrait : reconnues à leur taille, colorées selon leur rang (page 2, l'export en a altéré trois)."""
    plein = cv2.morphologyEx((mini(z) < 200).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, _, st, ce = cv2.connectedComponentsWithStats(plein)
    ronds = []
    for i in range(1, len(st)):
        x, y, l, h, _ = (int(v) for v in st[i])
        if not (11 < l < 35 and abs(l - h) < 4):
            continue
        f = 1 - z[y - 4:y + h + 4, x - 4:x + l + 4].astype(np.float32) / 255
        c = np.median(f[3 + h // 2:6 + h // 2, 3 + l // 2:6 + l // 2].reshape(-1, 3), 0)                 # sa couleur, au centre
        ronds.append((ce[i][0] + .5, ce[i][1] + .5, float(np.sqrt(np.clip(f @ c / (c @ c), 0, 1).sum() / np.pi))))
    if len(ronds) != 8:
        raise ValueError(f"légende : {len(ronds)} pastilles au lieu de 8")
    ronds = sorted(ronds, key=lambda p: -p[0])                       # colonnes de droite à gauche
    colonnes = [sorted(ronds[k:k + 2], key=lambda p: p[1]) for k in range(0, 8, 2)]
    return [(OR_PASTILLE if nom == "madd_2" else R.PALETTE[nom], *p) for noms, col in zip(LEGENDE, colonnes) for nom, p in zip(noms, col)]


def _extrait(native, m, zone):
    """(extrait de l'image d'origine, son coin, passage de ses px à ceux de la page) pour une zone de la page."""
    x0, y0, x1, y1 = (int(round((v - .5) * m[k % 2, k % 2] + m[k % 2, 2] + .5)) for k, v in enumerate(zone))
    page = lambda x, y: ((x + x0 - .5 - m[0, 2]) / m[0, 0] + .5, (y + y0 - .5 - m[1, 2]) / m[1, 1] + .5)
    return native[y0:y1, x0:x1], (x0, y0), page


def dessiner_legende(native, m, zone):
    """Légende des couleurs : filets verts, pastilles et texte."""
    z, coin, page = _extrait(native, m, zone)
    ronds, s = pastilles(z), z.astype(np.float32)
    texte, vert = 1 - maxi(z).astype(np.float32) / 255, 1 - s[..., 0] / 255
    teinte = (maxi(z).astype(np.int16) - mini(z) > TEINTE).astype(np.uint8)
    texte[cv2.dilate(teinte, np.ones((3, 3), np.uint8)) > 0] = 0
    vert[(s[..., 1] - s[..., 0] < TEINTE_PALE) | (s[..., 1] < s[..., 2])] = 0
    for _, x, y, rayon in ronds:
        for champ in (texte, vert):
            cv2.circle(champ, (int(x), int(y)), int(np.ceil(rayon)) + 2, 0, -1)
    lignes, montants = _filets(np.median(vert, 1)), _filets(np.median(vert, 0))
    e = float(np.median([q[1] for q in lignes + montants])) / 2
    haut, bas, gauche, droite = lignes[0][0] - e, lignes[-1][0] + e, montants[0][0] - e, montants[-1][0] + e
    filets = " ".join([rect(*page(gauche, y - e), *page(droite, y + e)) for y, _ in lignes] + [rect(*page(x - e, haut), *page(x + e, bas)) for x, _ in montants])
    return "\n".join([f"{couleur(R.PALETTE['ghunna'])} {filets} f", *(f"{couleur(c)} {D.disque(*page(x, y), rayon / m[0, 0])} f" for c, x, y, rayon in ronds),
                      f"{couleur((0, 0, 0))} {fine_ecriture(texte, coin, m)} f*"])


def dessiner_gloses(native, m, panneau):
    """Explications de mots, en noir sur crème, sous le cadre rouge."""
    z, coin, _ = _extrait(native, m, panneau)
    c = np.array(D.CREME, np.float32)
    return f"{couleur((0, 0, 0))} {fine_ecriture(1 - np.clip(z @ c / (c @ c), 0, 1).astype(np.float32), coin, m)} f*"


def colorer(rgb, traces, carres, origine):
    """(lettres en couleur, journal) : un morceau multicolore est découpé là où l'éditeur l'a coupé."""
    noir, autres, journal = [], [], []
    for t in traces:
        corps = " ".join(chemin(c.ops) for c in t.contours)
        cols, purete = regions(rgb, t.contours, 1, -1, 0, 0, origine)
        cx, cy = (t.boite[0] + t.boite[2]) / 2, (t.boite[1] + t.boite[3]) / 2
        if any(x <= cx <= x + l and y <= cy <= y + h for x, y, l, h, _ in carres):
            cols = [(cols[0][0], None)]                     # signe d'un carré : une seule couleur
        journal.append((t.mot, t.rang, [c for c, _ in cols], purete))
        if len(cols) == 1:
            (noir if cols[0][0] == "noir" else autres).append(f"{couleur(R.PALETTE[cols[0][0]])} {corps} f*")
        else:
            autres += [f"q {' '.join(polygone(p) for p in polys)} W* n {couleur(R.PALETTE[nom])} {corps} f* Q" for nom, polys in cols]
    return "\n".join([*noir, *autres]), journal


def gloses(rgb, bas):
    """Panneau crème des gloses, sous le cadre rouge : (x0, y0, x1, y1), sans aucun ornement."""
    z = rgb[bas + 90:bas + 440].astype(np.int16)
    creme = np.abs(z - np.array((255, 251, 221))).max(2) < 60
    colore = ~creme & (maxi(z) - mini(z) > 60)                       # ornement ; le texte, lui, est noir
    libre = colore[:, 1000:2600].sum(1) == 0
    fin = np.flatnonzero(~libre)
    milieu = len(libre) // 2
    haut = max([y for y in fin if y < milieu], default=0) + 8
    bas_ = min([y for y in fin if y > milieu], default=len(libre)) - 8
    vide = colore[haut:bas_].sum(0) == 0
    x0 = max([x for x in np.flatnonzero(~vide) if x < 1800], default=0) + 14
    x1 = min([x for x in np.flatnonzero(~vide) if x > 1800], default=LARGEUR) - 14
    return int(x0), int(haut + bas + 90), int(x1), int(bas_ + bas + 90)


def superposer(n, pdf=None):
    """Page posée sur son original, comme `superposer.superposer`, mais réduite d'abord comme l'éditeur l'a fait ; écarts en seizièmes de gris affiché."""
    import superposer as U
    from interprete import Livre, rendre_page
    native = originale(n)
    m, _ = recaler(native, SourcePdf().page(n))
    h, l = native.shape[:2]
    vue = reduire(rendre_page(Livre(pdf or R.fichiers(n)[1]), n - 1 if pdf else 0, matrice_fine(m), (h * FIN, l * FIN), HAUTEUR).lineaire())
    d = 16 * (native.astype(np.float32) / 255 - vue)
    d = np.take_along_axis(d, np.abs(d).argmax(2)[..., None], 2)[..., 0]
    page = U.zones(None, m, d.shape)["lettres"]
    dedans = np.zeros(d.shape, bool)
    rgb = appliquer(native, m)
    interieur = cadre_rouge(rgb)
    fenetre = lambda boite, marge: np.s_[int(m[1, 1] * boite[1] + m[1, 2]) - marge:int(m[1, 1] * boite[3] + m[1, 2]) + marge + 1, int(m[0, 0] * boite[0] + m[0, 2]) - marge:int(m[0, 0] * boite[2] + m[0, 2]) + marge + 1]
    dedans[fenetre(interieur, -3)] = True
    for boite in (*B.trouver(rgb, interieur, (260, 340), 60), *(k for k, _ in medaillons(rgb, interieur))):         # ornements
        dedans[fenetre(boite, 2)] = False
    zones = {"lettres": page & dedans, "decor": page & ~dedans}
    encre = np.abs(d) + 16 * (1 - native.min(2) / 255.) > .75
    return {"page": n, **{nom: U.classer(d, q & encre) for nom, q in zones.items()}, "amas": {nom: U.amas(d, q) for nom, q in zones.items()},
            "alertes": [x for nom, q in zones.items() for x in U.alertes(d, q, U.GRAVE[nom])], "contours": []}


def verifier(n):
    """Compare avec la page d'origine l'intérieur du cadre rouge (texte, bandeau, médaillons, légende) et le panneau des gloses."""
    from verifier import adoucir, comparer, ecarts_teinte, rendre
    native = originale(n)
    m, _ = recaler(native, SourcePdf().page(n))
    rgb = appliquer(native, m)
    r = rendre(R.fichiers(n)[1])
    doux = adoucir(r, m)
    g, h, d, b = cadre_rouge(rgb)
    y_leg = legende(rgb, (g, h, d, b))
    reference = rendre_gris(rgb, (g + 4, h + 4, d - 4, y_leg - 6))
    zone, panneau = (g + 6, h + 6, d - 6, b - 6), gloses(reference, b)
    res = comparer(reference, r, {"texte": zone}, doux)
    note = comparer(reference, r, {"numero": panneau}, doux)            # même fond crème que le numéro des autres pages
    ecarts = [e for e in note["ecarts"] if e[1] != "forme"]
    if note["formes"]["numero"] < FORME_MIN_GLOSES:
        ecarts.append(("numero", "forme", note["formes"]["numero"]))
    formes = [e for e in res["ecarts"] if e[1] != "forme" or res["formes"]["texte"] < FORME_MIN]
    return {**res, "ecarts": formes + [("gloses", *e[1:]) for e in ecarts] + ecarts_teinte(reference, doux, *zone)}


if __name__ == "__main__":
    discret()
    n = int(sys.argv[1])
    res = verifier(n) if "--verifier" in sys.argv else dessiner_page(n)
    print(json.dumps(res, ensure_ascii=False, default=lambda v: v.item()))
