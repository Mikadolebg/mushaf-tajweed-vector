"""Cadre, cartouches et légende, posés au quart de pixel de l'original.

L'éditeur a rendu ces éléments sur la même grille de points que les lettres : chaque filet tombe exactement sur un quart de pixel, et se lit donc sans erreur.
Le motif (46 répétitions en largeur, 69 en hauteur), le coin et la légende viennent de modeles/cadre.json (construire_cadre.py). Unité : px d'origine."""
import json
from collections import namedtuple
from functools import lru_cache
from itertools import product
from pathlib import Path
import numpy as np
from comptes import GAMMA
from pdf import ECH, couleur

FICHIER = Path(__file__).resolve().parents[1] / "modeles" / "cadre.json"
VERT, BLEU, BLANC, CREME = (0, 150, 63), (0, 177, 236), (255, 255, 255), (255, 251, 221)
MOTIFS = (46, 69)
COIN = (42.42, 42.23, 42.76, 42.81)     # px du bord extérieur à la première couture : gauche, haut, droite, bas
FINESSE = 100                           # unités de dessin par px
ARETES = (0, .02963, .09846, .11846, .88916, .90585, .97036, 1)       # bords horizontaux des quatre filets d'un bandeau, en part de sa hauteur : moyenne des 94 bandeaux, au centième de px
HAUTEURS = (173.223, 171.043)           # px : les deux tailles de bandeau
MILIEU = (.34, .66)                     # part de la largeur d'un bandeau où ses filets sont droits
PRES = 4                                # px examinés de part et d'autre d'un filet
PENCHE, RESTE, TRONCONS = .3, .3, 10    # px de dérive à partir desquels un cadre est dit penché ; écart à la droite toléré ; tronçons lus sur chaque filet
RAPPORTE = .4           # px : écart entre le filet du cadre et celui d'un cartouche rapporté
Filets = namedtuple("Filets", "gauche droite haut bas dedans_gauche dedans_droite dedans_haut dedans_bas cartouches legende_bas separations biais", defaults=((0.0, 0.0),))
# chaque filet : (début, fin) en px ; cartouches : [(haut, gauche, droite, début du filet du bas)] ; separations : filets verticaux de la légende
# biais : (px vers la droite par px de hauteur, px vers le bas par px de largeur) d'un cadre imprimé penché


def _lin(c):
    return (np.asarray(c, np.float64) / 255) ** GAMMA


def trait(profil, avant, apres, ton=VERT):
    """(début, fin), au quart de px, d'un filet de couleur `ton` entre deux couleurs connues ; `profil` : (n, 3) valeurs de l'image."""
    p, n = _lin(profil), len(profil)
    a, t, b = map(_lin, (avant, ton, apres))
    i = np.arange(n)
    mieux = None
    for d, f in product(np.arange(0, n + .1, .25), repeat=2):
        if not 1 <= f - d <= 5:
            continue
        x, y = np.clip(d - i, 0, 1), np.clip(i + 1 - f, 0, 1)
        r = x[:, None] * a + y[:, None] * b + (1 - x - y)[:, None] * t
        e = np.abs(r - p).sum()
        if mieux is None or e < mieux[0]:
            mieux = (e, d, f)
    return mieux[1], mieux[2], mieux[0] / n


def _pente(positions):
    """Pente d'un filet lu en plusieurs endroits [(où, position)] ; 0 s'il est droit, ou seulement brisé par une couture de l'original."""
    ou, v = np.array(positions, np.float64).T
    a, b = np.polyfit(ou, v, 1)
    reste = np.abs(a * ou + b - v).max()
    return float(a) if abs(a) * (ou[-1] - ou[0]) >= PENCHE and reste <= RESTE and (np.diff(v) * a >= 0).all() else 0.0


def lire(native, geo, m):
    """Filets d'une page ; `geo` : mesures approchées en px de page (geometrie.mesurer) ; `m` : matrice page -> original."""
    X = lambda v: (v - .5) * m[0, 0] + m[0, 2] + .5
    Y = lambda v: (v - .5) * m[1, 1] + m[1, 2] + .5
    e = 2.25
    x0, y0, x1, y1 = X(geo.exterieur[0]), Y(geo.exterieur[1]), X(geo.exterieur[2]), Y(geo.exterieur[3])
    a0, b0, a1, b1 = X(geo.interieur[0]), Y(geo.interieur[1]), X(geo.interieur[2]), Y(geo.interieur[3])
    l1, l2, _, _, lb = X(geo.legende[0]), X(geo.legende[1]), 0, 0, Y(geo.legende[4])
    milieu_y, milieu_x = (int(y0) + 500, int(y1) - 500), (int(x0) + 500, int(x1) - 500)

    def lu(centre, plage, vertical, avant, apres, avance=PRES, recul=PRES):
        c = int(np.floor(centre))
        d, f = max(0, c - avance), c + recul + 1
        z = native[plage[0]:plage[1], d:f] if vertical else native[d:f, plage[0]:plage[1]].transpose(1, 0, 2)
        u, v, _ = trait(np.median(z, 0), avant, apres)
        return d + u, d + v

    def pente(centre, plage, vertical, avant, apres):
        """Pente d'un filet, lu par tronçons sur sa longueur ; là où le motif touche le filet, la médiane d'un tronçon suffit à l'écarter."""
        pas = (plage[1] - plage[0]) // TRONCONS
        return _pente([(a + pas / 2, lu(centre, (a, a + pas), vertical, avant, apres, avance=2)[0]) for a in range(plage[0], plage[1] - pas + 1, pas)])

    biais = pente(a1 + e / 2, (int(b0) + 40, int(b1) - 40), True, BLANC, BLEU), pente(b1 + e / 2, (int(a0) + 40, int(a1) - 40), False, BLANC, BLEU)
    biais = biais if all(biais) else (0.0, 0.0)
    # les filets courts sont lus loin du milieu du cadre : ramenés à ce qu'ils y vaudraient, puisque tout le dessin est ensuite penché d'un bloc
    redresser = lambda filet, sens, ou: tuple(v - biais[sens] * (ou - ((y0 + y1) / 2, (x0 + x1) / 2)[sens]) for v in filet)
    bande = (int(y1) + 12, int(lb) - 8)
    cartouches = []
    for c in (geo.cartouche_g, geo.cartouche_d):
        g, h, d = X(c[0]), Y(c[1]), X(c[2])
        rangs = (int(h) + 5, int(h) + 14)
        cartouches.append((redresser(lu(h + e / 2, (int(g) + 10, int(d) - 10), False, CREME, BLANC), 1, (g + d) / 2),
                           *(redresser(lu(v, rangs, True, *tons), 0, h + 10) for v, tons in ((g + e / 2, (CREME, BLANC)), (d - e / 2, (BLANC, CREME)))),
                           lu(b0 - e / 2, (int(g) + 10, int(d) - 10), False, BLANC, BLANC, avance=2)[0]))
    dedans_haut = lu(b0 - e / 2, milieu_x, False, BLEU, BLANC, avance=2)
    # le grand cartouche des pages à plusieurs sourates a été rapporté un peu plus haut : le filet y est plus épais
    cartouches = [(*c[:3], c[3] if abs(c[3] - dedans_haut[0]) >= RAPPORTE else dedans_haut[0]) for c in cartouches]
    return Filets(lu(x0 + e / 2, milieu_y, True, CREME, BLEU, recul=3), lu(x1 - e / 2, milieu_y, True, BLEU, CREME, avance=3),
                  lu(y0 + e / 2, milieu_x, False, CREME, BLEU, recul=3), lu(y1 - e / 2, milieu_x, False, BLEU, BLANC, avance=3),
                  lu(a0 - e / 2, milieu_y, True, BLEU, BLANC, avance=2), lu(a1 + e / 2, milieu_y, True, BLANC, BLEU, recul=2),
                  dedans_haut, lu(b1 + e / 2, milieu_x, False, BLANC, BLEU, recul=2),
                  tuple(cartouches), lu(lb, milieu_x, False, BLANC, CREME), tuple(redresser(lu(v + e / 2, bande, True, BLANC, BLANC), 0, sum(bande) / 2) for v in (l1, l2)), biais)


def _r(x0, y0, x1, y1):
    return " ".join(f"{v * FINESSE:.0f}" for v in (x0, y0, x1 - x0, y1 - y0)) + " re"


def _pose(nom, a, b, c, d, e, f):
    return f"q {a:.5f} {b:.5f} {c:.5f} {d:.5f} {e * FINESSE:.1f} {f * FINESSE:.1f} cm /{nom} Do Q"


def dessiner(t):
    """Contenu PDF du cadre, en centièmes de px d'origine."""
    x0, x1, y0, y1 = t.gauche[0], t.droite[1], t.haut[0], t.bas[1]
    o = [couleur(BLEU), _r(x0, y0, x1, y1), "f"]
    ex, ey = (x1 - x0) / 1615.75, (y1 - y0) / 2341.25
    g, h, d, b = (v * k for v, k in zip(COIN, (ex, ey, ex, ey)))
    px, py = (x1 - x0 - g - d) / MOTIFS[0], (y1 - y0 - h - b) / MOTIFS[1]
    for i in range(MOTIFS[0]):
        x = x0 + g + i * px
        o += [_pose("Mo", px / modele()["pas"], 0, 0, 1, x, y0), _pose("Mo", px / modele()["pas"], 0, 0, -1, x, y1)]
    for i in range(MOTIFS[1]):
        y = y0 + h + i * py
        o += [_pose("Mo", 0, py / modele()["pas"], 1, 0, x0, y), _pose("Mo", 0, py / modele()["pas"], -1, 0, x1, y)]
    w, v = modele()["coin"]
    o += [_pose("Co", g / w, 0, 0, h / v, x0, y0), _pose("Co", -d / w, 0, 0, h / v, x1, y0), _pose("Co", g / w, 0, 0, -b / v, x0, y1), _pose("Co", -d / w, 0, 0, -b / v, x1, y1)]
    a0, a1, b0, b1 = t.dedans_gauche, t.dedans_droite, t.dedans_haut, t.dedans_bas
    lb = t.legende_bas
    # filets verts pleins, puis les blancs qu'ils entourent
    o += [couleur(VERT), _r(x0, y0, x1, t.haut[1]), _r(x0, y0, t.gauche[1], lb[1]), _r(t.droite[0], y0, x1, lb[1]), _r(x0, t.bas[0], x1, y1), _r(a0[0], b0[0], a1[1], b1[1]),
          *(_r(c[1][0], c[0][0], c[2][1], b0[1]) for c in t.cartouches), "f", couleur(BLANC), _r(a0[1], b0[1], a1[0], b1[0]),
          *(_r(c[1][1], c[0][1], c[2][0], c[3]) for c in t.cartouches), _r(t.gauche[1], y1, t.droite[0], lb[0]), "f",
          couleur(VERT), _r(x0, lb[0], x1, lb[1]), *(_r(s[0], y1, s[1], lb[1]) for s in t.separations), "f", _pose("Le", ex, 0, 0, 1, t.droite[1], y1)]
    if any(t.biais):                                        # les filets sont lus au milieu de leur longueur : le biais tourne autour du centre
        (u, v), cx, cy = t.biais, (x0 + x1) / 2 * FINESSE, (y0 + y1) / 2 * FINESSE
        o = [f"q 1 {v:.7f} {u:.7f} 1 {-u * cy:.3f} {-v * cx:.3f} cm", *o, "Q"]
    return "\n".join(o)


def _traits(encre, y):
    """[(début, fin)] des traits pleins d'un profil d'encre (0..1 par rangée, la première en y), au quart de px."""
    plein = np.flatnonzero(encre > .97)
    sortie = []
    for g in np.split(plein, np.flatnonzero(np.diff(plein) > 1) + 1) if len(plein) else ():
        a, b = g[0], g[-1]
        sortie.append((y + a - (encre[a - 1] if a else 0), y + b + 1 + (encre[b + 1] if b + 1 < len(encre) else 0)))
    return sortie


def _caler(native, x0, x1, haut, bas):
    """(haut, bas) exacts d'un bandeau : la place où ses quatre filets tombent au mieux sur ceux de l'original, tous lus au quart de px."""
    hauteur = min(HAUTEURS, key=lambda h: abs(h - (bas - haut)))
    if abs(hauteur - (bas - haut)) > .75:
        return haut, bas
    y, g, d = int(haut) - 3, *(int(x0 + p * (x1 - x0)) for p in MILIEU)
    profil = np.median(np.round((1 - _lin(native[y:int(bas) + 4, g:d].max(2))) * 16) / 16, axis=1)
    lus = _traits(profil, y)
    ecarts = []
    for k in range(0, len(ARETES), 2):
        a, b = (haut + (bas - haut) / 2 + (f - .5) * hauteur for f in ARETES[k:k + 2])
        ecarts += [v for t in lus if abs(t[0] - a) < .6 and abs(t[1] - b) < .6 for v in (t[0] - a, t[1] - b)]        # une lettre qui touche un filet l'épaissit : ce trait ne compte pas
    if len(ecarts) < 4:
        return haut, bas
    haut = haut + (bas - haut) / 2 - hauteur / 2 + float(np.mean(ecarts))
    return haut, haut + hauteur


def bandeau(native, boite, m):
    """Contenu PDF de l'ornement d'un bandeau de sourate, aux bords lus sur l'original ; `boite` : bords approchés, en px de page."""
    x0, y0, x1, y1 = ((v - .5) * m[k % 2, k % 2] + m[k % 2, 2] + .5 for k, v in enumerate(boite))
    noir = (0, 0, 0)

    def lu(bord, sens, bande):
        c = int(np.floor(bord))
        z = bande(c - 4, c + 7) if sens > 0 else bande(c - 6, c + 5)[:, ::-1]
        d = trait(np.median(z, 0), BLANC, VERT, noir)[0]
        return c - 4 + d if sens > 0 else c + 5 - d

    rangs, colonnes = slice(int(y0) + 14, int(y1) - 14), slice(int(x0) + 30, int(x0) + 300)
    debout, couche = (lambda d, f: native[rangs, d:f]), (lambda d, f: native[d:f, colonnes].transpose(1, 0, 2))
    a, b, c, d = lu(x0, 1, debout), lu(y0, 1, couche), lu(x1, -1, debout), lu(y1, -1, couche)
    b, d = _caler(native, a, c, b, d)
    l, h = modele()["bandeau"]
    return _pose("Ba", (c - a) / l, 0, 0, (d - b) / h, a, b)


def placer(contenu, m, ech):
    """Contenu en centièmes de px d'origine -> repère du flux de page (`ech` unités par px de page)."""
    kx, ky = m[0, 0], m[1, 1]
    return f"q {ech / kx / FINESSE:.8f} 0 0 {ech / ky / FINESSE:.8f} {ech * (.5 - (.5 + m[0, 2]) / kx):.4f} {ech * (.5 - (.5 + m[1, 2]) / ky):.4f} cm\n{contenu}\nQ"


@lru_cache
def modele():
    return json.loads(FICHIER.read_text(encoding="utf-8"))


def formes(pdf):
    """Motif, coin, légende et ornement des bandeaux, partagés par toutes les pages."""
    for nom, (contenu, boite) in modele()["formes"].items():
        pdf.forme(nom, contenu, [v / ECH for v in boite])
