"""Dessine une page du mushaf en vectoriel, d'après l'édition numérique non agrandie.

La police de référence n'intervient pas ici : elle contrôle le résultat après coup (controler.py)."""
import gzip
import hashlib
import json
import os
import pickle
import sys
from collections import Counter, namedtuple
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import cadre as K                                                     # noqa: E402
import bandeaux as B                                                  # noqa: E402
import decor as D                                                     # noqa: E402
import medaillon as M                                                 # noqa: E402
import notes as N                                                     # noqa: E402
from canaux import maxi, mini                                               # noqa: E402
from couleurs import PALETTE, regions                           # noqa: E402
from ecritures import completer, reprendre_signes                     # noqa: E402
from finesse import texte_fin                                         # noqa: E402
from geometrie import NUMERO, dans_filet, mesurer                        # noqa: E402
from nettoyage import nettoyer                                        # noqa: E402
from noms import cartouche                                            # noqa: E402
from lettres import couverture, effacer, normaliser_carres, tracer_lettres  # noqa: E402
from exactitude import affiner_page, affiner_signes, comptes_blancs, comptes_noirs, filets_droits, lire_lettres, recouvert, reprendre   # noqa: E402
from glyphes import Contour, _grouper                                 # noqa: E402
from morceaux import Trace                                            # noqa: E402
from pdf import ECH, Pdf, chemin, couleur, emballer, ops_cubiques, polygone, rect    # noqa: E402
from police_page import CADRATIN, PAR_POLICE, UNITES, cases, fabriquer          # noqa: E402
from priorite import discret                                          # noqa: E402
from soudures import separer                                          # noqa: E402
from source_authentique import appliquer, page_recalee                           # noqa: E402
from source_pdf import HAUTEUR, LARGEUR                               # noqa: E402
from trace import polyligne, tracer                                              # noqa: E402

SORTIE = RACINE / "sortie"
MODELES = RACINE / "modeles" / "decor_authentique.npz"
SEPARATIONS = RACINE / "modeles" / "separations.json"    # signes voisins à ne pas souder
RETOUCHES = RACINE / "modeles" / "retouches.json"        # défauts d'impression réparés, avec leur motif
ROSETTE = (213, 277)
MARGE_CADRE = 4         # px : bord adouci du filet vert
NOIR_PUR = 110          # maximum des canaux d'un filet noir
GAIN_NOTE = 2.0
ECLAT = (5.5, 12)       # px : épaisseur maximale et longueur minimale d'un reste de filet
TEINTE = 12             # écart de canaux d'un pixel mêlé de vert
HALO, COLORE = 3, 60    # px autour d'un filet de carré ; écart de canaux d'une encre colorée
DEBORD = 62             # px : un carré de la dernière ligne peut mordre sur le cadre
Page = namedtuple("Page", "numero corr rgb geo zone champ img cadres med boites large notes native matrice")


def composantes(m, aire):
    nb, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [tuple(map(int, st[i])) for i in range(1, nb) if st[i, 4] >= aire]


def dessiner_traces(rgb, traces, carres=()):
    """Lettres en couleur ; un morceau multicolore est découpé par régions."""
    noir, autres, journal = [], [], []
    for t in traces:
        corps = " ".join(chemin(c.ops) for c in t.contours)
        cols, purete = regions(rgb, t.contours, 1, -1, 0, 0)
        cx, cy = (t.boite[0] + t.boite[2]) / 2, (t.boite[1] + t.boite[3]) / 2
        if any(x <= cx <= x + l and y <= cy <= y + h for x, y, l, h, _ in carres):
            cols = [(cols[0][0], None)]     # signe d'un carré : une seule couleur ; le gris y est voulu (voyelle éteinte à l'arrêt)
        journal.append((t.mot, t.rang, [c for c, _ in cols], purete))
        if len(cols) == 1 and cols[0][0] == "noir":
            noir.append(corps + " f*")
        elif len(cols) == 1:
            autres.append(couleur(PALETTE[cols[0][0]]) + " " + corps + " f*")
        else:
            for nom, polys in cols:
                clip = " ".join(polygone(p) for p in polys)
                autres.append(f"q {clip} W* n {couleur(PALETTE[nom])} {corps} f* Q")
    return "\n".join([couleur((0, 0, 0)), *noir, *autres]), journal


def vers_original(q, m):
    """Points de la page -> px de l'image d'origine (coin du premier pixel en 0) ; `m` : matrice de recalage, sans rotation."""
    return (np.asarray(q, np.float64) - .5) * (m[0, 0], m[1, 1]) + (m[0, 2], m[1, 2]) + .5


def vers_page(q, m):
    return (np.asarray(q, np.float64) - .5 - (m[0, 2], m[1, 2])) / (m[0, 0], m[1, 1]) + .5


def affiner_lettres(p, lettres, matrice=None, cadres=()):
    """(lettres aux contours ajustés sur les gris de l'original, leurs courbes en px d'origine, bilan des pixels).

    `matrice` : repère des lettres et des `cadres` (carrés dont le filet passe sur elles), la page par défaut."""
    matrice = p.matrice if matrice is None else matrice
    traces = [[vers_original(c.pts, matrice) for c in t.contours] for t in lettres]
    cotes = cotes_cadres(p, cadres, matrice)
    ajustes = reprendre(p.native, traces, affiner_page(p.native, traces), cotes)
    signes, ecarts, repris = nettoyer(*ajustes)
    vus = ajustes[2]
    signes, ecarts = reprendre_signes(*lire_lettres(p.native, cotes), signes, ecarts, vus)
    neuves = []
    for t, courbes in zip(lettres, signes):
        contours = tuple(Contour((), polyligne(vers_page(c, matrice))) for c in courbes)
        neuves.append(Trace(t.mot, t.rang, contours, t.iou, t.note))
    e = np.abs(ecarts[vus])
    return neuves, signes, {"repris": repris, "pixels": int(vus.sum()), "ecarts": np.bincount(np.minimum(e, 16), minlength=17).tolist()}


def affiner_decor(p, noirs, blancs):
    """[(couleur, courbes)] des écritures et ornements d'une seule couleur, donnés par leurs chemins PDF, ajustés comme les lettres."""
    sortie, fenetres = [], ecritures(p)
    encre, vert = comptes_noirs(p.native), np.zeros(p.native.shape[:2], bool)
    for x0, y0, x1, y1 in fenetres[:2]:                     # dans un cartouche, tout ce qui est teinté est son filet vert, pas de l'encre
        z = p.native[y0:y1, x0:x1]
        vert[y0:y1, x0:x1] = maxi(z).astype(np.int16) - mini(z) > TEINTE
    encre = np.where(vert, 0, encre).astype(encre.dtype)
    for nom, texte, comptes, surs in (("noir", noirs, encre, ~vert), ("blanc", blancs, comptes_blancs(p.native), np.ones(vert.shape, bool))):
        signes = [[c.pts for c in g] for g in _grouper([Contour((), vers_original(q, p.matrice)) for q in D.lire_chemin(texte)])]
        if signes:
            courbes, _, _ = nettoyer(*affiner_signes(comptes, surs, signes))
            for zone in fenetres if nom == "noir" else ():
                courbes, _ = completer(comptes, courbes, zone)
            sortie += [(nom, c) for c in courbes]
    return sortie


def ecritures(p):
    """Fenêtres (x0, y0, x1, y1), en px d'origine, des écritures noires hors du texte : les deux cartouches, le numéro de page, les noms des bandeaux."""
    a, b, c, d = B.ZONE_NOM
    kx, ky = 1 / B.LARGEUR_MODELE, 1 / B.HAUTEUR_MODELE
    noms = [(x0 + a * kx * (x1 - x0), y0 + b * ky * (y1 - y0), x0 + c * kx * (x1 - x0), y0 + d * ky * (y1 - y0)) for x0, y0, x1, y1 in p.boites]
    return [(*np.floor(vers_original(z[:2], p.matrice)).astype(int), *np.ceil(vers_original(z[2:], p.matrice)).astype(int)) for z in (p.geo.cartouche_g, p.geo.cartouche_d, NUMERO, *noms)]


def cotes_cadres(p, cadres, matrice):
    """Bords exacts, en px d'origine, des cadres noirs (carrés d'arrêt, notes de marge) ; `matrice` : repère où ils sont donnés."""
    comptes, colores = comptes_noirs(p.native), maxi(p.native).astype(np.int16) - mini(p.native) > COLORE
    return [filets_droits(comptes, (*vers_original((x, y), matrice), *vers_original((x + l, y + h), matrice)), e * matrice[0, 0], colores) for x, y, l, h, e in cadres]


def dessiner_cadres(p, cadres, matrice):
    """(fonds blancs, filets noirs) de ces cadres : les lettres passent entre les deux, comme chez l'éditeur, sauf là où une lettre recouvre le filet."""
    fonds, filets = [], []
    for cotes in cotes_cadres(p, cadres, matrice):
        dehors, dedans = (rect(*vers_page([v[k] for v in cotes[:2]], matrice), *vers_page([v[k] for v in cotes[2:]], matrice)) for k in (0, 1))
        fonds.append(f"{couleur(D.BLANC)} {dedans} f")
        (fonds if recouvert(p.native, cotes) else filets).append(f"{couleur((0, 0, 0))} {dehors} {dedans} f*")
    return "\n".join(fonds), "\n".join(filets)


def dessiner_lettres(rgb, lettres, courbes, matrice, native, carres=(), decor=(), premiere=0):
    """(texte PDF, polices, journal) : les lettres en glyphes ; un morceau multicolore est posé une fois par couleur, découpé par régions.

    `decor` : [(couleur, courbes)] d'une seule couleur, rangées avec les lettres ; `premiere` : numéro de la première police."""
    simples, melanges, journal = list(decor), [], []
    for t, c in zip(lettres, courbes):
        cols, purete = regions(rgb, t.contours, 1, -1, 0, 0, (native, matrice))
        cx, cy = (t.boite[0] + t.boite[2]) / 2, (t.boite[1] + t.boite[3]) / 2
        if any(x <= cx <= x + l and y <= cy <= y + h for x, y, l, h, _ in carres):
            cols = [(cols[0][0], None)]     # signe d'un carré : une seule couleur ; le gris y est voulu (voyelle éteinte à l'arrêt)
        journal.append((t.mot, t.rang, [n for n, _ in cols], purete))
        simples.append((cols[0][0], c)) if len(cols) == 1 else melanges.append((cols, c))
    glyphes, poses, decoupes = [], {}, []

    def glyphe(contours):
        """Ajoute un glyphe ; rend l'opérateur qui le pose."""
        p = np.vstack([c.reshape(-1, 2) for s in contours for c in s])
        origine = np.round((p.min(0) + p.max(0)) / 2)
        glyphes.append((origine, contours))
        k, code = divmod(len(glyphes) - 1, PAR_POLICE)
        (x, y), ex, ey = vers_page(origine, matrice) * ECH, *(CADRATIN * ECH / UNITES / matrice[i, i] for i in (0, 1))
        return f"/P{premiere + k} 1 Tf {ex:.4f} 0 0 {ey:.4f} {x:.3f} {y:.3f} Tm <{code + 1:02x}> Tj"

    for (nom, *_), rangs in cases(simples).items():
        poses.setdefault(nom, []).append(glyphe([simples[i][1] for i in rangs]))
    for cols, c in melanges:
        pose = glyphe([c])
        for nom, polys in cols:
            decoupes.append(f"q {' '.join(polygone(q) for q in polys)} W* n {couleur(PALETTE[nom])} BT {pose} ET Q")
    noires = [("noir", poses.pop("noir"))] if "noir" in poses else []
    texte = [f"{couleur(PALETTE.get(nom, D.BLANC))} BT\n" + "\n".join(p) + "\nET" for nom, p in (*noires, *poses.items())]
    polices = [(*fabriquer(glyphes[a:a + PAR_POLICE]), len(glyphes[a:a + PAR_POLICE])) for a in range(0, len(glyphes), PAR_POLICE)]
    return "\n".join([*texte, *decoupes]), polices, journal


def rosettes(img):
    """[(x, y, l, h)] : encre de chaque médaillon de fin de verset ; tailles observées de 93 à 109 %.

    Un mot peut avoir les mêmes dimensions (« نكم ») : seul un médaillon est un contour fermé, rempli aux deux tiers de sa boîte."""
    sortie = []
    for x, y, l, h, _ in composantes(img > 127, 2000):
        if not (188 <= l <= 246 and 242 <= h <= 322 and abs(l / h - ROSETTE[0] / ROSETTE[1]) < 0.03):
            continue
        bords, _ = cv2.findContours((img[y:y + h, x:x + l] > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if max(map(cv2.contourArea, bords)) > 0.5 * l * h:
            sortie.append((x, y, l, h))
    return sortie


def debord(rgb, zone, bas):
    """Encre noire posée sur le bas du cadre (carré d'arrêt de la dernière ligne) : le motif du cadre, lui, n'a pas de noir."""
    x0, _, x1, y1 = zone
    n = D.noirceur(rgb[y1:bas, x0:x1])
    return np.where(n > 0.45, n, 0).astype(np.float32)


def sans_rosettes(champ, img, med):
    """Copie du champ sans les médaillons, retirés selon leur forme exacte : une kasra ou un signe peut frôler l'ornement."""
    c = champ.copy()
    for x, y, l, h in med:
        a, b = x - 8, y - 8
        z = (img[b:y + h + 8, a:x + l + 8] > 127).astype(np.uint8)
        _, lab, st, _ = cv2.connectedComponentsWithStats(z, connectivity=8)
        k = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
        forme = np.zeros_like(z)
        bords, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(forme, bords, -1, 1, -1)
        voisins = (z > 0) & (lab != k) & (forme == 0)                      # encre étrangère au médaillon : intouchable
        halo = (cv2.dilate(forme, np.ones((7, 7), np.uint8)) > 0) & ~(cv2.dilate(voisins.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        c[b:y + h + 8, a:x + l + 8][halo | (forme > 0)] = 0
    return c


def sans_filets(champ, rgb, cadres):
    """Copie du champ sans les filets des carrés ; une lettre qui les touche ou les recouvre garde son contour."""
    c = champ.copy()
    for (x, y, l, h, e) in cadres:
        a, b, d, f = x - e - HALO, y - e - HALO, x + l + e + HALO, y + h + e + HALO
        z, px = c[b:f, a:d], rgb[b:f, a:d]
        colore = (maxi(px).astype(np.int16) - mini(px) > COLORE) & (z > 0.5)
        colore = cv2.dilate(cv2.morphologyEx(colore.astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)), np.ones((3, 3), np.uint8)) > 0
        filet = np.zeros(z.shape, bool)
        filet[HALO:-HALO, HALO:-HALO] = True
        interieur = np.zeros(z.shape, bool)
        interieur[HALO + e + 1:-HALO - e - 1, HALO + e + 1:-HALO - e - 1] = True
        halo = ~filet
        epais = cv2.dilate(cv2.morphologyEx(((z > 0.5) & halo).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8)) > 0
        z[(filet & ~interieur & ~colore) | (halo & ~epais & ~colore)] = 0
    return c


def est_eclat(boite, cadres):
    """Vrai pour un reste de filet : un mince trait droit couché le long du bord d'un carré d'arrêt."""
    x0, y0, x1, y1 = boite
    l, h = x1 - x0, y1 - y0
    if min(l, h) > ECLAT[0] or max(l, h) < ECLAT[1]:
        return False
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for x, y, cl, ch, e in cadres:
        m = e + 2 * HALO                                # l'intervalle entre deux carrés superposés est compris
        if not (x - m <= x0 and x1 <= x + cl + m and y - m <= y0 and y1 <= y + ch + m):
            continue
        bords = (y - e, y, y + ch, y + ch + e) if l > h else (x - e, x, x + cl, x + cl + e)
        if min(abs((cy if l > h else cx) - b) for b in bords) < ECLAT[0]:
            return True
    return False


def decor_page(p):
    """(fond, cadre et légende ; chemins noirs : numéro de page, cartouches, médaillons et leurs numéros ; noms de sourate posés)."""
    rgb, geo, med = p.rgb, p.geo, p.med
    fond = "\n".join([couleur(D.CREME), rect(0, 0, LARGEUR, HAUTEUR), "f", K.placer(K.dessiner(K.lire(p.native, geo, p.matrice)), p.matrice, ECH)])
    x0, y0, x1, y1 = NUMERO
    noir = [D.texte_trace(rgb[y0:y1, x0:x1], x0, y0)]
    for c in (geo.cartouche_g, geo.cartouche_d):
        x0, y0, x1, y1 = (int(v) for v in dans_filet(c))
        if c is geo.cartouche_g:                # nom de la sourate ; à droite, celui du juz
            texte, noms = cartouche(p.native, p.matrice, (x0, y0, x1, y1), p.numero)
        else:
            texte = texte_fin(p.native, p.matrice, (x0, y0, x1, y1))
        noir.append(texte)
    for x, y, l, h in med:                      # chacun d'après son propre original, chiffres compris
        champ, a, b = M.extrait(rgb, x, y, l, h), l / M.NOMINAL[0], h / M.NOMINAL[1]
        noir.append(D.chemins(champ, lambda p: (x + (p[0] - M.MARGE) * a, y + (p[1] - M.MARGE) * b)))
    return fond, " ".join(noir), noms


class _Recueil(dict):
    """Reçoit les formes sous leur forme textuelle, pour les garder d'une page à l'autre."""

    def forme(self, nom, contenu, boite):
        self[nom] = (contenu, boite)


def formes_communes(pdf):
    """Formes partagées par toutes les pages, recalculées dès que les modèles ou le code qui les produit changent."""
    cache = RACINE / "modeles" / "formes.json"
    h = hashlib.sha1(MODELES.read_bytes() + K.FICHIER.read_bytes())
    for f in (*(RACINE / "outils" / f"{m}.py" for m in ("ajustement", "trace", "comptes", "cadre", "couches", "decor", "bandeaux", "medaillon", "pdf", "couleurs", "canaux")), RACINE / "reconstruire.py"):
        h.update(f.read_bytes())
    garde = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if garde.get("cle") != h.hexdigest():
        r = _Recueil()
        _calculer_formes(r, dict(np.load(MODELES)))
        garde = {"cle": h.hexdigest(), "formes": r}
        provisoire = cache.with_name(f"formes.{os.getpid()}.tmp")
        provisoire.write_text(json.dumps(garde), encoding="utf-8")
        provisoire.replace(cache)
    for nom, (contenu, boite) in garde["formes"].items():
        pdf.forme(nom, contenu, boite)


def _calculer_formes(pdf, modele):
    """Motif, coin et légende du cadre, ornement du bandeau ; le médaillon commun ne sert qu'aux pages enluminées."""
    K.formes(pdf)
    med = " ".join(chemin([(o[0], *((q[0] - M.MARGE, q[1] - M.MARGE) for q in o[1:])) for o in ops_cubiques(k)]) for k in tracer(modele["medaillon"], aire_min=8))
    pdf.forme("Me", couleur((0, 0, 0)) + " " + med + " f*", (-6, -6, 219, 283))


def ecrire_pdf(contenu, fichier, polices=()):
    pdf = Pdf()
    formes_communes(pdf)
    pdf.page(contenu, LARGEUR, HAUTEUR, polices)
    return pdf.ecrire(fichier)


def retoucher(native, retouches):
    """Copie de l'image d'origine où chaque défaut d'impression connu est réparé : rayure comblée d'après les rangées juste au-dessus et au-dessous,
    tache effacée, ornement repris d'un exemplaire net de la même page. Aucune lettre n'est concernée, sinon par une rayure qui la traverse."""
    sortie = native.copy()
    for r in retouches:
        if "tache" in r:
            x0, y0, x1, y1 = r["tache"]
            sortie[y0:y1, x0:x1] = r.get("ton", 255)
            continue
        if "copie" in r:
            (x, y), (u, v), (l, h) = r["copie"], r["vers"], r["taille"]
            sortie[v:v + h, u:u + l] = native[y:y + h, x:x + l]
            continue
        (a, b), (x0, x1) = r["rangees"], r["colonnes"]
        n = b - a + 2
        t = (np.arange(1, n) / n).astype(np.float32)[:, None, None]
        sortie[a:b + 1, x0:x1] = np.round(native[a - 1, x0:x1] * (1 - t) + native[b + 1, x0:x1] * t).astype(np.uint8)
    return sortie


def retouches_de(numero):
    return json.loads(RETOUCHES.read_text(encoding="utf-8")).get(str(numero), [])


def preparer(numero):
    """Lit une page : image recalée, géométrie, encre du texte, carrés d'arrêt, médaillons et bandeaux."""
    native, rgb, matrice, corr = page_recalee(numero)
    retouches = retouches_de(numero)
    if retouches:
        native = retoucher(native, retouches)
        rgb = appliquer(native, matrice)
    geo = mesurer(rgb)
    x0, y0, x1, y1 = (int(round(v)) for v in geo.interieur)
    zone = (x0 + MARGE_CADRE, y0 + 2, x1 - MARGE_CADRE, y1 - 2)
    boites = B.trouver(rgb, geo.interieur)
    champ = np.zeros(rgb.shape[:2], np.float32)
    champ[zone[1]:zone[3], zone[0]:zone[2]] = couverture(rgb[zone[1]:zone[3], zone[0]:zone[2]])
    champ = effacer(champ, [(a - 6, b - 4, c + 6, d + 4) for a, b, c, d in boites])
    bas = min(zone[3] + DEBORD, int(geo.legende[3]) - 8)
    champ[zone[3]:bas, zone[0]:zone[2]] = debord(rgb, zone, bas)
    zone = (*zone[:3], bas)
    img = np.where(champ > 0.5, 255, 0).astype(np.uint8)
    noir = np.where((maxi(rgb) < NOIR_PUR) & (img > 0), 255, 0).astype(np.uint8)
    large = N.etendre(native, matrice)
    return Page(numero, corr, rgb, geo, zone, champ, img, D.carres(noir, img), rosettes(img), boites, large, N.trouver(large, geo), native, matrice)


def dessiner_note(p, note, premiere):
    """(contenu, polices) d'une note de marge complète, texte coloré compris, y compris ce qui dépasse du bord de la page."""
    large, (x, y, l, h, _) = p.large, note
    matrice = np.array(p.matrice, np.float64)
    matrice[0, 2] -= N.DEBORD_MARGE * matrice[0, 0]
    interieur = (x + 3, y + 3, x + l - 3, y + h - 3)
    champ = np.zeros(large.shape[:2], np.float32)
    champ[interieur[1]:interieur[3], interieur[0]:interieur[2]] = couverture(large[interieur[1]:interieur[3], interieur[0]:interieur[2]])
    lettres, _ = tracer_lettres(champ, interieur)
    # écriture menue, noire et rose : un trait très fin paraît gris, il est lu renforcé
    lue = large[y:y + h, x:x + l]
    neutre = (maxi(lue).astype(np.int16) - mini(lue) < COLORE)[:, :, None]
    couleurs = large.copy()
    couleurs[y:y + h, x:x + l] = np.where(neutre, np.clip(255 - GAIN_NOTE * (255.0 - lue), 0, 255), lue).astype(np.uint8)
    lettres, courbes, _ = affiner_lettres(p, lettres, matrice, [note])
    corps, polices, _ = dessiner_lettres(couleurs, lettres, courbes, matrice, p.native, premiere=premiere)
    fonds, filets = dessiner_cadres(p, [note], matrice)
    return f"q 1 0 0 1 {-N.DEBORD_MARGE * ECH} 0 cm\n{fonds}\n{corps}\n{filets}\nQ", polices


def champ_lettres(p):
    """Encre du texte seul, telle que le tracé la lit : signes des carrés renforcés, médaillons et filets retirés."""
    return sans_filets(sans_rosettes(normaliser_carres(p.champ, p.rgb, p.cadres), p.img, p.med), p.rgb, p.cadres)


def paires_a_separer(numero):
    """Points [(a, b)] au coeur de signes voisins, séparés d'un filet dans l'original (construire_separations.py)."""
    if not SEPARATIONS.exists():
        return []
    return [((a, b), (c, d)) for a, b, c, d in json.loads(SEPARATIONS.read_text(encoding="utf-8")).get(str(numero), {}).get("paires", [])]


def lettres_tracees(p):
    """(lettres de la page, premier tracé ; poussières laissées de côté)."""
    champ, _ = separer(champ_lettres(p), paires_a_separer(p.numero))
    lettres, poussieres = tracer_lettres(champ, p.zone)
    return [t for t in lettres if not est_eclat(t.boite, p.cadres)], poussieres


def chemins_unis(p, modele):
    """(fond, chemins noirs, chemins blancs, noms de sourate posés) : tout ce que la page porte hors des lettres du texte."""
    fond, noirs, noms = decor_page(p)
    bandeaux = [D.bandeau(p.rgb, b, modele["bandeau"]) for b in p.boites]
    return "\n".join([fond, *(K.placer(K.bandeau(p.native, b, p.matrice), p.matrice, ECH) for b in p.boites)]), " ".join([noirs, *(b[0] for b in bandeaux)]), " ".join(b[1] for b in bandeaux), noms


def dessiner(page):
    """(contenu PDF de la page, polices, lettres dessinées, informations)."""
    modele, p = dict(np.load(MODELES)), page
    lettres, poussieres = lettres_tracees(p)
    lettres, courbes, accord = affiner_lettres(p, lettres, cadres=p.cadres)
    fond, noirs, blancs, noms = chemins_unis(p, modele)
    decor = affiner_decor(p, noirs, blancs)
    corps, polices, journal = dessiner_lettres(p.rgb, lettres, courbes, p.matrice, p.native, p.cadres, decor)
    notes = []
    for x in p.notes:
        texte, polices_note = dessiner_note(p, x, len(polices))
        notes.append(texte)
        polices = [*polices, *polices_note]
    fonds, filets = dessiner_cadres(p, p.cadres, p.matrice)
    contenu = "\n".join([fond, *notes, fonds, corps, filets])
    return contenu, polices, lettres, {
        "accord": accord,
        "correlation_recalage": round(p.corr, 4), "traces": len(lettres), "medaillons": len(p.med), "carres": len(p.cadres), "notes_de_marge": [(x - N.DEBORD_MARGE, *r) for x, *r in p.notes],
        "bandeaux": p.boites, "poussieres_non_tracees": poussieres, "noms": noms, "couleurs": dict(Counter(c for _, _, cs, _ in journal for c in cs))}


def fichiers(numero):
    """(flux, pdf, lettres tracées) de la page."""
    return tuple(SORTIE / f"page{numero:03d}.{x}" for x in ("flux", "pdf", "traces"))


def effacer_page(numero):
    """Retire les fichiers d'une page : jamais de résultat périmé après un échec."""
    for f in fichiers(numero):
        f.unlink(missing_ok=True)


def dessiner_page(page):
    """Écrit le flux, le PDF et les lettres de la page ; rend ses informations."""
    SORTIE.mkdir(exist_ok=True)
    flux, pdf, traces = fichiers(page.numero)
    effacer_page(page.numero)
    contenu, polices, lettres, infos = dessiner(page)
    flux.write_bytes(emballer(contenu, polices))
    ecrire_pdf(contenu, pdf, polices)
    traces.write_bytes(gzip.compress(pickle.dumps([[c.pts.astype(np.float32) for c in t.contours] for t in lettres]), 3))
    return infos


if __name__ == "__main__":
    discret()
    print(json.dumps(dessiner_page(preparer(int(sys.argv[1]))), ensure_ascii=False, default=lambda v: v.item()))
