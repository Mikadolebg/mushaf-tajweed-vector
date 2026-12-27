"""Décor commun : fond, cadre à motifs, légende, cartouches, médaillons, carrés d'arrêt."""
import cv2
import numpy as np
import bandeaux as B
from canaux import maxi
from couches import couches
from pdf import ECH, chemin, couleur, ops_cubiques, rect
from trace import tracer

CREME, BLANC = (255, 251, 221), (255, 255, 255)
VERT, BLEU = (0, 150, 63), (0, 174, 239)
TRAIT_MIN = 30          # px : plus petit côté visible d'un carré d'arrêt
FILET = 4.6             # épaisseur des filets verts du cadre, px
COULEURS_MOTIF = [BLEU, (202, 152, 1), (255, 255, 255), (230, 20, 20)]
PLAN_MOTIF = ((1, (1, 2, 3)), (2, (2,)), (3, (3,)))       # or (fond du blanc et du rouge), blanc, rouge
EPAISSEUR, COIN = 80.0, 93.0
NB_LARGEUR, NB_HAUTEUR = 46, 69


def _poser(nom, a, b, c, d, e, f):
    return f"q {a:.5f} {b:.5f} {c:.5f} {d:.5f} {e * ECH:.1f} {f * ECH:.1f} cm /{nom} Do Q"


def encadre(x0, y0, x1, y1, ep, c=VERT, fond=BLANC):
    """Rectangle rempli ; (x0..y1) = bord extérieur du filet."""
    return "\n".join([couleur(c), rect(x0, y0, x1, y1), "f", couleur(fond), rect(x0 + ep, y0 + ep, x1 - ep, y1 - ep), "f"])


def noirceur(rgb):
    return 1 - maxi(rgb).astype(np.float32) / 255


def chemins(champ, f, **options):
    """Contours d'un champ de couverture, transformés par f(point) -> point de page."""
    o = {"aire_min": 8.0, "tol": 0.4, "lissage": 1.6, "pas_coin": 3.5, **options}
    return " ".join(chemin([(e[0], *(f(p) for p in e[1:])) for e in ops_cubiques(k)]) for k in tracer(champ, **o))


def texte_trace(rgb, x0, y0, f=lambda p: p, **options):
    """Vectorise un texte noir ; (x0, y0) = origine de l'extrait dans la page."""
    return chemins(noirceur(rgb), lambda p: f((p[0] + x0, p[1] + y0)), **options)


def lire_chemin(texte):
    """Contours fermés, en polylignes (n, 2) de px, d'un texte écrit par `pdf.chemin`."""
    contours, pts, args = [], [], []
    for j in texte.split():
        if j not in ("m", "l", "c", "h"):
            args.append(float(j) / ECH)
            continue
        if j == "m":
            pts = [np.array([args])]
        elif j == "l":
            pts.append(np.array([args]))
        elif j == "c":
            a, b, c, d = pts[-1][-1], *np.reshape(args, (3, 2))
            t = np.linspace(0, 1, 9)[1:, None]
            pts.append((1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t * t * (1 - t) * c + t ** 3 * d)
        else:
            contours.append(np.vstack(pts))
        args = []
    return contours


def bandeau(rgb, boite, modele):
    """(chemins noirs du nom de la sourate, chemins blancs de ses nombres), tracés depuis la page ; l'ornement est posé par cadre.bandeau."""
    x0, y0, x1, y1 = boite
    kx, ky = (x1 - x0) / B.LARGEUR_MODELE, (y1 - y0) / B.HAUTEUR_MODELE
    page = lambda dx, dy: lambda p: (x0 + (p[0] + dx) * kx, y0 + (p[1] + dy) * ky)
    nom, nombres = B.textes(rgb, boite, modele)
    blancs = " ".join(chemins(n, page(x - B.RAYON_DISQUE, y - B.RAYON_DISQUE)) for n, (x, y) in zip(nombres, B.DISQUES))
    return chemins(nom, page(*B.ZONE_NOM[:2]), lissage=2.2, tension=7.0), blancs


def disque(x, y, r):
    k = 0.5522848 * r
    return chemin([("M", (x + r, y)), ("C", (x + r, y + k), (x + k, y + r), (x, y + r)), ("C", (x - k, y + r), (x - r, y + k), (x - r, y)),
                   ("C", (x - r, y - k), (x - k, y - r), (x, y - r)), ("C", (x + k, y - r), (x + r, y - k), (x + r, y))])


def _epaisseur(noir, x, y, l, h):
    """Épaisseur du filet d'un carré, mesurée au milieu de ses quatre côtés ; deux peuvent toucher une lettre ou un autre carré."""
    cx, cy = x + l // 2, y + h // 2
    rayons = (noir[cy, x - 14:x][::-1], noir[cy, x + l:x + l + 14], noir[y - 14:y, cx][::-1], noir[y + h:y + h + 14, cx])
    return int(sorted((r > 127).argmin() if (r <= 127).any() else len(r) for r in rayons)[1])


def _vide_au_bord(dedans):
    """Vrai si l'intérieur d'un cadre est surtout blanc le long de ses quatre filets.

    Ne le sont pas : le coeur de la rosace du rub‘, ni la fenêtre à barreaux du mihrab de prosternation (p. 293)."""
    if min(dedans.shape) <= 6:
        return False
    barreaux = dedans.mean(1).max() > 0.92                  # une rangée noire de part en part ; deux points de tâ’ en couvrent 0,86 (p. 360)
    return not barreaux and max(dedans[:2].mean(), dedans[-2:].mean(), dedans[:, :2].mean(), dedans[:, -2:].mean()) < 0.5


def _carres_accoles(noir, encre, connus):
    """Carrés dont une lettre, l'intérieur ou un autre carré touche le filet : retrouvés par leurs quatre côtés.

    Une lettre colorée peut masquer un coin : un côté doit être encré partout, et noir pour sa plus grande partie."""
    n, tout = (noir > 127).astype(np.uint8), (encre > 127).astype(np.uint8)
    for x, y, l, h, e in connus:
        n[y - e:y + h + e, x - e:x + l + e] = 0
    traits = cv2.morphologyEx(n, cv2.MORPH_OPEN, np.ones((1, TRAIT_MIN), np.uint8))
    _, _, st, _ = cv2.connectedComponentsWithStats(traits, connectivity=8)
    lignes = sorted((int(y), int(x), int(l), int(h)) for x, y, l, h, _ in st[1:] if l <= 96 and 3 <= h <= 13)
    sortie = []
    for i, (y0, x0, l0, h0) in enumerate(lignes):
        for y1, x1, l1, h1 in lignes[i + 1:]:
            haut, x, l = y1 + h1 - y0, min(x0, x1), max(x0 + l0, x1 + l1) - min(x0, x1)
            if not 30 <= haut <= 96 or l > 96 or min(l0, l1) < 0.6 * l or (abs(x1 - x0) > 4 and abs(x1 + l1 - x0 - l0) > 4):
                continue
            z, t = n[y0:y0 + haut, x:x + l], tout[y0:y0 + haut, x:x + l]
            montants = (z.mean(0) > 0.6) & (t.mean(0) > 0.88)       # colonnes des deux montants
            g, d = int(montants[:14].sum()), int(montants[-14:].sum())
            if min(g, d) >= 3 and l - g - d >= 26 and _vide_au_bord(z[h0 + 2:y1 - y0 - 2, g + 2:l - d - 2]):    # l'intérieur se lit sur les bords internes des filets
                sortie.append((x + g, y0 + h0, l - g - d, y1 - y0 - h0, max(g, d)))
                break
    return sortie


def carres(noir, encre=None):
    """Carrés d'arrêt [(x, y, l, h, épaisseur)] ; (x, y, l, h) = intérieur blanc.

    `noir` : encre noire seule ; `encre` : toute l'encre (par défaut, la même). Reconnus par leur trou rectangulaire ou, si un signe touche le filet, par leur contour extérieur."""
    cs, hi = cv2.findContours(noir, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c, h in zip(cs, hi[0] if hi is not None else ()):
        x, y, l, ha = cv2.boundingRect(c)
        if h[3] >= 0:                                       # trou : son contour suit l'encre voisine
            x, y, l, ha = x + 1, y + 1, l - 2, ha - 2
            if 40 <= l <= 80 and 12 <= ha <= 80 and cv2.contourArea(c) >= 0.93 * l * ha:
                e = _epaisseur(noir, x, y, l, ha)
                if 3 <= e <= 12:
                    out.append((x, y, l, ha, e))
        elif 58 <= l <= 96 and 30 <= ha <= 96 and cv2.contourArea(c) > 0.95 * (l - 1) * (ha - 1):
            z = noir[y:y + ha, x:x + l] > 127
            e = next((k for k in range(3, 13) if z[ha // 4:-ha // 4, k].mean() < 0.35), 0)
            cote = [z[1:4].mean(), z[-4:-1].mean(), z[:, 1:4].mean(), z[:, -4:-1].mean()]      # la boîte peut déborder d'un pixel
            if e and min(cote) > 0.84 and _vide_au_bord(z[e + 2:-e - 2, e + 2:-e - 2]):
                out.append((x + e, y + e, l - 2 * e, ha - 2 * e, e))
    out += _carres_accoles(noir, noir if encre is None else encre, out)
    uniques = []
    for q in sorted(out):
        if not any(abs(q[0] - r[0]) < 12 and abs(q[1] - r[1]) < 12 for r in uniques):
            uniques.append(q)
    return uniques
