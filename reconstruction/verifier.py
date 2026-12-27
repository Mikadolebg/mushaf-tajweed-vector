"""Vérification finale d'une page : PDF reconstruit (rendu par Ghostscript) contre l'édition numérique non agrandie.

N'utilise ni la police ni les étapes de reconstruction : seulement les deux images."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from canaux import maxi, mini                                          # noqa: E402
from comptes import GAMMA                                              # noqa: E402
from couleurs import FONCE, NOMS, PALETTE, classer, seuil_fonce      # noqa: E402
from geometrie import mesurer                                         # noqa: E402
from source_authentique import page_recalee                          # noqa: E402
from source_pdf import HAUTEUR, LARGEUR                    # noqa: E402

ZONES = {"legende": (12, 5410, 3590, 5706), "numero": (1400, 5730, 2200, 5900)}
# « tete » (fond crème et filets) : seuls les blocs absents ou ajoutés comptent ; cartouches : écriture de 2 px de large
FORME_MIN = {"texte": 0.94, "cartouche_g": 0.75, "cartouche_d": 0.75, "tete": 0.0, "legende": 0.88, "numero": 0.93}
AIRE_ECART = 45         # px ; le plus petit point de la page en fait environ 450
ENCRE = 210             # seuil incluant les lettres grises, sur fond blanc
ENCRE_FOND_CREME = {"numero": 108, "tete": 108}      # le fond crème a un minimum de 215 : mi-chemin vers le noir
TEINTE_MAX = 75         # écart de canal toléré par rapport au voisinage
VISIBLE = 40            # écart minimal à une couleur du texte


def rendre(pdf, page=1):
    gs = shutil.which("gswin64c") or shutil.which("gs")
    if not gs:
        raise RuntimeError("Ghostscript introuvable")
    with tempfile.TemporaryDirectory() as d:
        png = Path(d) / "p.png"
        subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=png16m", "-r72", "-dGraphicsAlphaBits=4", "-dTextAlphaBits=4",
                        f"-dFirstPage={page}", f"-dLastPage={page}", f"-sOutputFile={png}", str(pdf)], check=True)
        im = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    if im.shape != (HAUTEUR, LARGEUR, 3):
        raise ValueError(f"taille de rendu inattendue {im.shape}")
    return im


def _blocs(m, aire=AIRE_ECART, epaisseur=1):
    nb, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in st[i]) for i in range(1, nb)
            if st[i, 4] >= aire and min(st[i, 2], st[i, 3]) > epaisseur]       # un liseré n'est pas un signe


def ecarts_forme(a, b, seuil=ENCRE):
    """Recouvrement de l'encre ; blocs absents ; blocs ajoutés (tolérance 2 px)."""
    ga, gb = mini(a) < seuil, mini(b) < seuil
    k = np.ones((5, 5), np.uint8)
    absent = ga & ~(cv2.dilate(gb.astype(np.uint8), k) > 0)
    ajoute = gb & ~(cv2.dilate(ga.astype(np.uint8), k) > 0)
    return float((ga & gb).sum() / max(1, (ga | gb).sum())), _blocs(absent), _blocs(ajoute)


def _couleur_origine(z, m):
    """Couleur nominale dominante de l'original au coeur de la région m."""
    prof = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    px = z[(prof >= min(3.0, 0.6 * float(prof.max()))) & m]
    n = np.bincount(classer(px[None].copy())[0], minlength=len(NOMS))
    if n[0] + n[1] > 0.5 * n.sum():         # neutre : gris ou noir selon la part de pixels foncés
        return "gris" if np.mean(z[m].min(1) < FONCE) < seuil_fonce(int(m.sum())) else "noir"
    return NOMS[int(n.argmax())]


def ecarts_couleur(a, b):
    """Chaque plage de couleur unie du rendu doit avoir la même couleur nominale dans l'original."""
    faux, nb_plages = [], 0
    for nom, rvb in PALETTE.items():
        bas, haut = np.clip(np.array(rvb) - 3, 0, 255), np.clip(np.array(rvb) + 3, 0, 255)
        plage = (cv2.inRange(b, bas, haut) > 0).astype(np.uint8)
        nb, lab, st, _ = cv2.connectedComponentsWithStats(plage, connectivity=4)
        for i in range(1, nb):
            x, y, l, h, n = (int(v) for v in st[i])
            if n < AIRE_ECART:
                continue
            nb_plages += 1
            vu = _couleur_origine(a[y:y + h, x:x + l], lab[y:y + h, x:x + l] == i)
            if vu != nom:
                faux.append((x, y, l, h, n, nom, vu))
    # sens inverse : une partie colorée de l'original absorbée par la voisine
    ca, cb = classer(a.copy()), classer(b.copy())
    encre = cv2.erode(((mini(a) < ENCRE) & (mini(b) < ENCRE)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    chroma = maxi(a) - mini(a)
    absorbe = encre & (ca != cb) & (chroma > VISIBLE)
    absorbe = cv2.morphologyEx(absorbe.astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    for x, y, l, h, n in _blocs(absorbe):
        z = absorbe[y:y + h, x:x + l] > 0
        faux.append((x, y, l, h, n, NOMS[np.bincount(cb[y:y + h, x:x + l][z]).argmax()], NOMS[np.bincount(ca[y:y + h, x:x + l][z]).argmax()]))
    return faux, nb_plages


def adoucir(rendu, matrice):
    """Ramène le rendu à la définition de la source puis à la taille de page : mêmes bords adoucis des deux côtés.

    L'éditeur additionne les encres dans une échelle linéaire (comptes.py) : la réduction se fait dans la même."""
    k = float(np.hypot(matrice[0, 0], matrice[1, 0]))
    h, l = rendu.shape[:2]
    versant = ((np.arange(256) / 255) ** GAMMA).astype(np.float32)[rendu]
    petit = cv2.resize(versant, (round(l * k), round(h * k)), interpolation=cv2.INTER_AREA)
    petit = np.round(255 * np.clip(petit, 0, 1) ** (1 / GAMMA)).astype(np.uint8)
    return cv2.resize(petit, (l, h), interpolation=cv2.INTER_CUBIC)


def comparer(origine, rendu, zones, doux=None):
    """`rendu` : couleurs exactes ; `doux` : même rendu à la douceur de la source, pour comparer les formes."""
    doux = rendu if doux is None else doux
    res = {"formes": {}, "ecarts": []}
    for nom, (x0, y0, x1, y1) in zones.items():
        a, b = origine[y0:y1, x0:x1], rendu[y0:y1, x0:x1]
        iou, absents, ajoutes = ecarts_forme(a, doux[y0:y1, x0:x1], ENCRE_FOND_CREME.get(nom, ENCRE))
        res["formes"][nom] = round(iou, 4)
        if iou < FORME_MIN.get(nom, 0.95):
            res["ecarts"].append((nom, "forme", round(iou, 4)))
        res["ecarts"] += [(nom, t, x + x0, y + y0, l, h, n) for t, L in (("absent", absents), ("ajouté", ajoutes)) for x, y, l, h, n in L]
        if nom == "texte":
            faux, res["plages_de_couleur"] = ecarts_couleur(a, b)
            res["ecarts"] += [(nom, f"couleur {r} au lieu de {v}", x + x0, y + y0, l, h, n) for x, y, l, h, n, r, v in faux]
    return res


def encre_sur_cadre(origine, doux, geo):
    """Encre du texte (noire ou rose, couleurs absentes du motif) présente d'un seul côté sur les quatre bandes du cadre."""
    x0, y0, x1, y1 = (int(round(v)) for v in geo.interieur)
    haut, bas = int(geo.exterieur[1]) + 4, int(geo.legende[3]) - 8
    bande = np.zeros(origine.shape[:2], bool)
    bande[haut:bas] = True
    bande[y0 + 5:y1 - 6, x0 + 5:x1 - 5] = False
    for c in (geo.cartouche_g, geo.cartouche_d):                # contrôlés à part
        bande[:y0 + 5, int(c[0]) - 4:int(c[2]) + 5] = False
    noir = lambda z: maxi(z) < 100
    rose = lambda z: (z[:, :, 0] > 140) & (z[:, :, 1] < 70) & (z[:, :, 2] > 60)
    k, sortie = np.ones((5, 5), np.uint8), []
    for masque in (noir, rose):
        a, b = masque(origine) & bande, masque(doux) & bande
        la, lb = (cv2.dilate(m.astype(np.uint8), k) > 0 for m in (masque(origine), masque(doux)))
        sortie += [("cadre", t, *q) for t, m in (("absent", a & ~lb), ("ajouté", b & ~la)) for q in _blocs(m)]
    return sortie


def ecarts_teinte(origine, doux, x0, y0, x1, y1):
    """Blocs dont la couleur n'existe pas à moins de 2 px sur l'autre image, dans les deux sens (bandeaux compris)."""
    a, b, k = origine[y0:y1, x0:x1], doux[y0:y1, x0:x1], np.ones((5, 5), np.uint8)

    def hors(p, q):
        """Pixels de p hors de l'intervalle local de q, canal par canal."""
        d = np.maximum(cv2.subtract(cv2.erode(q, k), p), cv2.subtract(p, cv2.dilate(q, k)))
        return maxi(d) > TEINTE_MAX
    return [("teinte", t, x + x0, y + y0, l, h, n) for t, m in (("original", hors(a, b)), ("dessin", hors(b, a))) for x, y, l, h, n in _blocs(m, epaisseur=4)]


def zones_de(geo):
    """Zones contrôlées : texte et cartouches suivent la page ; le bandeau entier au-dessus du cadre est inclus."""
    x0, y0, x1, y1 = (int(round(v)) for v in geo.interieur)
    c = {nom: (int(q[0]) + 11, int(q[1]) + 11, int(q[2]) - 11, int(q[3]) - 11) for nom, q in (("cartouche_g", geo.cartouche_g), ("cartouche_d", geo.cartouche_d))}
    return {"texte": (x0 + 5, y0 + 5, x1 - 5, y1 - 2), **c, "tete": (0, 0, LARGEUR, int(geo.exterieur[1]) - 4),
            **ZONES, "numero": (1400, int(geo.legende[4]) + 14, 2200, 5900)}


def verifier_page(n, pdf):
    _, origine, matrice, _ = page_recalee(n)
    r = rendre(pdf)
    geo, doux = mesurer(origine), adoucir(r, matrice)
    res = comparer(origine, r, zones_de(geo), doux)
    res["ecarts"] += encre_sur_cadre(origine, doux, geo)
    for nom in ("texte", "legende", "cartouche_g", "cartouche_d", "numero"):
        res["ecarts"] += ecarts_teinte(origine, doux, *zones_de(geo)[nom])
    return res


def principal(n):
    pdf = RACINE / "sortie" / f"page{n:03d}.pdf"
    bilan = json.loads(pdf.with_suffix(".json").read_text(encoding="utf-8"))
    res = verifier_page(n, pdf)
    return res, bilan.get("anomalies", {})


if __name__ == "__main__":
    res, anomalies = principal(int(sys.argv[1]))
    print("formes :", res["formes"], "| plages de couleur contrôlées :", res["plages_de_couleur"])
    for e in res["ecarts"]:
        print("  écart :", e)
    for k, v in anomalies.items():
        print("  anomalie :", k, v)
    ok = not res["ecarts"] and not anomalies
    print("CONFORME" if ok else "A EXAMINER")
    sys.exit(0 if ok else 1)
