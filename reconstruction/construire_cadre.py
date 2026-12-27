"""Formes communes du décor, en vectoriel : motif et coin du cadre, légende -> modeles/cadre.json

Le motif et le coin sont relus dans modeles/motif_cadre.npz : couleurs de chaque huitième de px, retrouvées en recoupant toutes les répétitions du cadre
sur six variantes de page (essais_methode/tuile_cadre.py). La légende est ajustée comme les lettres, sur la médiane sans bruit d'une vingtaine de pages."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from cadre import ARETES, FICHIER, FINESSE, HAUTEURS                          # noqa: E402
from comptes import lineaire                                # noqa: E402
from couleurs import PALETTE                                # noqa: E402
from exactitude import affiner_signes, comptes_noirs        # noqa: E402
from glyphes import Contour, _grouper                       # noqa: E402
from pdf import couleur                                     # noqa: E402
from trace import polyligne, tracer                         # noqa: E402

FOND, OR, BLANC, ROUGE, OMBRE = 0, 1, 2, 3, 5               # étiquettes du motif
PAR_PX = 8
PAS = 34.0              # px nominaux d'une répétition
BORD_MOTIF = 1.90       # px : le bord extérieur du cadre dans le tableau du motif
DROIT, ECART_DROIT = 6.0, .6            # px : longueur d'un bord de bandeau dit horizontal ; son écart au bord mesuré, au plus
FIN_PROFIL, BOUT = .02, 12.0            # px : finesse gardée à un bord mesuré ; prolongement permis à ses bouts
OR_PASTILLE = (251, 186, 0)
COUCHES = ((OMBRE, (OMBRE, OR, BLANC, ROUGE), 60), (OR, (OR, BLANC, ROUGE), 20), (BLANC, (BLANC,), 10), (ROUGE, (ROUGE,), 24))      # de l'arrière vers l'avant ; aire minimale, en cases


def _texte(courbes, f):
    n = lambda p: " ".join(f"{v * FINESSE:.0f}" for v in f(p))
    return n(courbes[0][0]) + " m " + " ".join(" ".join(n(p) for p in c[1:]) + " c" for c in courbes) + " h"


def _nettoyer(m, aire):
    """Sans tache ni trou plus petits que `aire` cases."""
    m = m.astype(np.uint8)
    for sens in (1, 0):
        nb, lab, st, _ = cv2.connectedComponentsWithStats((m == sens).astype(np.uint8), connectivity=8 if sens else 4)
        petits = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < aire)
        m[np.isin(lab, petits[petits > 0])] = 1 - sens
    return m


def aplats(e, teintes, f):
    o = []
    for k, couvertes, aire in COUCHES:
        champ = cv2.GaussianBlur(_nettoyer(np.isin(e, couvertes), aire).astype(np.float32), (0, 0), 1.6)
        c = tracer(champ, aire_min=aire * .6, tol=.35, lissage=2.0, pas_coin=5.0)
        o.append(couleur(teintes[k]) + " " + " ".join(_texte(q, f) for q in c) + " f*")
    return "\n".join(o)


def _profils(d):
    """[(x, y)] : tracé mesuré de chacun des huit bords horizontaux du bandeau, en px du modèle ; l'original les penche de quelques dixièmes de px d'un bout à l'autre."""
    (l, h), m = d["taille"], d["profils"]
    x = (np.arange(m.shape[1]) + .5) / m.shape[1] * l
    sortie = []
    for part, ecart in zip(ARETES, m):
        ok = np.isfinite(ecart)
        sortie.append((x[ok], (part + ecart[ok] / HAUTEURS[0]) * h))
    return sortie


def _suivre(profil, x0, x1):
    """Points d'un bord entre x0 et x1, sans ceux qu'une droite remplace."""
    x, y = profil
    dedans = x[(x > min(x0, x1)) & (x < max(x0, x1))]
    p = np.array([[u, np.interp(u, x, y)] for u in (min(x0, x1), *dedans, max(x0, x1))])
    garde = [0]
    for i in range(1, len(p) - 1):
        a, b = p[garde[-1]], p[i + 1]
        q = p[garde[-1]:i + 2]
        if np.abs(np.interp(q[:, 0], [a[0], b[0]], [a[1], b[1]]) - q[:, 1]).max() > FIN_PROFIL:
            garde.append(i)
    p = p[[*garde, len(p) - 1]]
    return p if x0 <= x1 else p[::-1]


def _redresser(contour, profils):
    """Contour dont les bords presque horizontaux suivent exactement les bords mesurés."""
    c, sortie = np.array(contour, np.float64), []
    for q in c:
        milieu = q[:, 0].mean()
        ecarts = [np.abs(q[:, 1] - np.interp(q[:, 0], x, y)).max() if x[0] - BOUT <= milieu <= x[-1] + BOUT else np.inf for x, y in profils]
        k = int(np.argmin(ecarts))
        if np.ptp(q[:, 0]) >= DROIT and ecarts[k] <= ECART_DROIT:
            p = _suivre(profils[k], q[0, 0], q[3, 0])
            sortie += [[np.stack([a, a + (b - a) / 3, a + (b - a) * 2 / 3, b]), True] for a, b in zip(p, p[1:])]
        else:
            sortie.append([q.copy(), False])
    for i, (q, droit) in enumerate(sortie):                 # les courbes voisines rejoignent le bord redressé
        avant, apres = sortie[i - 1], sortie[(i + 1) % len(sortie)]
        if not droit:
            q[0] = avant[0][3] if avant[1] else q[0]
            q[3] = apres[0][0] if apres[1] else q[3]
        elif avant[1]:
            q[0, 1] = avant[0][3, 1] = (q[0, 1] + avant[0][3, 1]) / 2
    return np.array([q for q, _ in sortie])


def bandeau(d):
    """Ornement des bandeaux de sourate, sans le nom ni les nombres ; repéré depuis son coin haut gauche."""
    e, r, marge, (l, h) = d["e"].copy(), int(d["R"]), int(d["marge"]), d["taille"]
    noir, vert, dore, blanc = range(4)
    f = lambda p: (p[0] / r - marge, p[1] / r - marge)
    _, lab = cv2.connectedComponents((e != noir).astype(np.uint8), connectivity=4)

    def vider(x, y, ton):
        """Tout ce qu'entoure le trait noir autour de (x, y), restes de texte compris, prend la couleur `ton`."""
        bords, _ = cv2.findContours((lab == lab[y, x]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        plein = np.zeros(e.shape, np.uint8)
        cv2.drawContours(plein, bords, -1, 1, -1)
        e[plein > 0] = ton

    for cx in (0.1987, 0.8013):                             # disques verts : le texte blanc y est propre à chaque sourate
        x, y = int((cx * l + marge) * r), int((.25 * h + marge) * r)          # sous l'anneau, au-dessus du texte
        vider(x, y, vert)
    vider(int((l / 2 + marge) * r), int((.17 * h + marge) * r), blanc)       # intérieur du cartouche du nom
    profils = _profils(d)
    bord = np.vstack([_suivre(profils[0], 0, l), _suivre(profils[7], l, 0)]) * FINESSE
    o = [couleur((0, 0, 0)), " ".join(f"{x:.0f} {y:.0f} {'l' if i else 'm'}" for i, (x, y) in enumerate(bord)) + " h f"]
    for k, ton in ((vert, (0, 150, 63)), (dore, (195, 161, 54)), (blanc, (255, 255, 255))):
        champ = cv2.GaussianBlur(_nettoyer(e == k, 40).astype(np.float32), (0, 0), 1.1)
        champ[:marge * r] = champ[:, :marge * r] = champ[int((h + marge) * r):] = champ[:, int((l + marge) * r):] = 0
        o.append(couleur(ton) + " " + " ".join(_texte(_redresser([[f(p) for p in b] for b in q], profils), lambda p: p)
                                                        for q in tracer(champ, aire_min=24, tol=.3, lissage=1.6, pas_coin=5.0)) + " f*")
    return "\n".join(o), [float(l), float(h)]


def legende(im, x1, y1):
    """Forme de la légende : pastilles et textes, repérés depuis le coin droit (bord extérieur du cadre) ; `im` : image médiane RVB."""
    haut, gauche, bas, droite = int(y1) + 3, int(x1) - 1612, int(y1) + 137, int(x1) - 4
    z = im[haut:bas, gauche:droite]
    vif = (z.max(2).astype(int) - z.min(2) > 60) | ((z.min(2) > 140) & (z.max(2) < 200))
    vert = ((np.abs(z.astype(int) - (0, 150, 63)).max(2) < 12).mean(0) > .8)[None]          # filets verticaux
    _, lab, st, _ = cv2.connectedComponentsWithStats(cv2.erode((vif & ~vert).astype(np.uint8), np.ones((9, 9), np.uint8)))
    o, sans = [], z.copy()
    for i in range(1, len(st)):
        if st[i, 4] < 300:
            continue
        ton = np.median(z[lab == i], 0).astype(int)
        nom = min((*PALETTE, "pastille"), key=lambda n: np.abs(np.array(PALETTE.get(n, OR_PASTILLE)) - ton).sum())
        rvb = PALETTE.get(nom, OR_PASTILLE)
        x, y, l, h = st[i, 0] - 7, st[i, 1] - 7, st[i, 2] + 14, st[i, 3] + 14
        canal = int(np.argmin(rvb))
        a = (255 - lineaire(z[y:y + h, x:x + l, canal]).astype(float)) / (255 - lineaire(np.array(rvb, np.uint8))[canal])
        a = np.where(a < .02, 0, a)
        cx, cy, r = ((a.sum(0) * (np.arange(l) + .5)).sum() / a.sum(), (a.sum(1) * (np.arange(h) + .5)).sum() / a.sum(), np.sqrt(a.sum() / np.pi))
        cx, cy, k = cx + x + gauche - x1, cy + y + haut - y1, .5522848 * r
        arcs = [[(cx + r, cy), (cx + r, cy + k), (cx + k, cy + r), (cx, cy + r)], [(cx, cy + r), (cx - k, cy + r), (cx - r, cy + k), (cx - r, cy)],
                [(cx - r, cy), (cx - r, cy - k), (cx - k, cy - r), (cx, cy - r)], [(cx, cy - r), (cx + k, cy - r), (cx + r, cy - k), (cx + r, cy)]]
        o.append(couleur(rvb) + " " + _texte(arcs, lambda p: p) + " f")
        sans[y:y + h, x:x + l] = 255
    if len(o) != 8:
        raise ValueError(f"{len(o)} pastilles au lieu de 8")
    sans[:, vert[0]] = 255
    encre = 1 - lineaire(sans.max(2)).astype(np.float32) / 255
    encre[sans.max(2).astype(int) - sans.min(2) > 60] = 0
    premiers = [polyligne(c) for c in tracer(encre, aire_min=1.5, tol=.15, lissage=.6, pas_coin=1.6)]
    signes = [[c.pts for c in g] for g in _grouper([Contour((), p) for p in premiers])]
    courbes, e, vus = affiner_signes(comptes_noirs(sans), np.ones(encre.shape, bool), signes)
    print("légende :", len(signes), "signes,", int(vus.sum()), "pixels, écarts", np.bincount(np.abs(e[vus])).tolist())
    f = lambda p: (p[0] + gauche - x1, p[1] + haut - y1)
    o.append(couleur((0, 0, 0)) + " " + " ".join(_texte(c, f) for s in courbes for c in s) + " f*")
    return "\n".join(o)


if __name__ == "__main__":
    d = np.load(RACINE / "modeles" / "motif_cadre.npz")
    teintes, e, c = [tuple(map(int, t)) for t in d["palette"]], d["motif"].copy(), d["coin"].copy()
    bord = int(BORD_MOTIF * PAR_PX)
    e[:int(5.2 * PAR_PX)] = e[int(36.4 * PAR_PX):] = FOND
    c[:20] = c[:, :20] = FOND
    formes = {"Mo": (aplats(np.hstack([e] * 3), teintes, lambda p: ((p[0] - e.shape[1]) / e.shape[1] * PAS, p[1] / PAR_PX - BORD_MOTIF)), (-2.5 * FINESSE, 0, (PAS + 2.5) * FINESSE, 38 * FINESSE)),
              "Co": (aplats(c, teintes, lambda p: (p[0] / PAR_PX, p[1] / PAR_PX)), (0, 0, (float(d["taille"][0]) - 2) * FINESSE, (float(d["taille"][1]) - 2) * FINESSE)),
              "Le": (legende(d["legende"], *d["repere"]), (-1625 * FINESSE, 0, 0, 142 * FINESSE))}
    ornement, taille = bandeau(np.load(RACINE / "modeles" / "motif_bandeau.npz"))
    formes["Ba"] = (ornement, (0, -FINESSE, taille[0] * FINESSE, (taille[1] + 1) * FINESSE))
    FICHIER.write_text(json.dumps({"bandeau": taille, "pas": PAS, "coin": [float(v) for v in d["taille"]], "formes": formes}), encoding="utf-8")
    print({k: len(v[0]) for k, v in formes.items()}, "octets")
