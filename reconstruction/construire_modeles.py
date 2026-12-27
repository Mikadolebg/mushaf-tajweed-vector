"""Modèles du décor (motif et coin du cadre, médaillon, légende) moyennés sur la source authentique."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from decor import COIN, EPAISSEUR, NB_HAUTEUR, NB_LARGEUR            # noqa: E402
import bandeaux as B                                                 # noqa: E402
from couleurs import NOMS, classer                                   # noqa: E402
from geometrie import mesurer                                        # noqa: E402
from medaillon import TAILLE, extrait, moyenner                      # noqa: E402
from source_authentique import page_recalee                          # noqa: E402

PAGES = (3, 4, 95, 246)
PAGES_BANDEAUX = (50, 106, 187, 208, 235, 293, 341, 396, 411, 507, 523, 554, 582, 597, 604)
K = 4                       # suréchantillonnage des modèles
N = 292                     # largeur du motif (px modèle)


def _prelever(native, m, x, y):
    """Échantillonne l'image native aux coordonnées de page (x, y continues)."""
    x, y = np.broadcast_arrays(x - 0.5, y - 0.5)
    u = (m[0, 0] * x + m[0, 1] * y + m[0, 2]).astype(np.float32)
    v = (m[1, 0] * x + m[1, 1] * y + m[1, 2]).astype(np.float32)
    return np.clip(cv2.remap(native, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 255).astype(np.uint8)


def page(n):
    cv2.setNumThreads(1)
    native, im, m, corr = page_recalee(n)
    native = native.astype(np.float32)
    g = mesurer(im)
    a0, b0, a1, b1 = g.interieur
    x0, y0, x1, y1 = g.exterieur
    e = EPAISSEUR
    kg, kh, kd, kb = (a0 - x0) / e, (b0 - y0) / e, (x1 - a1) / e, (y1 - b1) / e
    lx = (x1 - x0 - COIN * (kg + kd)) / NB_LARGEUR
    ly = (y1 - y0 - COIN * (kh + kb)) / NB_HAUTEUR
    u = ((np.arange(N) + 0.5) / N)[None, :]
    v = ((np.arange(int(e) * K) + 0.5) / K)[:, None]
    motifs = []
    for i in range(NB_LARGEUR):
        x = x0 + COIN * kg + (i + u) * lx
        motifs += [_prelever(native, m, x, y1 - v * kb)] + ([_prelever(native, m, x, y0 + v * kh)] if 900 < x0 + i * lx < 2650 else [])
    for i in range(NB_HAUTEUR):
        y = y0 + COIN * kh + (i + u) * ly
        motifs += [_prelever(native, m, x0 + v * kg, y), _prelever(native, m, x1 - v * kd, y)]
    c = ((np.arange(100 * K) + 0.5) / K)
    X, Y = np.meshgrid(c, c)
    coins = [_prelever(native, m, *p) for p in ((x0 + X * kg, y0 + Y * kh), (x1 - X * kd, y0 + Y * kh), (x0 + X * kg, y1 - Y * kb), (x1 - X * kd, y1 - Y * kb))]
    coins += [z.transpose(1, 0, 2) for z in coins]
    noir = (im.min(2)[262:5315] < 128).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(noir)
    med = [extrait(im, int(x), int(y) + 262) for x, y, l, h, _ in st[1:] if 204 <= l <= 222 and 266 <= h <= 288]
    med = [z for z in med if z.shape == TAILLE[::-1]]
    return n, corr, g, np.median(np.stack(motifs), 0).astype(np.uint8), np.stack(coins), med, im[int(g.legende[3]) - 11:int(g.legende[4]) + 15]


def bandeaux_de(n):
    cv2.setNumThreads(1)
    im = page_recalee(n)[1]
    return [B.redresser(im, b) for b in B.trouver(im, mesurer(im).interieur)]


def modele_basmala(n=50):
    """Encre de la basmala de la page n, au quart de la taille."""
    im = page_recalee(n)[1]
    b = B.trouver(im, mesurer(im).interieur)[0]
    z = np.where(im[b[3] + 8:b[3] + 330, 300:3300].min(2) < 128, 255, 0).astype(np.uint8)
    y, x = np.nonzero(cv2.morphologyEx(z, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    return cv2.resize(z[y.min():y.max() + 1, x.min():x.max() + 1], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)


def modele_mihrab(n=379, zone=(1290, 2030, 1420, 2215)):
    """Signe de prosternation de la page n, au quart de la taille."""
    im = page_recalee(n)[1]
    x0, y0, x1, y1 = zone
    z = np.where(im[y0:y1, x0:x1].min(2) < 128, 255, 0).astype(np.uint8)
    y, x = np.nonzero(z)
    return cv2.resize(z[y.min():y.max() + 1, x.min():x.max() + 1], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)


def pastilles(legende):
    """[(indice de PALETTE, x, y)] : centre de chaque pastille, dans le repère du modèle de légende."""
    vif = (legende.max(2).astype(int) - legende.min(2) > 60) | ((legende.min(2) > 140) & (legende.max(2) < 200))
    _, _, st, ce = cv2.connectedComponentsWithStats(cv2.erode(vif.astype(np.uint8), np.ones((9, 9), np.uint8)))
    out = []
    for i in range(1, len(st)):
        if st[i, 4] > 3000:
            x, y = ce[i]
            c = np.median(legende[int(y) - 15:int(y) + 15, int(x) - 15:int(x) + 15].reshape(-1, 3), 0).astype(np.uint8)
            nom = "madd_2" if tuple(c)[0] > 245 and tuple(c)[1] > 170 else NOMS[classer(c[None, None])[0, 0]]
            out.append((NOMS.index(nom), x + 0.5, y + 0.5))
    if sorted(o[0] for o in out) != list(range(1, 9)):
        raise ValueError(f"pastilles de la légende mal reconnues : {out}")
    return np.array(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(page, PAGES))
        bandes = [b for r in ex.map(bandeaux_de, PAGES_BANDEAUX) for b in r]
    for n, corr, g, *_ in res:
        print(n, round(corr, 4), {k: np.round(v, 1).tolist() for k, v in vars(g).items()})
    motif = np.median(np.stack([r[3] for r in res]), 0)
    motif = ((motif + motif[:, ::-1]) / 2).astype(np.uint8)          # motif symétrique
    coin = np.median(np.concatenate([r[4] for r in res]), 0).astype(np.uint8)
    med = [z for r in res for z in r[5]]
    g, legende = res[0][2], res[0][6]
    np.savez_compressed(RACINE / "modeles" / "decor_authentique.npz", tuile=motif, coin=coin, medaillon=moyenner(med), legende=legende,
                        reperes_legende=np.array(g.legende), y_legende=int(g.legende[3]) - 11, pastilles=pastilles(legende),
                        basmala=modele_basmala(), mihrab=modele_mihrab(), bandeau=B.nettoyer_modele(np.median(np.stack(bandes), 0).astype(np.uint8)))
    print("médaillons :", len(med), "; bandeaux :", len(bandes))
