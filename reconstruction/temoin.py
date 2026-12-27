"""Second témoin : la page reconstruite contre le PDF de l'utilisateur, copie distincte de la même édition.

Les formes y sont altérées par l'agrandissement ; on ne compare donc que la présence des signes, à 4 px près, et leur couleur dominante.
python temoin.py PROCESSUS [N | A-B]..."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from canaux import maxi, mini                   # noqa: E402
from couleurs import NOMS                       # noqa: E402
from geometrie import mesurer                   # noqa: E402
from priorite import discret                    # noqa: E402
from source_authentique import page_recalee     # noqa: E402
from source_pdf import SourcePdf                # noqa: E402
from verifier import rendre                     # noqa: E402

SORTIE = RACINE / "sortie"
AIRE = 70               # px
# teintes de l'image agrandie (relevées sur six pages), dans l'ordre de couleurs.NOMS
TEINTES = np.array([(0, 0, 0), (158, 158, 159), (2, 102, 156), (8, 175, 245), (2, 164, 71), (190, 7, 101), (246, 3, 122), (251, 112, 9), (230, 140, 28)], np.float32)
PROCHES = {frozenset(p) for p in (("madd_246", "madd_2"), ("madd_6", "madd_4_5"), ("noir", "gris"), ("tafkhim", "qalqala"))}


def _blocs(m):
    nb, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in st[i]) for i in range(1, nb) if st[i, 4] >= AIRE and min(st[i, 2], st[i, 3]) > 3]


def comparer(n):
    o, r = SourcePdf().page(n), rendre(SORTIE / f"page{n:03d}.pdf")
    if n > 2:
        g = mesurer(page_recalee(n)[1]).interieur
    else:
        b = json.loads((SORTIE / f"page{n:03d}.json").read_text(encoding="utf-8"))["dessin"]["interieur"]
        g = (b[0] + 4, b[1] + 4, b[2] - 4, b[3] - 4)
    x0, y0, x1, y1 = int(g[0]) + 12, int(g[1]) + 8, int(g[2]) - 12, int(g[3]) - 6
    a, b = o[y0:y1, x0:x1], r[y0:y1, x0:x1]
    ea, eb = mini(a) < 200, mini(b) < 215
    k = np.ones((9, 9), np.uint8)
    absents = _blocs(ea & ~(cv2.dilate(eb.astype(np.uint8), k) > 0))
    ajoutes = _blocs(eb & ~(cv2.dilate(ea.astype(np.uint8), k) > 0))
    # couleur dominante de chaque plage unie du rendu
    faux = []
    from couleurs import PALETTE
    for i, (nom, rvb) in enumerate(PALETTE.items()):
        plage = cv2.inRange(b, np.clip(np.array(rvb) - 3, 0, 255), np.clip(np.array(rvb) + 3, 0, 255))
        nb, lab, st, _ = cv2.connectedComponentsWithStats((plage > 0).astype(np.uint8), connectivity=4)
        for j in range(1, nb):
            x, y, l, h, s = (int(v) for v in st[j])
            if s < 150:
                continue
            m = lab[y:y + h, x:x + l] == j
            prof = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
            px = a[y:y + h, x:x + l][prof >= max(1.5, 0.5 * float(prof.max()))].astype(np.float32)
            if len(px) < 8:
                continue
            v = NOMS[int(((np.median(px, 0) - TEINTES) ** 2).sum(1).argmin())]
            q = np.median(px, 0)
            if nom in ("gris", "noir") and q.max() - q.min() < 45:      # gris sali par l'agrandissement : neutre, donc concordant
                continue
            if v != nom and frozenset((v, nom)) not in PROCHES:
                faux.append((x + x0, y + y0, l, h, s, nom, v))
    d = lambda L: [(x + x0, y + y0, l, h, s) for x, y, l, h, s in L]
    return {"absents": d(absents), "ajoutes": d(ajoutes), "couleurs": faux}


def un(n):
    try:
        return n, comparer(n)
    except Exception as e:      # noqa: BLE001  consigné
        return n, {"echec": f"{type(e).__name__}: {e}"}


def pages(args):
    for a in args:
        d, _, f = a.partition("-")
        yield from range(int(d), int(f or d) + 1)


if __name__ == "__main__":
    f = SORTIE / "temoin.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=discret) as ex:
        for q in as_completed([ex.submit(un, n) for n in pages(sys.argv[2:])]):
            n, r = q.result()
            res[str(n)] = r
            if any(r.values()):
                print(n, {k: v[:6] if isinstance(v, list) else v for k, v in r.items() if v}, flush=True)
    f.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(sum(not any(r.values()) for r in res.values()), "pages sans écart sur", len(res))
