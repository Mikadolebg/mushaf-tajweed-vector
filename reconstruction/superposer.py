"""Superpose chaque page du PDF à l'original, calque sur calque : python superposer.py PROCESSUS [--pdf LIVRE] [N | A-B]...

La page est rendue au procédé de l'éditeur (interprete.py) puis comparée pixel par pixel, en seizièmes d'encre. Rien n'est lissé ni toléré :
chaque pixel est classé, et chaque endroit où l'écart se voit est listé. Écrit sortie/pageNNN.superposition.json."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from comptes import GAMMA                                   # noqa: E402
from geometrie import NUMERO, dans_filet, mesurer           # noqa: E402
from contour_sain import defauts                            # noqa: E402
from interprete import Livre, lettres_posees, rendre_page   # noqa: E402
from priorite import discret                                # noqa: E402
from source_authentique import page_recalee                 # noqa: E402
from trace import polyligne                                 # noqa: E402
from source_pdf import HAUTEUR, LARGEUR                              # noqa: E402

SORTIE = RACINE / "sortie"
VISIBLE = 4.0           # seizièmes : un quart de pixel d'encre
FORT = 9.0              # seizièmes : plus d'un demi-pixel, relevé même isolé
AMAS = 3                # pixels voisins au-delà de VISIBLE
GRAVE = {"lettres": 60.0, "ecritures": 45.0, "decor": 240.0}      # seizièmes : manque ou excès d'encre d'un amas au-delà duquel il faut regarder ; le plus petit signe du texte en compte plus de 300
FILET = 12              # px : au-delà, un écart d'un seul px d'épaisseur suit un filet droit, décalé d'un quart de px ; aucun signe n'a cette forme
QUART = 4.5             # seizièmes : écart moyen d'un tel filet lorsqu'il est lu sur deux rangées
REPLI = 5.0             # radians : un contour de lettre qui tourne autant en 3 px est examiné
FIN, TACHE = .3, .25    # px : rayon d'un pinceau trop gros pour une épine ; px d'encre qu'il doit manquer (ou boucher) pour que le défaut se voie


def ecart(origine, toile):
    """Écart signé par pixel (original - PDF), en seizièmes d'encre : le canal où il est le plus grand. Positif : le PDF a trop d'encre."""
    d = 16 * ((origine.astype(np.float32) / 255) ** GAMMA - toile.lineaire())
    k = np.abs(d).argmax(2)
    return np.take_along_axis(d, k[..., None], 2)[..., 0]


def zones(geo, m, forme):
    """{nom: masque} dans l'image d'origine : lettres (intérieur du cadre), écritures (en-têtes et numéro de page), décor (le reste de la page ; l'image d'origine a des marges en plus)."""
    f = lambda x, y: (int(round((x - .5) * m[0, 0] + m[0, 2] + .5)), int(round((y - .5) * m[1, 1] + m[1, 2] + .5)))
    page, lettres = np.zeros(forme, bool), np.zeros(forme, bool)
    (a, b), (c, d) = f(0, 0), f(LARGEUR, HAUTEUR)
    page[max(b, 0) + 1:d - 1, max(a, 0) + 1:c - 1] = True
    if geo is None:                         # pages enluminées : tout ensemble
        return {"lettres": page}
    (a, b), (c, d) = f(*geo.interieur[:2]), f(*geo.interieur[2:])
    lettres[b + 3:d - 2, a + 3:c - 2] = True
    ecritures = np.zeros(forme, bool)
    for x0, y0, x1, y1 in (dans_filet(geo.cartouche_g), dans_filet(geo.cartouche_d), NUMERO):
        (a, b), (c, d) = f(x0, y0), f(x1, y1)
        ecritures[b:d + 1, a:c + 1] = True
    ecritures &= page & ~lettres
    return {"lettres": lettres, "ecritures": ecritures, "decor": page & ~lettres & ~ecritures}


def classer(d, masque):
    """Répartition des écarts des pixels du masque : identiques, à un seizième près, à deux, au-delà."""
    v = np.abs(d[masque])
    return {"pixels": int(v.size), "identiques": int((v < .75).sum()), "un": int(((v >= .75) & (v < 1.75)).sum()), "deux": int(((v >= 1.75) & (v < 2.75)).sum()),
            "plus": int((v >= 2.75).sum()), "visibles": int((v >= VISIBLE).sum())}


def amas(d, masque):
    """[(x, y, l, h, pixels, pire écart signé)] : groupes de pixels où la différence peut se voir."""
    v = np.where(masque, d, 0)
    nb, lab, st, _ = cv2.connectedComponentsWithStats((np.abs(v) >= VISIBLE).astype(np.uint8), connectivity=8)
    sortie = []
    for i in range(1, nb):
        x, y, l, h, n = (int(q) for q in st[i])
        z = np.where(lab[y:y + h, x:x + l] == i, v[y:y + h, x:x + l], 0)
        pire = float(z.flat[np.abs(z).argmax()])
        if n >= AMAS or abs(pire) >= FORT:
            sortie.append((x, y, l, h, n, round(pire, 1)))
    return sorted(sortie, key=lambda a: -a[4] * abs(a[5]))


def alertes(d, masque, grave):
    """[(x, y, l, h, bilan)] : endroits où il manque de l'encre au PDF (bilan négatif), ou bien où il en a trop, pour plus de `grave` seizièmes.

    Le manque et l'excès sont comptés à part : une lettre déplacée fait les deux."""
    sortie = []
    for signe in (-1, 1):
        v = np.where(masque & (signe * d >= VISIBLE), np.abs(d), 0)
        nb, lab, st, _ = cv2.connectedComponentsWithStats((v > 0).astype(np.uint8), connectivity=8)
        total = np.bincount(lab.ravel(), weights=v.ravel(), minlength=nb)
        sortie += [(*(int(q) for q in st[i, :4]), round(signe * float(total[i]), 1)) for i in range(1, nb)
                   if total[i] >= grave and not (max(st[i, 2:4]) >= FILET and (min(st[i, 2:4]) == 1 or min(st[i, 2:4]) == 2 and total[i] <= QUART * st[i, 4]))]
    return sorted(sortie, key=lambda a: -abs(a[4]))


def _visible(contours, boites, x, y, demi=5, k=16):
    """Aire, en px, de ce qui est trop fin autour de (x, y) : épine que l'ouverture efface, ou fente que la fermeture bouche."""
    x0, y0, cote = x - demi, y - demi, 2 * demi * k
    compte = np.zeros((cote, cote), np.int32)
    for i in np.flatnonzero((boites[:, 0] < x + demi) & (boites[:, 2] > x0) & (boites[:, 1] < y + demi) & (boites[:, 3] > y0)):
        p = np.vstack([polyligne(contours[i], 24)]) - (x0, y0)
        m = np.zeros((cote, cote), np.uint8)
        cv2.fillPoly(m, [np.round((p * k - .5) * 16).astype(np.int32)], 1, shift=4)
        compte += m.astype(np.int32) * (1 if np.dot(p[:, 0], np.roll(p[:, 1], -1)) > np.dot(p[:, 1], np.roll(p[:, 0], -1)) else -1)
    m, r = (compte != 0).astype(np.uint8), int(FIN * k)
    pinceau, pire = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2), 0.0
    for d in (m & ~cv2.morphologyEx(m, cv2.MORPH_OPEN, pinceau), cv2.morphologyEx(m, cv2.MORPH_CLOSE, pinceau) & ~m):
        nb, _, st, c = cv2.connectedComponentsWithStats(d, connectivity=8)
        pire = max([pire, *(st[i, 4] / k / k for i in range(1, nb) if np.hypot(*(c[i] / k - demi)) < 3)])
    return pire


def contours_malsains(livre, rang, recalage, masque):
    """[(x, y, l, h, genre, aire visible)] : épines, replis et contacts des lettres du texte telles que le fichier les contient, en px d'origine.

    `masque` : zone du texte ; la petite écriture des cartouches, aux traits d'un pixel, tourne vite partout."""
    sortie = []
    contours = lettres_posees(livre, rang, recalage)
    boites = np.array([(*c.reshape(-1, 2).min(0), *c.reshape(-1, 2).max(0)) for c in contours]).reshape(-1, 4)
    for courbes in contours:
        for genre, x, y, v in defauts(courbes):
            if masque[int(y), int(x)] and (genre == "contact" or v >= REPLI) and (aire := _visible(contours, boites, x, y)) >= TACHE:
                sortie.append((int(x) - 4, int(y) - 4, 8, 8, genre, round(aire, 2)))
    return sortie


def superposer(n, pdf=None):
    livre = Livre(pdf or SORTIE / f"page{n:03d}.pdf")
    native, page, m, _ = page_recalee(n)
    toile = rendre_page(livre, n - 1 if pdf else 0, m, native.shape[:2], HAUTEUR)
    d = ecart(native, toile)
    z = zones(mesurer(page) if n > 2 else None, m, d.shape)
    encre = np.abs(d) + 16 * (1 - (native.min(2) / 255.) ** GAMMA) > .75              # le blanc sur blanc ne compte pas
    res = {"page": n, **{nom: classer(d, q & encre) for nom, q in z.items()}, "amas": {nom: amas(d, q) for nom, q in z.items()}}
    res["alertes"] = [a for nom, q in z.items() for a in alertes(d, q, GRAVE[nom])]
    res["contours"] = contours_malsains(livre, n - 1 if pdf else 0, m, z["lettres"])
    return res, d


def _une(n, pdf):
    res, _ = superposer(n, pdf)
    (SORTIE / f"page{n:03d}.superposition.json").write_text(json.dumps(res), encoding="utf-8")
    return n, res


def pages(args):
    for a in args:
        d, _, f = a.partition("-")
        yield from range(int(d), int(f or d) + 1)


if __name__ == "__main__":
    args = sys.argv[1:]
    livre = args.pop(args.index("--pdf") + 1) if "--pdf" in args else None
    liste = list(pages([a for a in args[1:] if a != "--pdf"]))
    with ProcessPoolExecutor(int(args[0]), initializer=discret) as ex:
        for i, f in enumerate(as_completed([ex.submit(_une, n, livre) for n in liste]), 1):
            n, r = f.result()
            v = r["lettres"]
            print(f"[{i}/{len(liste)}] p{n} lettres : {100 * v['identiques'] / v['pixels']:.2f} % identiques, {100 * (v['identiques'] + v['un']) / v['pixels']:.2f} % à 1/16 près, "
                  f"{v['visibles']} visibles, amas {len(r['amas']['lettres'])}" + (f" | décor : {len(r['amas']['decor'])} amas" if "decor" in r else "")
                  + f" | alertes {len(r['alertes'])}, contours {len(r['contours'])}", flush=True)
