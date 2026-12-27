"""Relève les signes distincts que l'image de l'éditeur ne sépare que d'un filet clair -> modeles/separations.json

python construire_separations.py PROCESSUS [N | A-B]...

La police QPC V1, posée sur la page par le contrôle, dit quels signes sont distincts ; l'original dit s'il y a un filet entre eux et où il passe.
{page: {"paires": [[ax, ay, bx, by]], "touchent": [...], "doutes": [...]}} : un point au coeur de chaque signe, en px page.
« touchent » : réunis aussi à l'impression, laissés tels quels ; « doutes » : la police y est mal posée, rien n'est coupé.
Toutes les coupes et tous les doutes ont été regardés à l'oeil, et 44 doutes acceptés : une page déjà relevée n'est donc pas refaite (l'ôter du fichier pour la refaire)."""
import gzip
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import reconstruire as R                    # noqa: E402
import soudures as U                        # noqa: E402
from priorite import discret                # noqa: E402

FICHIER = RACINE / "modeles" / "separations.json"
POSE_MIN = 0.35         # part d'un signe de la police qui doit tomber sur l'encre
FORME_MIN = 0.45        # recouvrement minimal de chaque moitié avec son signe


def _masque(contours):
    q = np.vstack(contours)
    o = np.floor(q.min(0)).astype(int) - 1
    l, h = np.ceil(q.max(0)).astype(int) - o + 2
    m = np.zeros((h, l), np.uint8)
    cv2.fillPoly(m, [np.round((c - o - 0.5) * 16).astype(np.int32) for c in contours], 1, shift=4)
    return m > 0, o


def _coeur(m, o, f):
    """Pixel d'encre le plus au milieu du signe."""
    z = f[o[1]:o[1] + m.shape[0], o[0]:o[0] + m.shape[1]]
    v = np.where(m, np.minimum(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3), 3) / 3 + z, 0)
    y, x = np.unravel_index(int(v.argmax()), v.shape)
    return int(x + o[0]), int(y + o[1])


def _ressemblent(c, p, q, ma, mb):
    """Vrai si, une fois séparées, les deux taches ont la forme et la place des deux signes."""
    lab = cv2.connectedComponents((c > 0.5).astype(np.uint8), connectivity=4)[1]
    if lab[p[1], p[0]] == lab[q[1], q[0]]:
        return False
    for (x, y), (m, o) in ((p, ma), (q, mb)):
        a, b = max(0, o[1] - 25), max(0, o[0] - 25)
        z = lab[a:o[1] + m.shape[0] + 25, b:o[0] + m.shape[1] + 25] == lab[y, x]
        g = np.zeros(z.shape, bool)
        g[o[1] - a:o[1] - a + m.shape[0], o[0] - b:o[0] - b + m.shape[1]] = m
        g = cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0          # la police est posée amincie
        if (z & g).sum() < FORME_MIN * (z | g).sum():
            return False
    return True


def relever(n):
    p = R.preparer(n)
    f = R.champ_lettres(p)
    lab = cv2.connectedComponents((f > 0.5).astype(np.uint8), connectivity=4)[1]
    police = pickle.loads(gzip.decompress((R.SORTIE / f"page{n:03d}.police").read_bytes()))
    taches = {}
    for _, _, _, contours in police:
        m, o = _masque(contours)
        if min(o) < 0 or o[0] + m.shape[1] > f.shape[1] or o[1] + m.shape[0] > f.shape[0]:
            continue
        v = lab[o[1]:o[1] + m.shape[0], o[0]:o[0] + m.shape[1]][m]
        v = v[v > 0]
        if len(v) >= POSE_MIN * m.sum():
            taches.setdefault(int(np.bincount(v).argmax()), []).append((m, o))
    r = {"paires": [], "touchent": [], "doutes": []}
    for t, signes in taches.items():
        for i in range(len(signes)):
            for j in range(i):
                a, b = (_coeur(*signes[k], f) for k in (i, j))
                proches = all(signes[i][1][k] - 6 <= signes[j][1][k] + signes[j][0].shape[1 - k] and signes[j][1][k] - 6 <= signes[i][1][k] + signes[i][0].shape[1 - k] for k in (0, 1))
                if a == b or not proches or lab[a[1], a[0]] != t or lab[b[1], b[0]] != t:
                    continue
                c, soudes = U.separer(f, [(a, b)])
                rubrique = "touchent" if soudes else "paires" if _ressemblent(c, a, b, signes[i], signes[j]) else "doutes"
                r[rubrique].append([*a, *b])
    return n, r


def pages(args):
    for a in args:
        d, _, e = a.partition("-")
        yield from range(int(d), int(e or d) + 1)


if __name__ == "__main__":
    sortie = json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=discret) as ex:
        for i, (n, r) in enumerate(ex.map(relever, [n for n in pages(sys.argv[2:]) if str(n) not in sortie]), 1):
            sortie[str(n)] = r
            if i % 50 == 0:
                print(i, "pages", flush=True)
    FICHIER.write_text(json.dumps(dict(sorted(sortie.items(), key=lambda q: int(q[0]))), separators=(",", ":")), encoding="utf-8")
    print({k: sum(len(r[k]) for r in sortie.values()) for k in ("paires", "touchent", "doutes")}, "sur", len(sortie), "pages")
