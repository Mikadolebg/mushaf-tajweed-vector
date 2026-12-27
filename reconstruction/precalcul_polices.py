"""Mots de chaque page, extraits une fois pour toutes des polices V1 -> cache-polices/pNNN.pkl"""
import hashlib
import json
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from glyphes import charger_mots, mots_de_page      # noqa: E402

CACHE = RACINE / "cache-polices"
REMPLISSAGE = (142, 226, 842, 1588)     # rectangle vide des codes inutilisés


def _empreinte(m):
    p = np.vstack([c.pts for g in m.morceaux for c in g])
    p = np.round((p - p.min(0)) / 8).astype(np.int32)
    return hashlib.md5(p.tobytes()).hexdigest()[:10]


def page(n):
    cmap, _ = charger_mots(n)
    codes = [c for c in range(0xFB51, 0xFD00) if c in cmap]
    mots = []
    for i in range(0, len(codes), 40):      # la suite de la police (lettres isolées) n'est pas le texte de la page
        lot = mots_de_page(n, codes[i:i + 40])
        vide = [not m.morceaux or tuple(round(v) for v in m.boite) == REMPLISSAGE for m in lot]
        if True in vide:
            mots += lot[:vide.index(True)]
            break
        mots += lot
    (CACHE / f"p{n:03d}.pkl").write_bytes(pickle.dumps(mots, 4))
    return n, [(_empreinte(m), m.avance, [round(float(v)) for v in m.boite], len(m.morceaux)) for m in mots]


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        r = dict(ex.map(page, range(1, 605), chunksize=4))
    (RACINE / "modeles" / "polices.json").write_text(json.dumps(r), encoding="utf-8")
    c = Counter(e for v in r.values() for e, *_ in v)
    print("glyphes", sum(map(len, r.values())), "par page min/max", min(map(len, r.values())), max(map(len, r.values())))
    vus = {e: (n, i, a, b, k) for n, v in r.items() for i, (e, a, b, k) in enumerate(v)}
    for e, k in c.most_common(12):
        print(k, e, vus[e])
