"""Noms des 114 sourates, tracés depuis leurs grands bandeaux -> modeles/noms.json ; les cartouches du haut des pages en portent la copie réduite.

python construire_noms.py PROCESSUS"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import bandeaux as B                                    # noqa: E402
import reconstruire as R                                # noqa: E402
import reconstruire_ouverture as O                      # noqa: E402
from pdf import ops_cubiques                            # noqa: E402
from priorite import discret                            # noqa: E402
from source_authentique import SourceAuthentique, appliquer, page_recalee       # noqa: E402
from source_pdf import SourcePdf                        # noqa: E402
from trace import tracer                                # noqa: E402

FICHIER = RACINE / "modeles" / "noms.json"


def page_image(n):
    if n not in (1, 2):
        return page_recalee(n)[1]
    native = SourceAuthentique().brute(n)
    return appliquer(native, O.recaler(native, SourcePdf().page(n))[0])


def nom(tache):
    """[[["M", [x, y]], ["C", ...], ...], ...] : contours du nom, dans le repère du bandeau modèle."""
    rang, page, boite = tache
    champ, _ = B.textes(page_image(page), boite, dict(np.load(R.MODELES))["bandeau"])
    contours = tracer(champ, aire_min=8.0, tol=0.4, lissage=2.2, pas_coin=3.5, tension=7.0)
    return rang, [[[e[0], *[[round(float(v), 1) for v in p] for p in e[1:]]] for e in ops_cubiques(c)] for c in contours]


if __name__ == "__main__":
    bandeaux = []
    for n in range(1, 605):
        b = json.loads((R.SORTIE / f"page{n:03d}.json").read_text(encoding="utf-8"))
        bandeaux += [(n, x) for x in sorted(b["dessin"]["bandeaux"], key=lambda x: x[1])]
    if len(bandeaux) != 114:
        raise SystemExit(f"{len(bandeaux)} bandeaux au lieu de 114")
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=discret) as ex:
        noms = dict(ex.map(nom, [(i, n, x) for i, (n, x) in enumerate(bandeaux, 1)]))
    FICHIER.write_text(json.dumps({"bandeaux": [n for n, _ in bandeaux], "noms": [noms[i] for i in range(1, 115)]}, separators=(",", ":")), encoding="utf-8")
    print(len(noms), "noms,", sum(map(len, noms.values())), "contours")
