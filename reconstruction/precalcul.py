"""Prépare le cache : image native et recalage des pages authentiques."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from priorite import discret                   # noqa: E402
from source_authentique import CACHE, page_recalee     # noqa: E402


def un(n):
    f = CACHE / f"m{n:03d}.json"
    if f.exists():
        return n, round(json.loads(f.read_text())["corr"], 4)
    try:
        return n, round(page_recalee(n)[3], 4)
    except Exception as e:      # noqa: BLE001  consigné : aucune page ne doit disparaître en silence
        return n, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    a, b, p = map(int, sys.argv[1:4])
    with ProcessPoolExecutor(p, initializer=discret) as ex:
        r = dict(ex.map(un, range(a, b + 1)))
    (RACINE / "modeles" / "recalages.json").write_text(json.dumps(r, indent=0), encoding="utf-8")
    bons = [v for v in r.values() if isinstance(v, float)]
    print(len(bons), "recalées ; min", min(bons), "; échecs :", {k: v for k, v in r.items() if not isinstance(v, float)})
