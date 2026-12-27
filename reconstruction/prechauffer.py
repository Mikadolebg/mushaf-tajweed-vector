"""Calcule et garde les courbes exactes des lettres et des ornements noirs, sans rien dessiner : python prechauffer.py PROCESSUS [N | A-B]...

C'est la part longue de la fabrication ; produire.py la reprend ensuite telle quelle."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import reconstruire as R                # noqa: E402
from priorite import ceder, discret     # noqa: E402
from serveur_gpu import Serveur         # noqa: E402
from superposer import pages            # noqa: E402


def une(n):
    t, p, modele = time.time(), R.preparer(n), dict(np.load(R.MODELES))
    lettres, _ = R.lettres_tracees(p)
    accord = R.affiner_lettres(p, lettres, cadres=p.cadres)[2]
    noirs, blancs = R.chemins_unis(p, modele)[1:3]
    R.affiner_decor(p, noirs, blancs)
    return n, accord, time.time() - t


if __name__ == "__main__":
    liste = [n for n in pages(sys.argv[2:]) if n > 2]
    ceder()
    with Serveur() as serveur, ProcessPoolExecutor(int(sys.argv[1]), initializer=discret) as ex:
        for i, f in enumerate(as_completed([ex.submit(une, n) for n in liste]), 1):
            try:
                n, a, s = f.result()
            except Exception as e:      # noqa: BLE001  la page sera reprise, et son erreur dite, par produire.py
                print(f"[{i}/{len(liste)}] ECHEC {type(e).__name__} : {e}", flush=True)
                continue
            e = a["ecarts"]
            print(f"[{i}/{len(liste)}] p{n} {s:.0f} s : {100 * e[0] / a['pixels']:.2f} % identiques, {100 * (e[0] + e[1]) / a['pixels']:.2f} % à 1/16 près | GPU : {serveur.pages / max(1, serveur.lots):.1f} demandes à la fois", flush=True)
