"""Superpose les 604 pages du livre assemblé à l'original : python superposer_livre.py PROCESSUS [fichier.pdf]

Lettres, écritures, contours et alertes doivent être exactement ceux de la page contrôlée seule. Le décor, dont l'assemblage range le motif
dans une police, peut changer d'un arrondi : il est comparé au total. Le texte invisible de chaque page doit l'être vraiment. Écrit sortie/superposition_livre.json."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import interprete                       # noqa: E402
import reconstruire_ouverture as O      # noqa: E402
import superposer                       # noqa: E402
from livre_assemble import LivreAssemble    # noqa: E402
from priorite import discret            # noqa: E402

interprete.Livre = superposer.Livre = LivreAssemble         # le livre range ses polices et ses flux autrement qu'une page seule
LIVRE = RACINE.parent / "Mushaf-Tajwid-vectoriel.pdf"
SORTIE = RACINE / "sortie"
PAGES = range(1, 605)
PAGES_OUVERTURE = (1, 2)
STRICTES = ("lettres", "ecritures")
ARRONDI = .001          # part des pixels du décor qui peut changer de classe


def ecarts(livre, seule):
    """Ce qui distingue la page du livre de la page contrôlée seule."""
    zones = [z for z in STRICTES if z in seule]
    sortie = [z for z in zones if livre[z] != seule[z] or livre["amas"][z] != seule["amas"][z]]
    sortie += [k for k in ("alertes", "contours") if livre[k] != seule[k]]
    a, b = livre["decor"], seule["decor"]
    if any(abs(a[k] - b[k]) > ARRONDI * b["pixels"] for k in b):
        sortie.append("decor")
    return sortie


def _une(n, fichier):
    r = O.superposer(n, fichier) if n in PAGES_OUVERTURE else superposer.superposer(n, fichier)[0]
    r = json.loads(json.dumps(r, default=lambda x: x.item()))
    return n, r, ecarts(r, json.loads((SORTIE / f"page{n:03d}.json").read_text(encoding="utf-8"))["superposition"])


if __name__ == "__main__":
    fichier = Path(sys.argv[2]) if len(sys.argv) > 2 else LIVRE
    vues, differentes = {}, {}
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=discret) as ex:
        for i, f in enumerate(as_completed([ex.submit(_une, n, fichier) for n in PAGES]), 1):
            n, vues[n], e = f.result()
            if e:
                differentes[n] = e
                print(f"p{n} : {', '.join(e)}", flush=True)
            if i % 50 == 0:
                print(f"{i} pages superposées", flush=True)
    (SORTIE / "superposition_livre.json").write_text(json.dumps(vues), encoding="utf-8")
    print(f"{len(vues)} pages superposées ; différentes de la page contrôlée : {differentes or 'aucune'}")
    sys.exit(bool(differentes))
