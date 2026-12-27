"""Lignes de texte d'une page, prêtes pour la couche invisible, et zones des versets et des mots."""
import gzip
import json
from functools import lru_cache
from pathlib import Path
from couche_texte import couche

FICHIER = Path(__file__).resolve().parents[1] / "modeles" / "texte_pages.json.gz"
ESPACE = 48                         # px
MARGE = 8                           # px : blanc laissé devant un mot
LETTRE_MIN = 16                     # px
TITRES = ("titre", "basmala")


@lru_cache(None)
def pages():
    return {int(n): p for n, p in json.loads(gzip.decompress(FICHIER.read_bytes())).items()}


def composer(elements):
    """[(grappe, droite, gauche)] jointives d'une ligne ; le blanc entre deux mots revient au premier, dont il porte souvent le signe d'arrêt."""
    sortie = [tuple(g) for g in elements[0][4]]
    for e in elements[1:]:
        suivant = [tuple(g) for g in e[4]]
        grappe, droite, gauche = sortie[-1]
        blanc = gauche - suivant[0][1]
        a = suivant[0][1] + (MARGE if blanc >= ESPACE + 2 * MARGE else (blanc - ESPACE) / 2)
        a = min(max(a, suivant[0][2] + LETTRE_MIN), droite - ESPACE - LETTRE_MIN)       # l'espace n'efface aucune des deux lettres qu'elle sépare
        sortie[-1] = grappe, droite, a + ESPACE
        suivant[0] = suivant[0][0], a, suivant[0][2]
        sortie += [(" ", a + ESPACE, a), *suivant]
    return sortie


def texte_pdf(n, ech):
    p = pages()[n]
    return couche([(composer(l["elements"]), l["bas"]) for l in p["lignes"]], p["corps"], ech)


def texte_brut(n):
    """Texte attendu de chaque ligne d'une page."""
    return [" ".join("".join(g for g, *_ in e[4]) for e in l["elements"]) for l in pages()[n]["lignes"]]


def _boite(elements, bas, corps):
    return [round(min(e[4][-1][2] for e in elements), 1), round(bas - corps, 1), round(max(e[4][0][1] for e in elements), 1), round(bas, 1)]


def zones(n):
    """([(sourate, verset, [boîte par ligne])], [(sourate, verset, rang du mot, texte, boîte)]) ; boîte = [x0, y0, x1, y1] en px page, y vers le bas."""
    p, versets, mots = pages()[n], {}, []
    for l in p["lignes"]:
        texte = [e for e in l["elements"] if e[0] not in TITRES]
        for cle in dict.fromkeys((e[1], e[2]) for e in texte):
            versets.setdefault(cle, []).append(_boite([e for e in texte if (e[1], e[2]) == cle], l["bas"], p["corps"]))
        mots += [(e[1], e[2], e[3], "".join(g for g, *_ in e[4]), _boite([e], l["bas"], p["corps"])) for e in texte if e[0] == "mot"]
    return [(*cle, b) for cle, b in versets.items()], mots
