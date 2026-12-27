"""Contrôle du livre entier d'après les bilans de page : nombres de versets, bandeaux, basmalas, prosternations, signets."""
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
SORTIE = RACINE / "sortie"
sys.path.insert(0, str(RACINE / "outils"))
import examens                          # noqa: E402

# nombres du mushaf (décompte de Koufa) : 6236 versets, 114 sourates, 113 basmalas d'ouverture dont celle d'al-Fâtiha comptée verset, 15 prosternations
VERSETS, SOURATES, PROSTERNATIONS = 6236, 114, 15
BAS_DE_PAGE = 5250      # px
NOTES = {26, 64, 77, 92, 251, 268, 344}


def vus(n, b, rubrique):
    """Éléments que le programme n'a pas reconnus à cause de leur taille, relus à l'oeil sur le dessin actuel."""
    return len({tuple(e["boite"]) for e in examens.registre().get(str(n), []) if e["rubrique"] == rubrique and e["flux"] == b["flux"]})


def basmalas(n, b):
    return len(b["police"]["basmalas"]) or vus(n, b, "basmala")


def bandeaux_deplaces(b, signets):
    """[(sourate, page du signet, page du bandeau)] mal placés : le bandeau est sur la page du signet, ou tout en bas de la précédente."""
    places = sorted((n, y1) for n, x in b.items() for _, _, _, y1 in x["dessin"]["bandeaux"])
    return [(i, s["page"], n) for i, (s, (n, y1)) in enumerate(zip(signets, places), 1)
            if s["page"] != n and not (s["page"] == n + 1 and y1 > BAS_DE_PAGE)]


def bilans():
    return {n: json.loads((SORTIE / f"page{n:03d}.json").read_text(encoding="utf-8")) for n in range(1, 605)}


def controles(b):
    """[(intitulé, trouvé, attendu)]"""
    texte = {n: x for n, x in b.items() if n > 2}
    signets = json.loads((RACINE / "modeles" / "signets.json").read_text(encoding="utf-8"))
    return [
        ("pages conformes", sum(x["conforme"] for x in b.values()), 604),
        ("médaillons de fin de verset", sum(x["dessin"]["medaillons"] + vus(n, x, "medaillon") for n, x in b.items()), VERSETS),
        ("bandeaux de sourate", sum(len(x["dessin"]["bandeaux"]) for x in b.values()), SOURATES),
        ("bandeaux mal placés, d'après les signets", bandeaux_deplaces(b, signets), []),
        ("basmalas, pages 3 à 604", sum(basmalas(n, x) for n, x in texte.items()), SOURATES - 3),      # sans al-Fâtiha, al-Baqara (pages 1-2) ni at-Tawba
        ("signes de prosternation", sum(len(x["police"]["mihrabs"]) for x in texte.values()), PROSTERNATIONS),
        ("notes de marge", {n for n, x in texte.items() if x["dessin"]["notes_de_marge"]}, NOTES),
        ("signets", len(signets), SOURATES),
    ]


if __name__ == "__main__":
    b = bilans()
    ecarts = 0
    for titre, trouve, attendu in controles(b):
        juste = trouve == attendu
        ecarts += not juste
        print("OK " if juste else "NON", titre, trouve, "" if juste else f"(attendu {attendu})")
    sys.exit(1 if ecarts else 0)
