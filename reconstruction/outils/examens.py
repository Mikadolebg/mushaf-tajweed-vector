"""Alertes examinées à l'oeil et expliquées : modeles/examens.json

{page: [{"rubrique", "boite": [x0, y0, x1, y1], "type" (écarts), "flux", "motif"}]}
Une entrée ne vaut que pour sa rubrique, son type, sa zone et le dessin alors examiné, désigné par l'empreinte de son flux : une page dont le dessin change
est à réexaminer. La rubrique "basmala" recense les basmalas que le contrôle n'a pas reconnues (bilan.py)."""
import json
from pathlib import Path

FICHIER = Path(__file__).resolve().parents[1] / "modeles" / "examens.json"
TOLERANCE = 3           # px
SANS_PLACE = ("decomptes", "medaillons_non_retrouves", "mots_mal_reconnus")     # alertes non localisées : comparées à l'identique


def boite(rubrique, a):
    """(x0, y0, x1, y1) de l'alerte, ou None si elle n'est pas localisée."""
    if rubrique in ("superposition", "contours"):
        return a[0], a[1], a[0] + a[2], a[1] + a[3]
    if rubrique == "ecarts":
        return (a[2], a[3], a[2] + a[4], a[3] + a[5]) if len(a) > 5 else None
    if rubrique in ("attendus_mais_absents", "poses_sur_l_encre_d_un_autre"):
        return tuple(a[3])
    if rubrique == "presents_mais_inattendus":
        x, y, l, h = a[2]
        return x, y, x + l, y + h
    return None


def registre():
    """{page: [examens]}, pages en texte."""
    return json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}


def _expliquee(rubrique, alerte, examens, flux):
    b = boite(rubrique, alerte)
    for e in examens:
        if e["rubrique"] != rubrique or e["flux"] != flux:
            continue
        if b is None:
            if rubrique in SANS_PLACE and e.get("alerte") == json.loads(json.dumps(alerte)):
                return True
            continue
        if rubrique == "ecarts" and e.get("type") != alerte[1]:
            continue
        x0, y0, x1, y1 = e["boite"]
        if x0 - TOLERANCE <= b[0] and y0 - TOLERANCE <= b[1] and b[2] <= x1 + TOLERANCE and b[3] <= y1 + TOLERANCE:
            return True
    return False


def restantes(numero, bilan):
    """{rubrique: alertes} de la page qu'aucun examen n'explique."""
    examens, flux = registre().get(str(numero), []), bilan.get("flux")
    vue = bilan.get("superposition", {})
    alertes = {**bilan.get("anomalies", {}), "ecarts": bilan.get("ecarts", []), "superposition": vue.get("alertes", []), "contours": vue.get("contours", [])}
    reste = {r: [a for a in L if not _expliquee(r, a, examens, flux)] for r, L in alertes.items()}
    return {r: L for r, L in reste.items() if L}
