"""Assemble les 604 pages en un seul PDF vectoriel : python assembler.py [fichier.pdf [pages]]

- Le motif du cadre y est rangé dans une police commune (outils/allegement.py) : même dessin, pages affichées cinq fois plus vite.
- Un texte invisible permet de sélectionner et de copier les versets, lettre par lettre (construire_texte.py, outils/couche_texte.py).
- Signets, adresse de chaque verset, et zones des versets et des mots dans un fichier joint (outils/livre_pdf.py)."""
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import produire as P                            # noqa: E402
import reconstruire as R                        # noqa: E402
from livre_pdf import PdfLivre, donnees_des_versets     # noqa: E402
from pdf import ECH, deballer                   # noqa: E402
from texte_page import pages as textes, texte_pdf       # noqa: E402


def refus(n, versions):
    """Raison de ne pas assembler la page n, ou None : seule une page conforme, dans l'état exact où elle a été vérifiée, est admise."""
    flux, bilan = R.fichiers(n)[0], R.SORTIE / f"page{n:03d}.json"
    if not flux.exists() or not bilan.exists():
        return "manquante"
    b = json.loads(bilan.read_text(encoding="utf-8"))
    if not P.conforme(n, b, P.de_page(n, versions)):
        return "non conforme, ou vérifiée par une version précédente du code"
    if b.get("flux") != P.empreinte_flux(n):
        return "modifiée depuis sa vérification"
    if textes().get(n, {}).get("flux") != b["flux"]:
        return "texte à copier manquant, ou placé sur un autre dessin : relancer construire_texte.py"
    return None


def assembler(sortie, pages=range(1, 605)):
    pages, versions = list(pages), P.versions()
    refusees = {n: m for n in pages if (m := refus(n, versions))}
    if refusees:
        raise SystemExit("assemblage refusé :\n" + "\n".join(f"  page {n} : {m}" for n, m in refusees.items()))
    pdf = PdfLivre()
    R.formes_communes(pdf)
    for n in pages:
        contenu, polices = deballer(R.fichiers(n)[0].read_bytes())
        pdf.page_du_livre(contenu, polices, texte_pdf(n, ECH))
    s = json.loads((RACINE / "modeles" / "signets.json").read_text(encoding="utf-8"))
    signets = pdf.signets([{**x, "page": pages.index(x["page"]) + 1} for x in s if x["page"] in pages] or [{"titre": "Page 1", "page": 1}])
    donnees, lieux = donnees_des_versets(pages)
    joint, associe = pdf.joindre("versets.json", donnees, "Texte et zones de chaque verset et de chaque mot")
    noms = b"/Names << " + pdf.adresses(lieux) + b" " + joint + b" >>"
    provisoire = Path(sortie).with_suffix(".tmp")
    taille = pdf.ecrire(provisoire, b" ".join((signets, noms, associe)))
    provisoire.replace(sortie)                  # l'ancien livre n'est remplacé que par un livre complet
    return taille


if __name__ == "__main__":
    f = Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE.parent / "Mushaf-Tajwid-vectoriel.pdf"
    a, b = map(int, sys.argv[2].split("-")) if len(sys.argv) > 2 else (1, 604)
    print(f, round(assembler(f, range(a, b + 1)) / 1e6, 1), "Mo")
