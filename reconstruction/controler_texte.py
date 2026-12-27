"""Relit le texte du livre avec les lecteurs eux-mêmes et le compare au Coran : python controler_texte.py PROCESSUS [fichier.pdf [pages]]

- PDFium (Chrome, Edge, Android), par Qt : chaque ligne doit être exacte, au caractère près, et des lettres tirées au sort répondre là où elles sont dessinées.
- Xpdf (ancêtre de Poppler, lecteur courant sous Linux), s'il est installé : même texte, au sens d'Unicode (deux signes d'une même lettre peuvent y être échangés).
- Le texte attendu lui-même est comparé mot à mot aux versets de Tanzil, et la basmala de chaque sourate à la sienne.
- Le fichier joint et l'adresse de chaque verset sont relus dans le PDF."""
import json
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import texte_coran as T                         # noqa: E402
import texte_page as X                          # noqa: E402
from priorite import discret                    # noqa: E402

LIVRE = RACINE.parent / "Mushaf-Tajwid-vectoriel.pdf"
LIVRE_ENTIER = range(1, 605)
SENS = re.compile("[\u200b\u200e\u200f\u202a-\u202e\f]")    # marques de sens que Xpdf ajoute
SONDAGES, LARGE = 8, 30     # lettres touchées par page ; px : largeur au-delà de laquelle on peut viser une lettre


def canonique(t):
    return unicodedata.normalize("NFC", t)


def sans_numeros(t):
    """Mots d'une ligne ; Xpdf range les parenthèses des numéros à sa façon."""
    return canonique(" ".join(re.sub("[\ufd3e\ufd3f\u0660-\u0669]", " ", t).split()))


def pdfium(fichier, pages):
    """{page: (texte, [(rang de ligne, milieu voulu, ce qui répond)] mal placées)}"""
    from PySide6.QtCore import QCoreApplication, QPointF
    from PySide6.QtPdf import QPdfDocument
    application = QCoreApplication.instance() or QCoreApplication([])      # noqa: F841 : Qt l'exige
    d, sortie = QPdfDocument(), {}
    d.load(str(fichier))
    for rang, n in pages:
        texte = d.getAllText(rang).text().replace("\u200b", "").split("\r\n")
        egarees, p = [], X.pages()[n]
        paires = [(k, l["bas"] - p["corps"] / 2, a, b) for k, l in enumerate(p["lignes"]) for q in [X.composer(l["elements"])] for a, b in zip(q, q[1:])
                  if min(a[1] - a[2], b[1] - b[2]) > LARGE and " " not in (a[0], b[0]) and not (a[0].isdigit() or b[0].isdigit())]
        for k, y, a, b in random.Random(n).sample(paires, min(SONDAGES, len(paires))):
            xa, xb = (g[1] - .3 * (g[1] - g[2]) for g in (a, b))            # la part droite d'une lettre répond pour elle-même
            vu = d.getSelection(rang, QPointF(xa, y), QPointF(xb, y)).text()
            if vu not in (a[0], a[0] + b[0][0]):
                egarees.append((k, a[0] + b[0], vu))
        sortie[n] = [t for t in texte if t], egarees
    return sortie


def xpdf(fichier, rang):
    brut = subprocess.run(["pdftotext", "-f", str(rang + 1), "-l", str(rang + 1), "-enc", "UTF-8", str(fichier), "-"], capture_output=True, check=True).stdout.decode("utf-8")
    return [t.strip() for t in SENS.sub(lambda m: "\n" if m[0] == "\u202b" else "", brut).split("\n") if t.strip()]


def _lot(args):
    fichier, pages, avec_xpdf = args
    lus, sortie = pdfium(fichier, pages), []
    for rang, n in pages:
        attendu, (texte, egarees) = X.texte_brut(n), lus[n]
        fautes = [] if texte == attendu else [("PDFium", [(a, b) for a, b in zip(attendu, texte) if a != b][:2], len(attendu), len(texte))]
        if avec_xpdf:
            autre = sorted(sans_numeros(t) for t in xpdf(fichier, rang))
            if autre != sorted(map(sans_numeros, attendu)):
                fautes.append(("Xpdf", [a for a in attendu if sans_numeros(a) not in autre][:2]))
        sortie.append((n, fautes, egarees))
    return sortie


def contre_tanzil(pages):
    """(versets et basmalas comparés, ceux qui ne sont pas exactement ceux de Tanzil) ; un verset à cheval sur une page absente n'est pas comparé."""
    poses, ouvertures, pages = {}, {}, list(pages)
    for n in pages:
        for l in X.pages()[n]["lignes"]:
            for genre, s, v, r, lettres in l["elements"]:
                if genre != "numero":
                    (ouvertures if genre == "basmala" else poses).setdefault((s, v), []).append((r, "".join(g for g, *_ in lettres)))
    bords = {max(poses), min(poses)} if pages != list(LIVRE_ENTIER) else set()
    attendus = {c: [m for m, _ in mots] for c, mots in T.versets().items() if c in poses and c not in bords or pages == list(LIVRE_ENTIER)}
    attendus.update({(s, 0): [m for m, _ in T.basmala(s)] for s in range(2, 115) if s not in T.BASMALA_LUE and ((s, 0) in ouvertures or pages == list(LIVRE_ENTIER))})
    poses.update(ouvertures)
    return len(attendus), [c for c, mots in attendus.items() if poses.get(c) != list(enumerate(mots, 1))]


def relire_fichier(fichier, pages):
    """Fautes du fichier lui-même : nombre de pages, adresses des versets, fichier joint."""
    from livre_assemble import LivreAssemble
    from livre_pdf import donnees_des_versets
    livre, pages = LivreAssemble(fichier), list(pages)
    attendu, lieux = donnees_des_versets(pages)
    objets = {n: livre.pdf.objet(n) for n in (*livre.pdf._pos, *livre.pdf._compresses)}
    adresses = {m[1].decode(): int(m[2]) for o in objets.values() if b"/Names [" in o for m in re.finditer(rb"\((\d+:\d+)\) \[(\d+) 0 R /XYZ", o)}
    joints = [n for n, o in objets.items() if o.startswith(b"\n<< /Type /EmbeddedFile") or b"<< /Type /EmbeddedFile" in o[:40]]
    fautes = [] if len(livre.pages) == len(pages) else [f"{len(livre.pages)} pages au lieu de {len(pages)}"]
    if adresses != {f"{s}:{v}": livre.pages[l[0][0]] for (s, v), l in lieux.items()}:
        fautes.append(f"{len(adresses)} adresses de versets pour {len(lieux)} versets, ou mauvaise page")
    if len(joints) != 1 or livre._flux(joints[0]) != attendu:
        fautes.append("versets.json absent ou différent de ce qui est attendu")
    return fautes, len(adresses), len(json.loads(attendu)["versets"])


if __name__ == "__main__":
    fichier = Path(sys.argv[2]) if len(sys.argv) > 2 else LIVRE
    a, b = map(int, sys.argv[3].split("-")) if len(sys.argv) > 3 else (1, 604)
    pages, avec = list(enumerate(range(a, b + 1))), bool(shutil.which("pdftotext"))
    fautes_fichier, adresses, joints = relire_fichier(fichier, range(a, b + 1))
    lots = [(fichier, pages[i:i + 8], avec) for i in range(0, len(pages), 8)]
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=discret) as ex:
        vues = [r for l in ex.map(_lot, lots) for r in l]
    for n, fautes, egarees in vues:
        for f in fautes:
            print(f"p{n} :", *f)
        if egarees:
            print(f"p{n} : {len(egarees)} lettres répondent ailleurs", egarees[:3])
    compares, faux = contre_tanzil(range(a, b + 1))
    lettres = sum(1 for _, n in pages for l in X.pages()[n]["lignes"] for e in l["elements"] for _ in e[4])
    print(f"{len(vues)} pages, {lettres} lettres ; pages fautives : {sum(bool(f) for _, f, _ in vues)} ; Xpdf : {'relu' if avec else 'ABSENT, NON CONTRÔLÉ'}")
    print(f"lettres touchées : {SONDAGES * len(vues)}, égarées : {sum(len(e) for *_, e in vues)}")
    print(f"versets et basmalas comparés à Tanzil : {compares}, différents : {len(faux)} {faux[:5]}")
    print(f"adresses de versets : {adresses} ; versets dans le fichier joint : {joints} ; fautes du fichier : {fautes_fichier or 'aucune'}")
    sys.exit(any(f or e for _, f, e in vues) or bool(faux) or bool(fautes_fichier))
