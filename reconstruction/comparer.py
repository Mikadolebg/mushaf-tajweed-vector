"""Avant / après d'une page : python comparer.py N -> comparaison/page-NNN.html (curseur et zoom)

Avant : la page du PDF de l'utilisateur. Après : le flux vectoriel de la page, traduit tel quel en SVG."""
import base64
import json
import sys
from pathlib import Path
import cv2

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import reconstruire as R                        # noqa: E402
from interprete import Police                   # noqa: E402
from pdf import ECH, deballer                   # noqa: E402
from source_pdf import HAUTEUR, LARGEUR, SourcePdf  # noqa: E402


class Svg:
    """Traduit les opérateurs PDF employés par pdf.py (chemins, remplissages, découpes, formes, glyphes)."""

    def __init__(self, prefixe, polices=()):
        self.prefixe, self.clips = prefixe, 0
        self.polices = [Police(donnees) for donnees, _, _ in polices]

    def glyphe(self, police, code, matrice, couleur):
        """Un glyphe posé, en chemin SVG."""
        courbes, _, fins = police.glyphe(f"g{int(code[1:-1], 16) - 1}")
        a, b, c, d, e, f = map(float, matrice)
        k = police.matrice[0]
        corps, debut = [], 0
        for fin in fins:
            corps.append("M%g %gC" % tuple(courbes[debut, 0]) + " ".join("%g" % v for v in courbes[debut:fin, 1:].ravel()) + "Z")
            debut = fin
        return f'<path fill="{couleur}" transform="matrix({a * k:.6f} {b * k:g} {c * k:g} {d * k:.6f} {e:g} {f:g})" d="{"".join(corps)}"/>'

    def convertir(self, flux):
        out, pile, trace, ouverts, couleur, decoupe = [], [], [], [0], "#000", False
        piles_couleur = []
        for t in flux.split():
            if t[0] in "-.0123456789/<":
                pile.append(t)
                continue
            if t in ("m", "l", "c"):
                trace.append({"m": "M", "l": "L", "c": "C"}[t] + " ".join(pile))
            elif t == "h":
                trace.append("Z")
            elif t == "re":
                x, y, l, h = pile
                trace.append(f"M{x} {y}h{l}v{h}h{-float(l):g}Z")
            elif t in ("f", "f*"):
                out.append(f'<path fill="{couleur}"{" fill-rule=" + chr(34) + "evenodd" + chr(34) if t == "f*" else ""} d="{"".join(trace)}"/>')
                trace = []
            elif t == "rg":
                couleur = "#" + "".join(f"{round(float(v) * 255):02x}" for v in pile)
            elif t == "q":
                ouverts.append(0)
                piles_couleur.append(couleur)
            elif t == "Q":
                out.append("</g>" * ouverts.pop())
                couleur = piles_couleur.pop()
            elif t == "cm":
                out.append(f'<g transform="matrix({" ".join(pile)})">')
                ouverts[-1] += 1
            elif t == "W*":
                decoupe = True
            elif t == "n":
                if decoupe:
                    self.clips += 1
                    nom = f"{self.prefixe}{self.clips}"
                    out.append(f'<clipPath id="{nom}"><path clip-rule="evenodd" d="{"".join(trace)}"/></clipPath><g clip-path="url(#{nom})">')
                    ouverts[-1] += 1
                trace, decoupe = [], False
            elif t == "Tf":
                police = self.polices[int(pile[0][2:])]
            elif t == "Tm":
                pose = pile
            elif t == "Tj":
                out.append(self.glyphe(police, pile[0], pose, couleur))
            elif t in ("BT", "ET"):
                police = pose = None
            elif t == "Do":
                out.append(f'<use href="#{pile[0][1:]}"/>')
            else:
                raise ValueError(f"opérateur inconnu : {t}")
            pile = []
        return "".join(out)


def svg(n):
    formes = json.loads((RACINE / "modeles" / "formes.json").read_text(encoding="utf-8"))["formes"]
    boite = lambda b: 'x="%g" y="%g" width="%g" height="%g"' % (b[0] * ECH, b[1] * ECH, (b[2] - b[0]) * ECH, (b[3] - b[1]) * ECH)
    defs = "".join(f'<clipPath id="{nom}b"><rect {boite(b)}/></clipPath><g id="{nom}" clip-path="url(#{nom}b)">{Svg(nom + "c").convertir(contenu)}</g>'
                   for nom, (contenu, b) in formes.items())
    contenu, polices = deballer(R.fichiers(n)[0].read_bytes())
    corps = Svg("p", polices).convertir(contenu)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {LARGEUR * ECH} {HAUTEUR * ECH}" preserveAspectRatio="none"><defs>{defs}</defs>{corps}</svg>'


def reperes(n):
    """[(intitulé, x, y, largeur)] : zones proposées au zoom."""
    p = R.preparer(n)
    z = [("Page entière", LARGEUR / 2, HAUTEUR / 2, 0)]
    if p.boites:
        x0, y0, x1, y1 = p.boites[0]
        z += [("Titre", (x0 + x1) / 2, (y0 + y1) / 2, 1500), ("Basmala", LARGEUR / 2, y1 + 170, 1700)]
    x, y, l, h, _ = p.cadres[len(p.cadres) // 2]
    z.append(("Carré d'arrêt", x + l / 2, y + h / 2, 420))
    x, y, l, h = p.med[len(p.med) // 2]
    return z + [("Numéro de verset", x + l / 2, y + h / 2, 480), ("Lettres", LARGEUR / 2, HAUTEUR / 2, 900), ("Légende", LARGEUR * 0.72, p.geo.legende[3] + 160, 1900)]


def page_html(n):
    image = SourcePdf().page(n)[:, :, ::-1]
    jpeg = base64.b64encode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]).decode()
    gabarit = (RACINE / "modeles" / "comparaison.html").read_text(encoding="utf-8")
    zones = json.dumps([{"nom": a, "x": x, "y": y, "l": l} for a, x, y, l in reperes(n)], ensure_ascii=False)
    for cle, valeur in (("@@PAGE@@", str(n)), ("@@ZONES@@", zones), ("@@LARGEUR@@", str(LARGEUR)), ("@@HAUTEUR@@", str(HAUTEUR)),
                        ("@@AVANT@@", "data:image/jpeg;base64," + jpeg), ("@@APRES@@", svg(n))):
        gabarit = gabarit.replace(cle, valeur)
    return gabarit


if __name__ == "__main__":
    n = int(sys.argv[1])
    f = RACINE / "comparaison" / f"page-{n:03d}.html"
    f.parent.mkdir(exist_ok=True)
    f.write_text(page_html(n), encoding="utf-8")
    print(f, round(f.stat().st_size / 1e6, 1), "Mo")
