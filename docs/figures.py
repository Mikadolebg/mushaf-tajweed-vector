"""Figures de README.md, tirées des fichiers du projet : reconstruction/.venv/Scripts/python docs/figures.py

Rien n'y est dessiné à la main : pixels de l'éditeur, comptes lus par outils/comptes.py, courbes relues dans le PDF assemblé.
Seule la figure du pixel est un schéma, compté par la même fonction que les pages."""
import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RACINE = Path(__file__).resolve().parents[1]
ATELIER = RACINE / "reconstruction"
sys.path[:0] = [str(ATELIER), str(ATELIER / "outils")]
import interprete                               # noqa: E402
from comptes import COTE, GAMMA, POINTS, compter, lire_comptes, points_couverts     # noqa: E402
from livre_assemble import LivreAssemble        # noqa: E402
from source_authentique import page_recalee     # noqa: E402
from source_pdf import SourcePdf                # noqa: E402
from trace import polyligne, tracer             # noqa: E402

SORTIE = Path(__file__).resolve().parent / "images"
PAGE = 50
MOT = (4, 5)            # rang de la ligne et de l'élément montrés, sur la page
POLICE = "C:/Windows/Fonts/segoeui.ttf"
ENCRE, DOUX, TRAIT, FAUX = (32, 32, 32), (120, 120, 120), (0, 120, 90), (225, 60, 50)
EN_TETE = (342, (490, 146, 872, 256))       # page et boîte (px de page) d'un titre courant que l'agrandissement a déformé
REPERES = ((.474, .43), (.684, .28))        # la hamza et les deux points du tâ marbûta, en part de cette boîte
RAYURE = (543, (1065, 1678, 1738, 1900))
LETTRE = (1812, 2156, 1924, 2272)           # un waw isolé de la page PAGE


def police(taille):
    return ImageFont.truetype(POLICE, taille)


def boite_mot():
    """(x0, y0, x1, y1) du mot choisi, en px de page, avec une marge."""
    p = json.loads(gzip.decompress((ATELIER / "modeles" / "texte_pages.json.gz").read_bytes()))[str(PAGE)]
    ligne = p["lignes"][MOT[0]]
    lettres = ligne["elements"][MOT[1]][4]
    return lettres[-1][2] - 30, ligne["bas"] - p["corps"] - 5, lettres[0][1] + 30, ligne["bas"] + 10


def rendu(livre, m, boite, echelle, page=PAGE):
    """Le PDF assemblé, au procédé de l'éditeur, dans la boîte (px de page), `echelle` px d'image par px de page."""
    x0, y0, x1, y1 = boite
    recalage = np.array([[echelle, 0, -x0 * echelle], [0, echelle, -y0 * echelle]])
    toile = interprete.rendre_page(livre, page - 1, recalage, (round((y1 - y0) * echelle), round((x1 - x0) * echelle)), 5904)
    return np.clip(255 * toile.lineaire() ** (1 / GAMMA), 0, 255).astype(np.uint8)


def natif(native, m, boite):
    """La même boîte dans l'image de l'éditeur, et son coin."""
    (a, b), (c, d) = (m @ np.array([x, y, 1.0]) for x, y in (boite[:2], boite[2:]))
    a, b, c, d = int(np.floor(a)), int(np.floor(b)), int(np.ceil(c)), int(np.ceil(d))
    return native[b:d, a:c], (a, b)


def legende(image, x, y, titre, texte):
    d = ImageDraw.Draw(image)
    d.text((x, y), titre, font=police(26), fill=ENCRE)
    d.text((x, y + 34), texte, font=police(19), fill=DOUX)


def trois_etats(livre, native, m):
    """L'agrandissement par IA, le fichier de l'éditeur, et le tracé."""
    b = boite_mot()
    h = 340
    l = round(h * (b[2] - b[0]) / (b[3] - b[1]))
    ia = SourcePdf().page(PAGE)[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
    pixels, _ = natif(native, m, b)
    vues = [("AI-upscaled PDF", "smooth, but the shapes are guessed", Image.fromarray(ia).resize((l, h), Image.Resampling.LANCZOS)),
            ("The publisher's pixels", "300 dpi, the real print", Image.fromarray(pixels).resize((l, h), Image.Resampling.NEAREST)),
            ("Redrawn", "outlines, sharp at any size", Image.fromarray(rendu(livre, m, b, h / (b[3] - b[1]))).resize((l, h), Image.Resampling.LANCZOS))]
    image = Image.new("RGB", (3 * l + 160, h + 110), "white")
    for i, (titre, texte, vue) in enumerate(vues):
        x = 40 + i * (l + 40)
        legende(image, x, 18, titre, texte)
        image.paste(vue, (x, 90))
    image.save(SORTIE / "three-states.png", optimize=True)


def loi_des_gris(livre, native, m, cote=17, pas=52):
    """Chaque pixel avec son compte de points, et la courbe trouvée par-dessus."""
    b = boite_mot()
    pixels, (cx, cy) = natif(native, m, b)
    comptes, _ = lire_comptes(pixels.min(2))
    partiels = cv2.boxFilter(((comptes > 0) & (comptes < 16)).astype(np.float32), -1, (cote, cote), normalize=False, anchor=(0, 0))
    y, x = np.unravel_index(partiels[:-cote, :-cote].argmax(), partiels[:-cote, :-cote].shape)
    image = Image.new("RGB", (cote * pas + 1, cote * pas + 1), "white")
    d = ImageDraw.Draw(image)
    for r in range(cote):
        for c in range(cote):
            g, q = int(pixels[y + r, x + c].min()), int(comptes[y + r, x + c])
            d.rectangle((c * pas, r * pas, (c + 1) * pas, (r + 1) * pas), fill=(g,) * 3, outline=(205, 205, 205))
            if 0 < q < 16:
                d.text((c * pas + pas / 2, r * pas + pas / 2), str(q), font=police(20), fill="white" if g < 130 else ENCRE, anchor="mm")
    recalage = np.vstack([m, [0, 0, 1]])[:2].copy()
    for contour in interprete.lettres_posees(livre, PAGE - 1, recalage):
        t = np.linspace(0, 1, 13)[:, None, None]
        p = (1 - t) ** 3 * contour[None, :, 0] + 3 * t * (1 - t) ** 2 * contour[None, :, 1] + 3 * t * t * (1 - t) * contour[None, :, 2] + t ** 3 * contour[None, :, 3]
        p = (p.transpose(1, 0, 2).reshape(-1, 2) - (cx + x, cy + y)) * pas
        if ((p > -pas) & (p < (cote + 1) * pas)).all(1).any():
            d.line([tuple(q) for q in p], fill=TRAIT, width=4, joint="curve")
    image.save(SORTIE / "grey-to-count.png", optimize=True)


def superposition(livre, native, m, grossi=4):
    """Une ligne : l'original, le PDF rendu pareil, et l'écart de chaque pixel en seizièmes."""
    p = json.loads(gzip.decompress((ATELIER / "modeles" / "texte_pages.json.gz").read_bytes()))[str(PAGE)]
    ligne = p["lignes"][MOT[0]]
    b = (1838, ligne["bas"] - p["corps"], 2700, ligne["bas"] + 10)
    pixels, (cx, cy) = natif(native, m, b)
    decale = m.copy()
    decale[:, 2] -= (cx, cy)
    toile = interprete.rendre_page(livre, PAGE - 1, decale, pixels.shape[:2], 5904)
    nous = np.clip(255 * toile.lineaire() ** (1 / GAMMA), 0, 255)
    ecart = np.abs(lire_comptes(pixels.min(2))[0] - lire_comptes(nous.min(2).astype(np.uint8))[0])
    encre = pixels.min(2) < 250
    carte = np.full((*ecart.shape, 3), 255, np.uint8)
    for seuil, ton in ((0, (205, 230, 215)), (1, (250, 215, 120)), (2, (240, 140, 60)), (3, (200, 30, 40))):
        carte[(ecart >= seuil) & (encre | (ecart > 0))] = ton
    l, h = pixels.shape[1] * grossi, pixels.shape[0] * grossi
    image = Image.new("RGB", (l + 80, 3 * (h + 70) + 20), "white")
    d = ImageDraw.Draw(image)
    for i, (titre, vue) in enumerate((("The publisher's page", pixels), ("Our PDF, rendered the same way", nous.astype(np.uint8)),
                                      ("Difference per pixel, in sixteenths: green 0, yellow 1, orange 2, red 3 or more", carte))):
        y = 20 + i * (h + 70)
        d.text((40, y), titre, font=police(24), fill=ENCRE)
        image.paste(Image.fromarray(vue).resize((l, h), Image.Resampling.NEAREST), (40, y + 42))
    image.save(SORTIE / "overlay.png", optimize=True)
    print("seizièmes d'écart, part des pixels d'encre :", [round(100 * float((ecart[encre] == k).mean()), 2) for k in range(4)])


def page_entiere(livre, m, largeur=900):
    """La page finie, telle qu'on la lit."""
    e = 2 * largeur / 3604
    vue = Image.fromarray(rendu(livre, m, (0, 0, 3604, 5904), e))
    vue.resize((largeur, round(vue.height * largeur / vue.width)), Image.Resampling.LANCZOS).save(SORTIE / "page.png", optimize=True)


def colonne(vues, nom, h):
    """Des vues de même boîte, l'une sous l'autre, chacune avec son titre."""
    l = vues[0][1].width
    image = Image.new("RGB", (l + 80, len(vues) * (h + 74) + 20), "white")
    for i, (titre, vue) in enumerate(vues):
        y = 20 + i * (h + 74)
        ImageDraw.Draw(image).text((40, y), titre, font=police(24), fill=ENCRE)
        image.paste(vue, (40, y + 42))
    image.save(SORTIE / nom, optimize=True)


def comparer_vues(livre, page, boite, titres, nom, h, reperes=()):
    """L'agrandissement par IA, le fichier de l'éditeur et le tracé, pour une boîte d'une page ; les `reperes` sont entourés."""
    native, _, m, _ = page_recalee(page)
    l = round(h * (boite[2] - boite[0]) / (boite[3] - boite[1]))
    ia = SourcePdf().page(page)[boite[1]:boite[3], boite[0]:boite[2]]
    vues = [Image.fromarray(ia).resize((l, h), Image.Resampling.LANCZOS),
            Image.fromarray(natif(native, m, boite)[0]).resize((l, h), Image.Resampling.NEAREST),
            Image.fromarray(rendu(livre, m, boite, 2 * h / (boite[3] - boite[1]), page)).resize((l, h), Image.Resampling.LANCZOS)]
    for vue in vues:
        for x, y in reperes:
            ImageDraw.Draw(vue).ellipse((x * l - 30, y * h - 30, x * l + 30, y * h + 30), outline=FAUX, width=3)
    colonne([(t, v) for t, v in zip(titres, vues) if t], nom, h)


def naissance_du_gris(pas=150, n=4):
    """Schéma : un bord de lettre passe sur quelques pixels, les points tombés dedans donnent le gris."""
    x = np.linspace(-1, n + 1, 200)
    bord = np.stack([x, 2.9 - 0.42 * x - 0.13 * x * x + 0.018 * x ** 3], 1)
    forme = np.vstack([bord, [[n + 1, n + 1], [-1, n + 1]]])
    points = points_couverts(forme, np.array([0, len(forme)]), n, n)
    comptes = compter(points)
    cote = n * pas
    image = Image.new("RGB", (3 * cote + 200, cote + 110), "white")
    d = ImageDraw.Draw(image)
    for i, (titre, texte) in enumerate((("1. An edge crosses the pixels", "each pixel is tested at 4 × 4 points"),
                                        ("2. The points inside are counted", "0 is white paper, 16 is full ink"),
                                        ("3. The count becomes a grey", "this is all the file contains"))):
        x0 = 40 + i * (cote + 60)
        legende(image, x0, 14, titre, texte)
        if i == 0:
            zone = Image.new("RGB", (cote, cote), "white")
            ImageDraw.Draw(zone).polygon([tuple(p * pas) for p in forme], fill=(214, 226, 221))
            image.paste(zone, (x0, 90))
            for (r, c), dedans in np.ndenumerate(points):
                px, py = x0 + (c + .5) * pas / COTE, 90 + (r + .5) * pas / COTE
                d.ellipse((px - 6, py - 6, px + 6, py + 6), fill=TRAIT if dedans else "white", outline=TRAIT if dedans else (170, 170, 170), width=2)
        for (r, c), q in np.ndenumerate(comptes):
            case = (x0 + c * pas, 90 + r * pas, x0 + (c + 1) * pas, 90 + (r + 1) * pas)
            gris = round(255 * (1 - q / POINTS) ** (1 / GAMMA))
            d.rectangle(case, fill=(gris,) * 3 if i == 2 else None, outline=(150, 150, 150), width=2)
            if i == 1:
                d.text((case[0] + pas / 2, case[1] + pas / 2), str(q), font=police(44), fill=ENCRE, anchor="mm")
            if i == 2:
                d.text((case[0] + pas / 2, case[1] + pas / 2), str(gris), font=police(26), fill="white" if gris < 150 else DOUX, anchor="mm")
    image.save(SORTIE / "how-a-pixel-gets-its-grey.png", optimize=True)


def ajustement(livre, native, m, pas=13):
    """Une lettre suivie à mi-gris, puis la courbe ajustée : les pixels dont le compte est faux sont en rouge."""
    lettre, (cx, cy) = natif(native, m, LETTRE)
    vrais = lire_comptes(lettre.min(2))[0]
    h, l = vrais.shape
    naif = [polyligne(c) for c in tracer(1 - lettre.min(2).astype(np.float64) / 255)]
    decale = m.copy()
    decale[:, 2] -= (cx, cy)
    final = []
    for contour in interprete.lettres_posees(livre, PAGE - 1, decale):
        p = polyligne(contour)
        if (p.max(0) > 0).all() and (p.min(0) < (l, h)).all():
            final.append(p)
    image = Image.new("RGB", (2 * l * pas + 140, h * pas + 130), "white")
    d = ImageDraw.Draw(image)
    for i, (titre, contours) in enumerate((("The edge followed at mid-grey", naif), ("The curve fitted to the counts", final))):
        comptes = compter(points_couverts(np.vstack(contours), np.cumsum([0] + [len(c) for c in contours]), h, l))
        faux = comptes != vrais
        x0 = 40 + i * (l * pas + 60)
        legende(image, x0, 14, titre, f"{int(faux.sum())} pixels give a wrong count")
        print(titre, int(faux.sum()), "pixels faux sur", int((vrais > 0).sum()))
        zone = Image.new("RGB", (l * pas, h * pas), "white")
        z = ImageDraw.Draw(zone)
        for (r, c), q in np.ndenumerate(vrais):
            g = int(lettre[r, c].min())
            z.rectangle((c * pas, r * pas, (c + 1) * pas - 1, (r + 1) * pas - 1), fill=FAUX if faux[r, c] else (150 + g * 105 // 255,) * 3)
        for c in contours:
            z.line([tuple(p * pas) for p in (*c, c[0])], fill=ENCRE, width=3, joint="curve")
        image.paste(zone, (x0, 100))
    image.save(SORTIE / "fit.png", optimize=True)


def main():
    livre = LivreAssemble(RACINE / "Mushaf-Tajwid-vectoriel.pdf")
    native, _, m, _ = page_recalee(PAGE)
    trois_etats(livre, native, m)
    loi_des_gris(livre, native, m)
    superposition(livre, native, m)
    page_entiere(livre, m)
    naissance_du_gris()
    ajustement(livre, native, m)
    comparer_vues(livre, *EN_TETE, ("AI-enlarged file", "The publisher's file", "Redrawn"), "ai-damage.png", 240, REPERES)
    comparer_vues(livre, *RAYURE, (None, "The publisher's file", "Redrawn"), "scratch.png", 275)


if __name__ == "__main__":
    main()
