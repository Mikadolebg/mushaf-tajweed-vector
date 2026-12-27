"""Texte des pages 1 et 2 : aucune police n'y place les mots ; l'encre de chaque ligne est comparée à ses mots, entre deux médaillons."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import texte_coran as T
from calage_lettres import basmala, numero, placer_ligne

RACINE = Path(__file__).resolve().parents[1]
LIGNES = {1: (5, 6, 6, 5, 5, 5, 4), 2: (8, 6, 5, 8, 7, 7)}      # mots et médaillons de chaque ligne ; la page 2 commence par la basmala
ENCRE = 190                     # niveau en dessous duquel un pixel est de l'encre
POINT = 12                      # px de contour : en dessous, une poussière
PAS = np.arange(400, 426)       # px : écarts possibles entre les lignes
ECHELLES = (.126, .134, .142)
JEU, SOUS_BASE = 10, .31
FORME = (1.2, 1.45)             # hauteur sur largeur d'un médaillon ; un mot orange peut en avoir la taille


def _bases(encre, nombre, haut, bas):
    """Lignes de base : les rangées les plus encrées, à égale distance."""
    rangees = cv2.blur((encre > 0).sum(1).astype(np.float32).reshape(-1, 1), (1, 15)).ravel()
    essais = [(sum(rangees[int(o + k * p)] for k in range(nombre)), o, p) for p in PAS for o in range(haut, int(bas - (nombre - 1) * p)) if o < haut + p]
    _, o, p = max(essais)
    return [float(o + k * p) for k in range(nombre)], int(p)


def ouverture(n, attendus):
    sys.path.insert(0, str(RACINE))
    import reconstruire_ouverture as O
    from verifier import rendre
    rgb = rendre(RACINE / "sortie" / f"page{n:03d}.pdf")
    dessin = json.loads((RACINE / "sortie" / f"page{n:03d}.json").read_text(encoding="utf-8"))["dessin"]
    x0, _, x1, _ = dessin["interieur"]
    haut, bas = max(b[3] for b in dessin["bandeaux"]) + 6, dessin["legende"] - 12
    medaillons = [b for b, _ in O.medaillons(rgb, (x0 + 4, haut, x1 - 4, bas)) if FORME[0] < (b[3] - b[1]) / (b[2] - b[0]) < FORME[1]]
    encre = np.zeros(rgb.shape[:2], np.uint8)
    encre[haut:bas, x0 + 30:x1 - 30] = (rgb[haut:bas, x0 + 30:x1 - 30].min(2) < ENCRE) * 255
    for a, b, c, d in medaillons:
        encre[b - 6:d + 6, a - 6:c + 6] = 0
    contours = [c[:, 0].astype(np.float64) for c in cv2.findContours(encre, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0] if len(c) > POINT]
    elements = [e for e in attendus if e.genre in ("mot", "medaillon")]
    fins = np.cumsum(LIGNES[n])
    textes = [elements[a:b] for a, b in zip((0, *fins[:-1]), fins)]
    if fins[-1] != len(elements) or len(medaillons) != sum(e.genre == "medaillon" for e in elements):
        raise ValueError(f"page {n} : lignes ou médaillons inattendus")
    if n == 2:
        textes.insert(0, [T.Element("mot", (2, 0), (m,), r) for r, m in enumerate(T.basmala(2), 1)])
    bases, pas = _bases(encre, len(textes), haut, bas)
    corps, sortie, couts = pas - JEU, [], []
    rang = lambda y: int(np.argmin([abs(y - (b - corps * (.5 - SOUS_BASE))) for b in bases]))
    for k, (ligne, base) in enumerate(zip(textes, bases)):
        ici = [c for c in contours if rang((c[:, 1].min() + c[:, 1].max()) / 2) == k]
        rosettes = [(m[0], m[2]) for m in medaillons if rang((m[1] + m[3]) / 2) == k]
        if k:
            places, c = placer_ligne(ligne, rosettes, ici, ECHELLES, np.arange(base, base + 33, 8))
            couts += [(round(v, 2), k) for v in c]
        else:                                   # la première ligne des deux pages est la basmala calligraphiée
            mots = [e for e in ligne if e.genre == "mot"]
            gauche = max([b for _, b in rosettes], default=0)
            places = [["mot" if n == 1 else "basmala", *e.verset, e.rang, m] for e, m in
                      zip(mots, basmala([m for e in mots for m in e.mots], [c for c in ici if c[:, 0].mean() > gauche]))]
            places += [["numero", *e.verset, 0, numero(e.verset[1], *r)] for e, r in zip([e for e in ligne if e.genre == "medaillon"], rosettes)]
        sortie.append({"bas": round(base + SOUS_BASE * corps, 1), "elements": places})
    return {"corps": corps, "lignes": sortie}, couts
