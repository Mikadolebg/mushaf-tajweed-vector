"""Texte du Coran, mot par mot, rangé dans l'ordre des glyphes de la police de chaque page.

- Texte copié : Tanzil, écriture othmanienne, sans signes d'arrêt (texte-source/quran-uthmani-nu.txt), pris tel quel.
- Texte de Médine (Complexe du Roi Fahd, texte-source/hafsData_v18.json) : seconde source, comparée à la première, et mise en forme par la police du Complexe."""
import json
import re
from collections import namedtuple
from functools import lru_cache
from pathlib import Path
from couche_texte import grappes

RACINE = Path(__file__).resolve().parents[1]
SOURCE = RACINE / "texte-source"
ARRETS = "\u06d6\u06d7\u06d8\u06d9\u06da\u06db\u06dc"
REPERES = "\u06de\u06e9"                    # quart de hizb, prosternation
BASMALA_LUE = {1, 9}                        # sourates dont le premier verset n'est pas précédé de la basmala dans le fichier
SOUDES = {(13, 37): (("بَعْدَ", "مَا"),)}      # suites de mots que la police dessine en un seul glyphe
VERSETS, MOTS = 6236, 77433

Element = namedtuple("Element", "genre verset mots rang", defaults=(0,))    # genre : mot, signe, repere, medaillon ; mots : [(texte, texte de Médine)] ; rang : du premier mot dans le verset, à partir de 1


@lru_cache(None)
def basmala(sourate):
    """[(mot, mot de Médine)] de la basmala qui ouvre une sourate, telle que Tanzil l'écrit : celles des sourates 95 et 97 ont une chadda de plus, imprimée aussi."""
    if sourate in BASMALA_LUE:
        raise ValueError(f"pas de basmala d'ouverture pour la sourate {sourate}")
    ligne = next(l for l in (SOURCE / "quran-uthmani-nu.txt").read_text(encoding="utf-8").splitlines() if l.startswith(f"{sourate}|1|"))
    mots, lue = ligne.split("|", 2)[2].split(" ")[:4], versets()[1, 1]
    if any(lettres(a) != lettres(b) for a, (b, _) in zip(mots, lue)):
        raise ValueError(f"sourate {sourate} : ce n'est pas une basmala")
    return [(a, m) for a, (_, m) in zip(mots, lue)]


def _lire(nom):
    """{(sourate, verset): [mots]}, sans la basmala placée en tête des sourates (voir `basmala`)."""
    sortie = {}
    for l in (SOURCE / nom).read_text(encoding="utf-8").splitlines():
        if l[:1].isdigit():
            s, v, t = l.split("|", 2)
            mots = t.split(" ")
            sortie[int(s), int(v)] = mots[4:] if v == "1" and int(s) not in BASMALA_LUE else mots
    return sortie


def lettres(mot):
    """Lettres d'un mot sans leur tashkîl, ramenées à une écriture commune aux deux sources."""
    nu = "".join(g[0] for g in grappes(mot))
    return nu.replace("\u0640", "").replace("\u064a", "\u0649").replace("\u0626", "\u0649").replace("\u0623", "\u0627").replace("\u0624", "\u0648")


def _repartir(mots, joints):
    """Coupe les mots de Médine que Tanzil sépare (لَّوْ مَا, مَا لِىَ)."""
    sortie = []
    for m in joints:
        a = mots[len(sortie)]
        if lettres(m) != lettres(a) and len(sortie) + 1 < len(mots) and lettres(m) == lettres(a) + lettres(mots[len(sortie) + 1]):
            g = grappes(m)
            sortie += ["".join(g[:len(lettres(a))]), "".join(g[len(lettres(a)):])]
        else:
            sortie.append(m)
    return sortie


@lru_cache(None)
def versets():
    """{(sourate, verset): [(mot, mot de Médine)]}"""
    tanzil, medine = _lire("quran-uthmani-nu.txt"), {}
    for e in json.loads((SOURCE / "hafsData_v18.json").read_text(encoding="utf-8")):
        texte = re.sub(f"[{ARRETS}{REPERES}]", "", e["aya_text"]).replace("\xa0", " ").split()
        medine[e["sora"], e["aya_no"]] = texte[:-1]             # le dernier mot est le numéro du verset
    sortie = {k: list(zip(m, _repartir(m, medine[k]))) for k, m in tanzil.items()}
    if len(sortie) != VERSETS or sum(map(len, sortie.values())) != MOTS or any(len(sortie[k]) != len(m) for k, m in tanzil.items()):
        raise ValueError("texte du Coran incomplet, ou découpé autrement que prévu")
    return sortie


def suite():
    """Tous les éléments du Coran dans l'ordre : un par glyphe des polices de page."""
    avec, mots = _lire("quran-uthmani.txt"), versets()
    for cle in sorted(avec):
        reste, soudes = list(mots[cle]), SOUDES.get(cle, ())
        jetons = avec[cle]
        i = 0
        while i < len(jetons):
            t = jetons[i]
            if t in REPERES:
                yield Element("repere", cle, ())
            elif all(c in ARRETS for c in t):
                yield Element("signe", cle, ())
            else:
                n = next((len(s) for s in soudes if tuple(m for m, _ in reste[:len(s)]) == s), 1)
                yield Element("mot", cle, tuple(reste[:n]), len(mots[cle]) - len(reste) + 1)
                reste, i = reste[n:], i + n - 1
            i += 1
        if reste:
            raise ValueError(f"verset {cle} : mots en trop")
        yield Element("medaillon", cle, ())


def pages(genres):
    """{page: [Element]} ; `genres` = {page: [genre de chaque glyphe]} selon la police, pour vérifier que les deux suites se suivent."""
    elements, sortie, ecarts = list(suite()), {}, []
    if len(elements) != sum(map(len, genres.values())):
        raise ValueError(f"{len(elements)} éléments pour {sum(map(len, genres.values()))} glyphes")
    i = 0
    for n in sorted(genres):
        sortie[n] = elements[i:i + len(genres[n])]
        ecarts += [(n, k, e, g) for k, (e, g) in enumerate(zip(sortie[n], genres[n])) if (e.genre == "signe") != (g == "signe") or (g == "medaillon" and e.genre != g)]
        i += len(genres[n])
    if ecarts:
        raise ValueError(f"texte et police décalés : {ecarts[:3]}")
    return sortie
