"""Texte sélectionnable de chaque page -> modeles/texte_pages.json.gz : python construire_texte.py PROCESSUS [pages fichier]

Chaque lettre du Coran, avec son tashkîl, y a sa place sur la page (px page, y vers le bas) :
{page: {"flux": empreinte du dessin sur lequel le texte a été placé, "corps": hauteur d'une ligne, "lignes": [{"bas": y, "elements": [[genre, sourate, verset, rang du mot, [[grappe, droite, gauche], ...]], ...]}]}}
genre : mot, numero (de verset), basmala."""
import gzip
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import texte_coran as T                                 # noqa: E402
from calage import ECHELLE, INTERLIGNE, ROSETTE_CENTRE                  # noqa: E402
from calage_lettres import basmala, cout_total, placer_ligne                        # noqa: E402
from glyphes import dedoubler                           # noqa: E402
from priorite import discret                            # noqa: E402
from produire import empreinte_flux                     # noqa: E402
from texte_ouverture import LIGNES, ouverture            # noqa: E402

SORTIE = RACINE / "sortie"
PAGES = range(1, 605)
FICHIER = RACINE / "modeles" / "texte_pages.json.gz"
GENRES = RACINE / "modeles" / "genres_glyphes.json"     # {page: genres des glyphes}, dans l'ordre de la police
MEDAILLONS = RACINE / "modeles" / "medaillons.json"     # {page: [[x, y, l, h]]}
JEU = 8                         # px : écart entre les lignes de texte ; si elles se touchent, PDFium les mêle
SOUS_BASE = .31                 # part de la hauteur de ligne sous la ligne de base
ECHELLES = (.098, .126)         # px par unité de police : bornes admises
SANS_BASMALA = (1, 9)           # sourates
LARGEURS_BASMALA = (1690, 2120) # px ; plus petite page 235, plus grande page 332
MILIEU = .5 - SOUS_BASE         # part de la hauteur de ligne entre la base et le milieu
TROP_PRES, ECART_MIN = 292, 290 # px : écart en dessous duquel deux lignes n'en font qu'une ; plus petit écart admis
HORS_LIGNE, CHEVAUCHEMENT, BLANC_MAX = 45, 70, 430     # px : écarts au-delà desquels un mot est mal situé
MAL_SITUES = {(4, 162, 16)}     # mots que le contrôle par la police situe mal sans qu'aucun écart ne le trahisse, vus à l'oeil
CENTRE = (780, 2830)            # px : la basmala est au milieu de la page


def _boite(contours):
    p = np.vstack(contours)
    return (*p.min(0), *p.max(0))


def _pose(dessin, imprime):
    """(échelle, x, ligne de base) qui mènent un mot de la police à sa place sur la page."""
    ax, ay, bx, by = _boite(dessin)
    x0, y0, x1, y1 = _boite(imprime)
    s = (x1 - x0) / (bx - ax)
    if not ECHELLES[0] < s < ECHELLES[1]:       # un signe manque ou a été déplacé : on s'en tient au milieu
        s = ECHELLE
    e = (y1 - y0) / (by - ay)
    e = e if ECHELLES[0] < e < ECHELLES[1] else ECHELLE
    return s, (x0 + x1) / 2 - s * (ax + bx) / 2, (y0 + y1) / 2 + e * (ay + by) / 2


def _medaillons_en_ordre(boites):
    """De haut en bas, puis de droite à gauche."""
    reste, sortie = sorted(boites, key=lambda b: b[1] + b[3] / 2), []
    while reste:
        y = reste[0][1] + reste[0][3] / 2
        rang = [b for b in reste if abs(b[1] + b[3] / 2 - y) < INTERLIGNE / 2]
        sortie += sorted(rang, key=lambda b: -b[0])
        reste = [b for b in reste if b not in rang]
    return sortie


def _reperes(n, attendus, boites):
    """[(Element, droite, gauche, ligne de base)] : place approximative de chaque mot et médaillon, selon le contrôle par la police ; et boîtes des quarts de hizb."""
    imprimes = {}
    for m, _, _, cs in pickle.loads(gzip.decompress((SORTIE / f"page{n:03d}.police").read_bytes())):
        imprimes.setdefault(m, []).extend(cs)
    glyphes = pickle.loads((RACINE / "cache-polices" / f"p{n:03d}.pkl").read_bytes())
    medaillons, sortie, quarts = iter(_medaillons_en_ordre(boites)), [], []
    for i, (e, g) in enumerate(zip(attendus, glyphes)):
        if e.genre == "medaillon":
            x, y, l, h = next(medaillons)
            sortie.append((e, x + l, x, y + h / 2 + ROSETTE_CENTRE))
        elif e.genre == "repere" and i in imprimes:
            quarts.append(_boite(imprimes[i]))
        elif e.genre == "mot":
            dessin = [c.pts for q in dedoubler(g).morceaux for c in q]
            s, tx, base = _pose(dessin, imprimes[i])
            a, _, b, _ = _boite(dessin)
            sortie.append((e, b * s + tx, a * s + tx, base))
    if next(medaillons, None) is not None:
        raise ValueError(f"page {n} : médaillons en trop")
    return sortie, quarts


def _base(ligne):
    return float(np.median([r[3] for r in ligne if r[0].genre == "mot"] or [r[3] for r in ligne]))


def _lignes(reperes):
    """Une ligne commence quand on revient à droite, un interligne plus bas ; un ou deux mots mal situés en hauteur n'en font pas une."""
    lignes, base = [], -1e9
    for r in reperes:
        if r[3] - base > INTERLIGNE / 2 and (not lignes or r[1] > lignes[-1][-1][2]):
            lignes.append([])
            base = r[3]
        lignes[-1].append(r)
    k = 1
    while k < len(lignes):
        a, b = lignes[k - 1:k + 1]
        if _base(b) - _base(a) < TROP_PRES and min(len(a), len(b)) <= 2:
            lignes[k - 1:k + 1] = [a + b]
        else:
            k += 1
    return lignes


def _suspects(ligne):
    """Rangs des mots que le contrôle par la police a mal situés : loin de leur ligne, ou pas à la suite de leur voisin."""
    base, sortie = _base(ligne), set()
    for i, r in enumerate(ligne):
        if abs(r[3] - base) > HORS_LIGNE:
            sortie.add(i)
        if i and not -BLANC_MAX < r[1] - ligne[i - 1][2] < CHEVAUCHEMENT:
            sortie |= {i - 1, i}
    return sortie


def _recouper(lignes, bases, encres):
    """Entre deux lignes, quand un mot est mal situé, la coupure est celle qui explique le mieux l'encre des deux ; rend aussi les mots à ne plus croire."""
    lignes, douteux = [list(l) for l in lignes], set(MAL_SITUES)
    for l in lignes:
        douteux |= {(*l[i][0].verset, l[i][0].rang) for i in _suspects(l)}
    for k in range(len(lignes) - 1):
        a, b = lignes[k:k + 2]
        if not (_suspects(a) or _suspects(b)):
            continue
        i = max((j + 1 for j, r in enumerate(a) if r[0].genre == "medaillon"), default=0)
        j = next((j for j, r in enumerate(b) if r[0].genre == "medaillon"), len(b))
        mots = a[i:] + b[:j]
        gauche = a[i - 1][2] if i else 1e9                              # la fin de la ligne du haut est à gauche de son dernier médaillon
        droite = b[j][1] if j < len(b) else -1e9                        # le début de celle du bas, à droite de son premier
        fin, debut = [c for c in encres[k] if c[:, 0].mean() < gauche], [c for c in encres[k + 1] if c[:, 0].mean() > droite]
        textes = [r[0].mots for r in mots]
        couts = [cout_total(fin, sum(textes[:q], ()), ECHELLE, bases[k]) + cout_total(debut, sum(textes[q:], ()), ECHELLE, bases[k + 1]) for q in range(len(mots) + 1)]
        q = int(np.argmin(couts))
        if q != len(a) - i:
            douteux |= {(*r[0].verset, r[0].rang) for r in mots}
            lignes[k:k + 2] = [a[:i] + mots[:q], mots[q:] + b[j:]]
    return lignes, douteux


def _regler(lignes, n):
    """(ligne de base de chaque ligne, écart médian, plus petit écart entre deux lignes voisines), en px ; l'éditeur n'espace pas toujours ses lignes également."""
    bases = np.array([_base(l) for l in lignes])
    ecarts = np.diff(bases)
    voisines = ecarts[ecarts < 1.5 * INTERLIGNE]
    if not len(voisines) or voisines.min() < ECART_MIN:
        raise ValueError(f"page {n} : lignes irrégulières {ecarts.round()}")
    return bases, float(np.median(voisines)), float(voisines.min())


def _encre(n, quarts):
    """Contours des lettres dessinées, sans les étoiles des quarts de hizb : elles ne font pas partie du texte."""
    traces = [c.astype(np.float64) for cs in pickle.loads(gzip.decompress((SORTIE / f"page{n:03d}.traces").read_bytes())) for c in cs]
    milieux = np.array([(c.min(0) + c.max(0)) / 2 for c in traces])
    libre = np.ones(len(traces), bool)
    for x0, y0, x1, y1 in quarts:
        libre &= ~((milieux[:, 0] > x0) & (milieux[:, 0] < x1) & (milieux[:, 1] > y0) & (milieux[:, 1] < y1))
    return [c for c, l in zip(traces, libre) if l], milieux[libre]


def page(n, attendus, boites):
    """(lignes placées, coûts, écarts entre les deux mesures indépendantes de la place des mots)"""
    reperes, quarts = _reperes(n, attendus, boites)
    lignes = _lignes(reperes)
    bases, pas, mini = _regler(lignes, n)
    corps = int(mini) - JEU
    traces, milieux = _encre(n, quarts)
    ecrites, couts, ecarts = _basmalas(n, lignes, bases, pas, traces, milieux), [], []
    rangees = np.array([l["base"] for l in ecrites] + list(bases))
    rang = np.abs(milieux[:, 1:2] - (rangees - MILIEU * corps)).argmin(1) - len(ecrites)
    encres = [[traces[i] for i in np.flatnonzero(rang == k)] for k in range(len(lignes))]
    lignes, douteux = _recouper(lignes, bases, encres)
    for k, (ligne, base, encre) in enumerate(zip(lignes, bases, encres)):
        rosettes = [(r[2], r[1]) for r in ligne if r[0].genre == "medaillon"]
        connus = {(*r[0].verset, r[0].rang): (r[1], r[2]) for r in ligne if r[0].genre == "mot" and len(r[0].mots) == 1 and (*r[0].verset, r[0].rang) not in douteux}
        places, c = placer_ligne([r[0] for r in ligne], rosettes, encre, (ECHELLE,), (base,), connus)
        couts += [(round(v, 2), n, k) for v in c]
        for g, s, v, r, m in places:
            if g == "mot" and (s, v, r) in connus:
                droite, gauche = connus[s, v, r]
                ecarts.append((round(max(abs(m[0][1] - droite), abs(m[-1][2] - gauche))), n, k, s, v, r))
        ecrites.append({"base": float(base), "elements": places})
    ecrites.sort(key=lambda l: l["base"])
    return {"corps": corps, "lignes": [{"bas": round(l["base"] + SOUS_BASE * corps, 1), "elements": l["elements"]} for l in ecrites]}, couts, ecarts


def _basmalas(n, lignes, bases, pas, traces, milieux):
    """Lignes de la basmala qui ouvre une sourate, un rang au-dessus de son premier mot ; ses mots sont ceux que Tanzil place en tête de cette sourate."""
    sortie = []
    for ligne, base in zip(lignes, bases):
        s = next((r[0].verset[0] for r in ligne if r[0].genre == "mot" and r[0].verset[1] == 1 and r[0].rang == 1), None)
        if s in (None, *SANS_BASMALA):
            continue
        ici = (milieux[:, 0] > CENTRE[0]) & (milieux[:, 0] < CENTRE[1]) & (np.abs(milieux[:, 1] - (base - pas * (1 + MILIEU))) < pas / 2)
        encre = [traces[i] for i in np.flatnonzero(ici)]
        largeur = np.ptp(np.concatenate([c[:, 0] for c in encre])) if encre else 0
        if not LARGEURS_BASMALA[0] < largeur < LARGEURS_BASMALA[1]:
            raise ValueError(f"page {n} : pas de basmala avant la sourate {s} (largeur {largeur:.0f} px)")
        sortie.append({"base": float(base - pas), "elements": [["basmala", s, 0, r, m] for r, m in enumerate(basmala(T.basmala(s), encre), 1)]})
    return sortie


def _une(args):
    n, attendus, boites = args
    try:
        p, *mesures = (*ouverture(n, attendus), []) if n in LIGNES else page(n, attendus, boites)
        return (n, {"flux": empreinte_flux(n), **p}, *mesures)
    except (ValueError, StopIteration, IndexError) as e:
        return n, None, [], f"page {n} : {type(e).__name__} {e}"


if __name__ == "__main__":
    genres = {int(n): v for n, v in json.loads(GENRES.read_text()).items()}
    boites = {int(n): v for n, v in json.loads(MEDAILLONS.read_text()).items()}
    elements = T.pages(genres)
    a, b = map(int, (sys.argv[2] if len(sys.argv) > 2 else "1-604").split("-"))
    resultat, couts, ecarts, refus = {}, [], [], []
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=discret) as ex:
        for n, p, c, e in ex.map(_une, [(n, elements[n], boites.get(n)) for n in range(a, b + 1)], chunksize=2):
            if p is None:
                refus.append(e)
                continue
            resultat[n] = p
            couts += c
            ecarts += e
    if refus:
        raise SystemExit("rien n'est écrit, des pages sont refusées :\n" + "\n".join(refus))
    sortie = Path(sys.argv[3]) if len(sys.argv) > 3 else FICHIER
    if sortie == FICHIER and len(resultat) < len(PAGES):            # quelques pages refaites : les autres sont gardées
        anciennes = {int(n): p for n, p in json.loads(gzip.decompress(FICHIER.read_bytes())).items()}
        resultat = dict(sorted({**anciennes, **resultat}.items()))
        if list(resultat) != list(PAGES):
            raise SystemExit("rien n'est écrit : il manquerait des pages, relancer sur 1-604")
    sortie.write_bytes(gzip.compress(json.dumps(resultat, ensure_ascii=False, default=float).encode("utf-8"), 6))
    v = np.array([e[0] for e in ecarts])
    print(len(resultat), "pages", sum(len(p["lignes"]) for p in resultat.values()), "lignes ; pires calages", sorted(couts)[-6:])
    print("deux mesures :", len(v), "mots ; écart médian", np.median(v), "px, 99 % sous", np.percentile(v, 99), "; au-delà de 60 px :", int((v > 60).sum()))
    (SORTIE / "texte_ecarts.json").write_text(json.dumps(sorted(ecarts, reverse=True)[:3000]))
