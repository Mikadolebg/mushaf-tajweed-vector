"""Place de chaque lettre dans un mot imprimé.

Le mot est comparé, colonne par colonne, au même mot écrit avec la police du Complexe du Roi Fahd, dont on sait où commence et finit chaque lettre.
La comparaison étire librement les liaisons : la main de l'original les allonge pour remplir la ligne. Le dessin du mushaf n'en est pas touché."""
import difflib
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from fontTools.ttLib import TTFont
from numba import njit
from couche_texte import grappes
from glyphes import _contours

RACINE = Path(__file__).resolve().parents[1]
POLICE = RACINE / "texte-source" / "hafs.18.ttf"
FORMES = RACINE / "modeles" / "formes_mots.json"
ECHELLE = 1.75                  # unités de la police V1 par millième de cadratin de la police du Complexe
COLONNE = 20                    # unités V1
BAS, HAUT, BANDES = -1000, 2200, 32
FINESSE = 5                     # suréchantillonnage
ETIREMENT, ENTRE_MOTS = .6, .03  # coût d'une colonne étirée, dans un mot et entre deux mots
CHIFFRES = str.maketrans("0123456789", "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669")
CORPS = (110, 45)               # px au-dessus et au-dessous de la ligne de base où passe le corps de toute lettre
BLANC_MIN, ELOIGNEMENT = -45, .3   # px, part : un blanc éloigné vaut mieux qu'une limite dans l'encre
DESACCORD, BLANC_UTILE = 35, 4  # px
KAF_LONG, KAF_ROND, KAF_TROU, LETTRE_MIN = 110, 80, 10, 14      # px : largeur d'un kâf étiré et de la lettre qui le suit, bout arrondi, trou toléré, largeur laissée à la suivante
KAF_TRAITS = (95, 14)           # px au-dessus et au-dessous de la ligne de base, où passent ses deux traits
CONFIANCE = 1.14                # coût relatif jusqu'où la seconde mesure est crue
PASSES = 2                      # un mot mal placé en déplace un autre : la seconde passe corrige le voisin
BASMALA = ((100, 95.9, 53.5, 51.1), (50.9, 48.8, 47, 45, 41.4), (40.7, 38.6, 36.8, 34.6, 31.2, 28.9, 25.6), (25.3, 23.6, 21.9, 19.6, 13.2, 5.6, 0))
# ^ basmala d'ouverture, même dessin dans tout le livre : bords de ses lettres, mot par mot, en centièmes de sa largeur, relevés à l'oeil
BLANC = 200                     # unités V1 : blanc entre deux mots


@lru_cache(None)
def _formes():
    return json.loads(FORMES.read_text(encoding="utf-8"))


@lru_cache(None)
def _police():
    f = TTFont(POLICE)
    return f.getGlyphSet(), f.getGlyphOrder(), f["head"].unitsPerEm


@lru_cache(None)
def _dessin(glyphe):
    jeu, ordre, em = _police()
    return [c.pts * (1000 / em) for c in _contours(jeu, ordre[glyphe])]


def profil(contours):
    """(encre de chaque colonne par bande de hauteur, x de la première colonne) ; contours en unités V1, ligne de base à 0."""
    p = np.vstack(contours)
    x0, n = p[:, 0].min(), int(np.ptp(p[:, 0]) / COLONNE) + 2
    z = np.zeros((BANDES * FINESSE, n * FINESSE), np.uint8)
    e = np.array([FINESSE / COLONNE, -BANDES * FINESSE / (HAUT - BAS)])
    for c in contours:                          # un par un : deux signes superposés restent pleins
        cv2.fillPoly(z, [np.round((c - (x0, HAUT)) * e * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
    return cv2.resize(z, (n, BANDES), interpolation=cv2.INTER_AREA).T.astype(np.float64) / 255, x0


@njit(cache=True, fastmath=True)
def aligner(a, b, etirement):
    """(colonne de `a` en face de chaque colonne de `b`, coût moyen) : alignement élastique qui garde l'ordre ; `etirement` : prix de chaque colonne de `b` répétée ou sautée."""
    n, m = len(a), len(b)
    cout, choix = np.full((n + 1, m + 1), 1e18), np.zeros((n + 1, m + 1), np.int8)
    cout[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0.0
            for q in range(a.shape[1]):
                c += abs(a[i - 1, q] - b[j - 1, q])
            droit, haut, cote = cout[i - 1, j - 1], cout[i - 1, j] + etirement[j - 1], cout[i, j - 1] + etirement[j - 1]
            k = 0 if droit <= haut and droit <= cote else (1 if haut <= cote else 2)
            cout[i, j], choix[i, j] = c + (droit if k == 0 else haut if k == 1 else cote), k
    somme, nb, i, j = np.zeros(m), np.zeros(m), n, m
    while i > 0 and j > 0:
        somme[j - 1] += i - 1
        nb[j - 1] += 1
        k = choix[i, j]
        i, j = i - (k != 2), j - (k != 1)
    return somme / np.maximum(nb, 1), cout[n, m] / (n + m)


def _ecrire(mots):
    """(contours, {(mot, rang du caractère): (gauche, droite)}, [milieu de chaque blanc]) d'une suite de mots, en unités V1."""
    contours, places, blancs, droite = [], {}, [], 0.0
    for k, mot in enumerate(mots):
        forme = _formes()[mot]
        gauche = droite - sum(a for *_, a in forme) * ECHELLE
        for i, g, x, y, a in forme:
            contours += [(c + (x, y)) * ECHELLE + (gauche, 0) for c in _dessin(g)]
            if a > 0:
                b, d = places.get((k, i), (1e9, -1e9))
                places[k, i] = min(b, gauche + x * ECHELLE), max(d, gauche + (x + a) * ECHELLE)
        droite = gauche - BLANC
        blancs.append(gauche - BLANC / 2)
    return contours, places, blancs[:-1]


def _limites(mot, places, k):
    """[(droite, gauche)] de chaque grappe d'un mot de Médine ; une grappe sans largeur partage la place de la précédente."""
    sortie, rang = [], 0
    for g in grappes(mot):
        vus = [places[k, i] for i in range(rang, rang + len(g)) if (k, i) in places]
        sortie.append((max(d for _, d in vus), min(a for a, _ in vus)) if vus else None)
        rang += len(g)
    while None in sortie:
        i = sortie.index(None)
        v = next(j for j in (*range(i - 1, -1, -1), *range(i + 1, len(sortie))) if sortie[j] is not None)
        d, a = sortie[v]
        m = (d + a) / 2
        sortie[min(i, v)], sortie[max(i, v)] = (d, m), (m, a)
        if abs(i - v) != 1:
            raise ValueError(f"lettres sans largeur dans {mot}")
    return sortie


def _transposer(texte, medine, limites):
    """Limites des grappes de Tanzil, d'après celles de Médine : les deux n'écrivent pas toutes les hamzas de la même façon."""
    communes = str.maketrans("\u064a\u0626\u0623\u0624", "\u0649\u0649\u0627\u0648")
    ga, gb = grappes(texte), grappes(medine)
    a, b = ("".join(g[0] for g in q).translate(communes) for q in (ga, gb))
    sortie = []
    for op, i, j, p, q in difflib.SequenceMatcher(None, a, b, False).get_opcodes():
        if op == "equal":
            sortie += limites[p:q]
            continue
        if i == j:                              # lettre de trop chez Médine : elle revient à la précédente
            sortie[-1:] = [(sortie[-1][0], limites[q - 1][1])] if sortie else []
            continue
        if p == q:                              # lettre de trop chez Tanzil : elle partage la place de la précédente, ou de la suivante
            d, g = sortie.pop() if sortie else limites[p]
            n = j - i + 1
        else:
            d, g, n = limites[p][0], limites[q - 1][1], j - i
        bords = np.linspace(d, g, n + 1)
        sortie += list(zip(bords, bords[1:]))
    if len(sortie) != len(ga):
        raise ValueError(f"lettres mal appariées : {texte} / {medine}")
    return list(zip(ga, sortie))


def _joindre(lettres):
    """Lettres jointives : quand deux voisines se chevauchent ou s'écartent, leur limite est au milieu."""
    bords = [lettres[0][1][0], *((a[1][1] + b[1][0]) / 2 for a, b in zip(lettres, lettres[1:])), lettres[-1][1][1]]
    return [(g, float(d), float(q)) for (g, _), d, q in zip(lettres, bords, bords[1:])]


def caler(contours, mots):
    """[[(grappe, droite, gauche)] par mot], coût ; `contours` : encre imprimée, en unités V1 ; `mots` = [(texte, texte de Médine)]."""
    dessin, places, blancs = _ecrire([m for _, m in mots])
    a, xa = profil(contours)
    b, xb = profil(dessin)
    xs = xb + (np.arange(len(b)) + .5) * COLONNE
    prix = np.full(len(b), ETIREMENT)
    for x in blancs:
        prix[np.abs(xs - x) < BLANC / 4] = ENTRE_MOTS
    face, cout = aligner(a, b, prix)
    ys = xa + (face + .5) * COLONNE
    places = {c: tuple(np.interp(v, xs, ys)) for c, v in places.items()}
    return [_joindre(_transposer(t, m, _limites(m, places, k))) for k, (t, m) in enumerate(mots)], float(cout)


def caler_encre(encre, mots, echelles, bases):
    """Comme `caler`, pour des contours en px page dont on ne connaît ni l'échelle (px par unité) ni la ligne de base : (mots placés en px page, coût, base)."""
    essais = []
    for e in echelles:
        for b in bases:
            places, cout = caler([(c - (0, b)) * (1 / e, -1 / e) for c in encre], mots)
            essais.append((cout, float(b), [[(g, d * e, a * e) for g, d, a in m] for m in places]))
    cout, base, places = min(essais, key=lambda t: t[0])
    return places, cout, base


def cout_total(encre, mots, echelle, base):
    """Encre inexpliquée quand on écrit ces mots avec cette encre ; comparable d'un partage à l'autre de la même ligne, au contraire du coût moyen."""
    if not encre or not mots:
        contours = [(c - (0, base)) * (1 / echelle, -1 / echelle) for c in encre] or (_ecrire([m for _, m in mots])[0] if mots else [])
        return float(profil(contours)[0].sum()) if contours else 0.0
    contours = [(c - (0, base)) * (1 / echelle, -1 / echelle) for c in encre]
    _, cout = caler(contours, mots)
    return cout * (len(profil(contours)[0]) + len(profil(_ecrire([m for _, m in mots])[0])[0]))


def numero(v, gauche, droite):
    """Numéro de verset entre ses parenthèses ornées, sur la place du médaillon."""
    l = droite - gauche
    return [("\ufd3f", droite, gauche + .75 * l), (str(v).translate(CHIFFRES), gauche + .75 * l, gauche + .25 * l), ("\ufd3e", gauche + .25 * l, gauche)]


def basmala(mots, encre):
    """[[(grappe, droite, gauche)] par mot] de la basmala d'ouverture, dont `encre` donne les contours en px page."""
    x = np.concatenate([c[:, 0] for c in encre])
    gauche, l = float(x.min()), float(np.ptp(x)) / 100
    return [list(zip(grappes(m), *([gauche + l * b for b in q] for q in (bords, bords[1:])))) for (m, _), bords in zip(mots, BASMALA)]


def _blancs(encre, base):
    """[(gauche, droite)] : colonnes sans encre entre les corps des lettres, le tashkîl mis à part."""
    haut, bas = base - CORPS[0], base + CORPS[1]
    x0, x1 = (int(f(np.concatenate([c[:, 0] for c in encre]))) for f in (np.min, np.max))
    z = np.zeros((int(bas - haut), x1 - x0 + 2), np.uint8)
    cv2.fillPoly(z, [np.round(c - (x0, haut)).astype(np.int32) for c in encre], 1)
    cv2.polylines(z, [np.round(c - (x0, haut)).astype(np.int32) for c in encre], True, 1)
    vide = np.concatenate([[0], (z.max(0) == 0).astype(int), [0]])
    d = np.flatnonzero(np.diff(vide))
    return [(x0 + int(a), x0 + int(b)) for a, b in zip(d[::2], d[1::2])]


def _border(mots, encre, base):
    """Bords des mots ramenés sur l'encre : au plus grand blanc entre la dernière lettre de l'un et la première du suivant ; aux extrémités, à la dernière encre."""
    blancs, mots = _blancs(encre, base), [list(m) for m in mots]
    x = np.concatenate([c[:, 0] for c in encre])
    for a, b in zip(mots, mots[1:]):
        (ga, da, qa), (gb, db, qb) = a[-1], b[0]
        droite, gauche = max(qa, db), min(qa, db)             # limite trouvée ; un blanc plus loin compte moins : il peut séparer deux lettres d'un même mot
        vus = [(min(d, da) - max(g, qb) - ELOIGNEMENT * max(0, g - droite, gauche - d), g, d) for g, d in blancs if g < da and d > qb]
        if vus and max(vus)[0] >= BLANC_MIN:
            _, g, d = max(vus)
            a[-1], b[0] = (ga, da, min(d, da - 1)), (gb, max(g, qb + 1), qb)
    g, d, q = mots[0][0]
    mots[0][0] = g, max(d, float(x.max())), q
    g, d, q = mots[-1][-1]
    mots[-1][-1] = g, d, min(q, float(x.min()))
    return mots


def _trancher(places, textes, encre, base, echelle, reperes):
    """Quand une seconde mesure (`reperes` : [(droite, gauche) ou None] par mot) manque ou met ailleurs la limite de deux mots,
    tous les blancs qui peuvent les séparer sont essayés : le bon est celui de la seconde mesure, sauf si un autre laisse nettement moins d'encre inexpliquée."""
    places = list(places)
    x = np.array([c[:, 0].mean() for c in encre])
    fentes = _blancs(encre, base)
    blancs = [(g + d) / 2 for g, d in fentes if d - g >= BLANC_UTILE]
    for k in [*range(len(places) - 1)] * PASSES:
        a, b = places[k:k + 2]
        limite = (a[-1][2] + b[0][1]) / 2
        autre = (reperes[k][1] + reperes[k + 1][0]) / 2 if reperes[k] and reperes[k + 1] else None
        if autre is not None and abs(limite - autre) < DESACCORD:
            continue
        droite, gauche, essais = a[0][1] + 1, b[-1][2] - 1, []
        proches = [v for v in blancs if autre is not None and abs(v - autre) < DESACCORD]
        libre = any(g - BLANC_UTILE <= limite <= d + BLANC_UTILE for g, d in fentes)            # la limite trouvée ne coupe pas de lettre
        for v in [v for v in (*blancs, *([] if autre is None or proches else [autre]), *([limite] if libre else [])) if gauche < v < droite]:
            lots = [[encre[i] for i in np.flatnonzero((x > u) & (x < w))] for u, w in ((v, droite), (gauche, v))]
            if all(lots):
                essais.append((sum(cout_total(lot, [m], echelle, base) for lot, m in zip(lots, textes[k:k + 2])), v, lots))
        if essais:
            meilleur = min(essais, key=lambda e: e[0])
            voisin = min(essais, key=lambda e: abs(e[1] - autre)) if autre is not None else meilleur
            _, v, lots = voisin if voisin[0] < CONFIANCE * meilleur[0] and (autre is None or abs(voisin[1] - autre) < 2 * DESACCORD) else meilleur
            if abs(v - limite) > BLANC_UTILE:
                places[k:k + 2] = [_border(caler_encre(lot, [m], (echelle,), (base,))[0], lot, base)[0] for lot, m in zip(lots, textes[k:k + 2])]
    return places


def _bout_du_kaf(gauche, droite, encre, base):
    """x où finissent les deux longs traits parallèles d'un kâf étiré, en partant de sa droite ; None s'il n'en a pas."""
    large = int(droite - gauche)
    z = np.zeros((sum(KAF_TRAITS), large), np.uint8)
    cv2.fillPoly(z, [np.round(c - (int(gauche), base - KAF_TRAITS[0])).astype(np.int32) for c in encre], 1)
    double = (np.diff(np.vstack([np.zeros(large, np.int8), z.astype(np.int8)]), axis=0) == 1).sum(0) >= 2
    x, bout = large - 1, None
    while x >= 0 and (bout is None or bout - x <= KAF_TROU):
        if double[x]:
            bout = x
        elif bout is None and large - x > KAF_ROND:
            break
        x -= 1
    return None if bout is None else int(gauche) + bout


def _recaler_la_suite(mot, texte, i, encre, base, echelle):
    """Lettres du mot après la grappe i, dont le bord gauche vient d'être déplacé, calées de nouveau sur l'encre qui leur reste."""
    dessin, places, _ = _ecrire([texte[1]])
    voulues = _transposer(*texte, _limites(texte[1], places, 0))
    a, xa = profil([(c - (0, base)) * (1 / echelle, -1 / echelle) for c in encre])
    b, xb = profil(dessin)
    na, nb = int((mot[i][2] / echelle - xa) / COLONNE), int((voulues[i][1][1] - xb) / COLONNE)
    if min(na, nb) < 2:
        return mot
    face, _ = aligner(a[:na], b[:nb], np.full(nb, ETIREMENT))
    xs, ys = xb + (np.arange(nb) + .5) * COLONNE, (xa + (face + .5) * COLONNE) * echelle
    suite = _joindre([(g, tuple(np.interp(v, xs, ys))) for g, v in voulues[i + 1:]])
    suite[0] = suite[0][0], mot[i][2], suite[0][2]
    suite[-1] = suite[-1][0], suite[-1][1], mot[-1][2]
    return mot[:i + 1] + suite


def _prolonger_kaf(mot, texte, encre, base, echelle):
    """Un kâf étiré est fait de deux longs traits parallèles : sa zone va jusqu'à leur bout, et la suite du mot est calée sur l'encre qui reste."""
    mot = list(mot)
    ici = [c for c in encre if mot[-1][2] - 5 < c[:, 0].mean() < mot[0][1] + 5]
    for i in range(len(mot) - 1):
        (g, d, q), (gs, _, qs) = mot[i:i + 2]
        if g[0] != "\u0643" or d - qs < KAF_LONG:
            continue
        bout = _bout_du_kaf(qs, d, ici, base)
        if bout is not None and bout < q - KAF_TROU:
            limite = max(bout, qs + LETTRE_MIN)
            mot[i], mot[i + 1] = (g, d, limite), (gs, limite, qs)
            mot = _recaler_la_suite(mot, texte, i, ici, base, echelle)
    return mot


def _segments(elements, medaillons):
    """Suites de mots entre deux médaillons : [([Element mot], droite, gauche, (médaillon, sa gauche, sa droite) ou None)]."""
    sortie, mots, droite, reste = [], [], 1e9, sorted(medaillons, key=lambda m: -m[0])
    for e in elements:
        if e.genre == "mot":
            mots.append(e)
            continue
        x0, x1 = reste.pop(0)
        sortie.append((mots, droite, x1, (e, x0, x1)))
        mots, droite = [], x0
    if reste:
        raise ValueError("médaillons en trop sur une ligne")
    return sortie + [(mots, droite, -1e9, None)]


def placer_ligne(elements, medaillons, encre, echelles, bases, reperes=None):
    """([[genre, sourate, verset, rang du mot, grappes placées]], [(coût, rang)]) d'une ligne, d'après son encre.

    `elements` : mots et médaillons ; `medaillons` : [(gauche, droite)] ; `encre` : contours en px page ;
    `reperes` : {(sourate, verset, rang): (droite, gauche)} selon une autre mesure."""
    sortie, couts = [], []
    for mots, droite, gauche, fin in _segments(elements, medaillons):
        if mots:
            dedans = [c for c in encre if gauche < c[:, 0].mean() < droite]
            places, cout, base = caler_encre(dedans, [m for e in mots for m in e.mots], echelles, bases)
            places = _border(places, dedans, base)
            couts.append(cout)
            rangs = [(e, r) for e in mots for r in range(e.rang, e.rang + len(e.mots))]
            if reperes:
                places = _trancher(places, [m for e in mots for m in e.mots], dedans, base, echelles[0], [reperes.get((*e.verset, r)) for e, r in rangs])
            textes = [m for e in mots for m in e.mots]
            sortie += [["mot", *e.verset, r, _prolonger_kaf(m, texte, dedans, base, echelles[0])] for (e, r), m, texte in zip(rangs, places, textes)]
        if fin:
            e, a, b = fin
            sortie.append(["numero", *e.verset, 0, numero(e.verset[1], a, b)])
    return sortie, couts
