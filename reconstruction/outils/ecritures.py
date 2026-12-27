"""Tout morceau d'écriture dont l'encre ne redonne pas l'original est retracé d'après lui : en-têtes, numéro de page, noms de sourate, et signes isolés du texte.

L'ajustement déplace des contours, il n'en crée pas : un signe absent du premier tracé, ou un petit anneau bouché, resterait faux. Unité : px d'origine."""
import cv2
import numpy as np
from comptes import assembler_contours, compter, points_couverts
from exactitude import AMAS, FAUX, REGLAGES, _virage, affiner_signes
from finesse import FINESSE, restituer
from trace import polyligne, tracer

MARGE = 4               # px autour d'un morceau
NIVEAUX = (.5, .4, .6)  # contours essayés dans l'encre restituée
AIRE_MIN = 1.2          # px : plus petite tache ou plus petit trou retracé
GRAND, ROSACE = 400, 55 # px : plus grand côté d'un signe du texte ; plus petit côté d'une rosace de quart de hizb
FRANC = (4, 20)         # seizièmes : écart d'un pixel, et somme d'un amas, qui font retracer un signe du texte
GROS, AJOUT, GAIN = 16, .3, 30          # points par px pour dessiner un filet ajouté ; px d'encre du plus petit ; baisse de coût exigée
MIEUX = .9              # un nouveau tracé doit au moins ramener le coût à cette part


def rendre(courbes, x0, y0, h, l):
    """Comptes 0..16 de l'encre de ces contours dans la fenêtre h x l posée en (x0, y0)."""
    if not courbes:
        return np.zeros((h, l), np.int32)
    return compter(points_couverts(*assembler_contours([polyligne(c, 24) - (x0, y0) for c in courbes]), h, l)).astype(np.int32)


def _page(signes, H, L):
    """Comptes 0..16 de toute la page, signe après signe."""
    page = np.zeros((H, L), np.int32)
    for s in filter(None, signes):
        (x0, y0), (x1, y1) = (f(v).astype(int) for f, v in zip((np.floor, np.ceil), np.reshape(_boite(s), (2, 2))))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, L), min(y1, H)
        page[y0:y1, x0:x1] += rendre(s, x0, y0, y1 - y0, x1 - x0)
    return np.minimum(page, 16)


def _boite(signe):
    p = np.vstack([c.reshape(-1, 2) for c in signe])
    return (*p.min(0), *p.max(0))


def _cout(ecarts, courbes):
    return float((np.maximum(np.abs(ecarts) - 1, 0) ** 2).sum()) + REGLAGES[-1] * _virage(courbes)


def _traces(encre):
    """Premiers contours possibles d'un morceau, en px de `encre` (comptes 0..16) : l'encre lue telle quelle, puis restituée plus finement que les pixels."""
    y = encre.astype(np.float32) / 16
    fin = restituer(y)
    options = {"lissage": .8, "tol": .4}
    yield [polyligne(k) for k in tracer(y, aire_min=AIRE_MIN, **options)]
    for niveau in NIVEAUX:
        yield [polyligne(k) / FINESSE for k in tracer(fin, niveau=niveau, aire_min=AIRE_MIN * FINESSE ** 2, lissage=.8 * FINESSE, pas_coin=3.0 * FINESSE, tol=.4)]


def _retracer(encre, x0, y0, cout):
    """Meilleur tracé d'un morceau (contours en px de la page d'origine), ou None s'il ne fait pas nettement mieux que `cout`."""
    mieux, seuil = None, MIEUX * cout
    for contours in _traces(encre):
        if not contours:
            continue
        (courbes,), _, _ = affiner_signes(encre, np.ones(encre.shape, bool), [contours])
        c = _cout(encre - rendre(courbes, 0, 0, *encre.shape), courbes)
        if c < seuil:
            mieux, seuil = [q + (x0, y0) for q in courbes], c
    return mieux


def _lourds(ecarts, faux, amas):
    """Pixels des amas d'écarts d'au moins `faux` dont la somme atteint `amas`."""
    _, lab = cv2.connectedComponents((np.abs(ecarts) >= faux).astype(np.uint8), connectivity=8)
    lourds = np.bincount(lab.ravel(), np.abs(ecarts).ravel()) >= amas
    lourds[0] = False
    return lourds[lab]


def _rosace(boites, cadre):
    """Vrai pour les deux signes d'une rosace, dans son cadre (x0, y0, x1, y1) : un grand, et un petit en son centre."""
    cote = min(cadre[2:] - cadre[:2])
    if len(boites) != 2 or cote < ROSACE:
        return False
    tailles = boites[:, 2:] - boites[:, :2]
    p = int(tailles.prod(1).argmin())
    centre = (boites[p, :2] + boites[p, 2:] - cadre[:2] - cadre[2:]) / 2
    return tailles[p].max() < .75 * cote and np.abs(centre).max() < cote / 10


def _repartir(contours, siens, boites):
    """[(signe, ses contours)] : la plus grande tache d'encre, avec ses trous, revient au plus grand signe, les autres au petit ; [] s'il n'y a qu'une tache pour deux signes."""
    if len(siens) == 1:
        return [(siens[0], contours)]
    petit, grand = sorted(siens, key=lambda i: np.prod(boites[i, 2:] - boites[i, :2]))
    aires, b = np.array([_aire(c) for c in contours]), np.array([_boite([c]) for c in contours])
    pleins = np.flatnonzero(np.sign(aires) == np.sign(aires[np.abs(aires).argmax()]))
    autour = lambda c: [q for q in pleins if (b[q, :2] <= b[c, :2] + 1).all() and (b[q, 2:] >= b[c, 2:] - 1).all()]
    tache = [c if c in pleins else min(autour(c), key=lambda q: abs(aires[q]), default=-1) for c in range(len(contours))]
    grande = int(np.abs(aires).argmax())
    if len(pleins) == 1 or -1 in tache:
        return []
    return [(petit, [c for c, q in zip(contours, tache) if q != grande]), (grand, [c for c, q in zip(contours, tache) if q == grande])]


def _filets(neuf, anciennes, x0, y0, h, l):
    """Contours, tournant comme les anciens, de l'encre de `neuf` que ceux-ci n'ont pas ; chacun mord un peu sur eux pour ne laisser aucun jour."""
    def remplir(courbes):
        compte = np.zeros((h * GROS, l * GROS), np.int32)
        for q in courbes:
            m = np.zeros(compte.shape, np.uint8)
            cv2.fillPoly(m, [np.round(((polyligne(q, 24) - (x0, y0)) * GROS - .5) * 16).astype(np.int32)], 1, shift=4)
            compte += m.astype(np.int32) * int(np.sign(_aire(q)))
        return (compte != 0).astype(np.uint8)

    rond = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    plein, avant = remplir(neuf), remplir(anciennes)
    nb, lab, st, _ = cv2.connectedComponentsWithStats(plein & ~cv2.dilate(avant, rond(1)), connectivity=8)
    sens, sortie = np.sign(_aire(max(anciennes, key=lambda q: abs(_aire(q))))), []
    for k in range(1, nb):
        if st[k, cv2.CC_STAT_AREA] < AJOUT * GROS ** 2:
            continue
        for p in cv2.findContours(cv2.dilate((lab == k).astype(np.uint8), rond(3)) & plein, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            p = (cv2.approxPolyDP(p, .7, True)[:, 0] + .5) / GROS + (x0, y0)
            if len(p) < 3:
                continue
            q = np.roll(p, -1, 0)
            courbe = np.stack([p, p + (q - p) / 3, q - (q - p) / 3, q], 1)
            sortie.append(courbe if np.sign(_aire(courbe)) == sens else courbe[::-1, ::-1])
    return sortie


def _aire(contour):
    p = polyligne(contour)
    return float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2


def _ensemble(lab, k, vues):
    """(masque, signes) : la tache k, les signes qui y ont de l'encre, les autres taches de ces signes, et ainsi de suite ; `vues` : {signe: son encre dans la fenêtre de `lab`}.

    Un signe peut être fait de plusieurs taches : on le retrace entier ou pas du tout."""
    ici, siens = lab == k, []
    while True:
        neufs = [i for i, q in vues.items() if q[ici].any()]
        if neufs == siens:
            return ici, siens
        siens = neufs
        ici |= np.isin(lab, np.unique(lab[np.any([vues[i] > 0 for i in siens], 0)])) & (lab > 0)


def reprendre_signes(comptes, surs, signes, ecarts, vus):
    """(signes, écarts) où un signe du texte qui garde un écart franc est retracé d'après l'original, s'il y gagne : filets d'une rosace, petit creux bouché.

    Seuls le sont les signes qu'aucun autre ne touche, et dont tous les pixels sont lisibles : jamais deux signes ne sont soudés. La rosace du quart de hizb,
    dont le coeur est un signe à part, compte pour un."""
    H, L = comptes.shape
    page = _page(signes, H, L)
    vrais = np.where(surs, comptes - page, 0)               # compte aussi l'encre dont aucun signe n'est chargé
    lourds = _lourds(vrais, *FRANC)
    if not lourds.any():
        return signes, ecarts
    _, lab, st, _ = cv2.connectedComponentsWithStats(((comptes > 0) | (page > 0)).astype(np.uint8), connectivity=8)
    signes, ecarts, boites = list(signes), ecarts.copy(), np.array([_boite(s) if s else (0, 0, 0, 0) for s in signes])
    for k in np.unique(lab[lourds]):
        x, y, a, b, _ = (int(v) for v in st[k])
        cadre = np.array([x, y, x + a, y + b], float)
        while k and max(cadre[2:] - cadre[:2]) <= GRAND:            # la fenêtre s'étend jusqu'à tenir les signes entiers
            z = tuple(slice(max(int(np.floor(cadre[e])) - MARGE, 0), min(int(np.ceil(cadre[e + 2])) + MARGE, (L, H)[e])) for e in (1, 0))
            c, forme = (z[1].start, z[0].start), lab[z].shape
            voisins = np.flatnonzero((boites[:, 0] < z[1].stop) & (boites[:, 2] > c[0]) & (boites[:, 1] < z[0].stop) & (boites[:, 3] > c[1]))
            ici, siens = _ensemble(lab[z], k, {i: rendre(signes[i], *c, *forme) for i in voisins if signes[i]})
            large = np.concatenate([np.minimum(cadre[:2], boites[siens, :2].min(0, initial=np.inf)), np.maximum(cadre[2:], boites[siens, 2:].max(0, initial=-np.inf))])
            if (large == cadre).all():
                break
            cadre = large
        else:
            continue
        if not (len(siens) == 1 or _rosace(boites[siens], cadre)) or not surs[z][ici].all():
            continue
        cible, anciennes = np.where(ici, comptes[z], 0), [q for i in siens for q in signes[i]]
        cout = _cout(cible - rendre(anciennes, *c, *ici.shape), anciennes)
        neuf = _retracer(cible.astype(comptes.dtype), *c, cout)
        parts = _repartir(neuf, siens, boites) if neuf is not None else []
        if neuf is not None and not parts:                  # deux signes que seuls des filets relient : on leur ajoute ces filets
            ajouts = _filets(neuf, anciennes, *c, *ici.shape)
            neuf, grand = [*anciennes, *ajouts], max(siens, key=lambda i: np.prod(boites[i, 2:] - boites[i, :2]))
            if ajouts and _cout(cible - rendre(neuf, *c, *ici.shape), neuf) < cout - GAIN:
                parts = [(grand, [*signes[grand], *ajouts])]
        for i, contours in parts:
            signes[i] = contours
        if parts:
            ecarts[z] = np.where(ici & vus[z], cible - rendre(neuf, *c, *ici.shape), ecarts[z]).astype(ecarts.dtype)
    return signes, ecarts


def completer(comptes, signes, zone):
    """`signes` ([[courbes (k, 4, 2)...]...]) où chaque morceau d'encre de `zone` (x0, y0, x1, y1), entier dans celle-ci, redonne l'original ; rend aussi le nombre de morceaux retracés."""
    x0, y0, x1, y1 = (int(v) for v in zone)
    h, l = y1 - y0, x1 - x0
    dedans = [i for i, s in enumerate(signes) if s and (b := _boite(s))[0] < x1 and b[2] > x0 and b[1] < y1 and b[3] > y0]
    vues = {i: rendre(signes[i], x0, y0, h, l) for i in dedans}
    cible = comptes[y0:y1, x0:x1].astype(np.int32)
    ecarts = cible - rendre([c for i in dedans for c in signes[i]], x0, y0, h, l)
    lourds = _lourds(ecarts, FAUX, AMAS)
    if not lourds.any():
        return signes, 0
    nb, lab, st, _ = cv2.connectedComponentsWithStats(((cible > 0) | (cible != ecarts)).astype(np.uint8), connectivity=8)
    signes, neufs, faits = list(signes), [], set()
    for k in np.unique(lab[lourds]):
        if not k or k in faits:
            continue
        tache, siens = _ensemble(lab, k, vues)
        faits |= set(np.unique(lab[tache]).tolist())
        x, y, a, b = cv2.boundingRect(tache.astype(np.uint8))
        if x == 0 or y == 0 or x + a == l or y + b == h:
            continue
        z = (slice(max(y - MARGE, 0), min(y + b + MARGE, h)), slice(max(x - MARGE, 0), min(x + a + MARGE, l)))
        ici = tache[z]
        neuf = _retracer(np.where(ici, cible[z], 0).astype(comptes.dtype), x0 + z[1].start, y0 + z[0].start, _cout(np.where(ici, ecarts[z], 0), [c for i in siens for c in signes[i]]))
        if neuf is None:
            continue
        for i in siens:
            signes[i] = []
        neufs.append(neuf)
    return [s for s in [*signes, *neufs] if s], len(neufs)
