"""Appariement un pour un des petits signes : chaque signe attendu doit avoir sa propre tache d'encre, de même forme.

Le calage par ressemblance peut poser une chadda sur la fatha voisine ; ici, une encre ne sert qu'une fois."""
import cv2
import numpy as np
from glyphes import Contour
from morceaux import Trace, fenetre, masque, transformer

PETIT = 135             # px : au-delà, c'est un corps de lettre
DETACHE = "partie détachée"      # d'un corps de lettre : elle recouvre donc ce corps
TAILLE_LETTRE = 70      # px : plus petit corps de lettre auquel un signe peut être soudé
LONG_TRAIT = 243        # px : fatha très étirée
PARTIEL = 0.35          # idem, pour une lettre dont un signe soudé est imprimé ailleurs
RECONNU = 0.55          # recouvrement (intersection / union) d'un signe bien posé sur sa tache
LETTRE_SEMBLABLE = 0.7  # une lettre entière ne change ni de forme ni de place : exigence plus forte
SEMBLABLE_REDUIT = 0.36 # idem, pour un signe réduit dans un carré
SEMBLABLE = 0.52        # recouvrement après superposition des boîtes
PORTEE = 170            # px : déplacement maximal d'un signe par l'éditeur
ETIREMENT, ETIREMENT_REDUIT = 1.9, 3.0      # rapport maximal entre la taille du signe et celle de la tache ; idem dans un carré
ETIREMENT_BARRE = 5.5   # une fatha longue peut être imprimée courte
ANGLE_BARRES = 25.0     # degrés
COTE = 48               # px : grille de comparaison des formes


def taches(img):
    """[(x, y, l, h, masque)] : petites composantes d'encre de la page, et longs traits simples."""
    nb, lab, st, _ = cv2.connectedComponentsWithStats((img > 127).astype(np.uint8), connectivity=8)
    sortie = []
    for i, (x, y, l, h, a) in enumerate(st.tolist()):
        if i == 0 or a < 60 or max(l, h) > LONG_TRAIT:
            continue
        m = lab[y:y + h, x:x + l] == i
        if max(l, h) <= PETIT or barre(_bord(m)) is not None:
            sortie.append((x, y, l, h, m))
    return sortie


def _taille(t):
    x0, y0, x1, y1 = t.boite
    return max(x1 - x0, y1 - y0)


def _petit(t):
    """Signe, ou long trait (fatha étirée) ; le reste est un corps de lettre."""
    return _taille(t) <= PETIT or (len(t.contours) == 1 and _taille(t) <= LONG_TRAIT and barre(t.contours[0].pts) is not None)


def _iou_en_place(t, c):
    """Recouvrement du signe posé et de la tache, dans la page."""
    x, y, l, h, m = c
    a = fenetre(t.contours, 1, (10 ** 6, 10 ** 6))
    f = (min(a[0], x), min(a[1], y), max(a[2], x + l), max(a[3], y + h))
    p = masque(t.contours, f, 2) > 127
    q = np.zeros_like(p)
    q[y - f[1]:y - f[1] + h, x - f[0]:x - f[0] + l] = m
    return float((p & q).sum() / max(1, (p | q).sum()))


def _normaliser(m, l, h):
    """Forme ramenée à une grille carrée, avec sa plus grande dimension en commun."""
    k = COTE / max(l, h)
    z = cv2.resize(m.astype(np.uint8) * 255, (max(1, round(l * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) > 127
    o = np.zeros((COTE + 2, COTE + 2), bool)
    b, a = (COTE + 2 - z.shape[0]) // 2, (COTE + 2 - z.shape[1]) // 2
    o[b:b + z.shape[0], a:a + z.shape[1]] = z
    return o


def _iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def _bord(m):
    """Plus long contour extérieur d'un masque."""
    return max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)


def barre(points):
    """Angle (degrés, 0..180) d'un trait simple allongé (fatha, kasra), sinon None."""
    p = np.asarray(points, np.float32).reshape(-1, 1, 2)
    _, (a, b), angle = cv2.minAreaRect(p)
    if min(a, b) < 1 or max(a, b) < 2.0 * min(a, b) or cv2.contourArea(p) < 0.52 * a * b:
        return None
    return (angle if a >= b else angle + 90) % 180


def _barres_semblables(t, c):
    """Deux fathas n'ont pas toujours la même longueur ni la même pente : seule l'allure compte."""
    if len(t.contours) != 1:
        return False
    a, b = barre(t.contours[0].pts), barre(_bord(c[4]))
    return a is not None and b is not None and min(abs(a - b), 180 - abs(a - b)) < ANGLE_BARRES


def ressemblance(t, c, etirement=ETIREMENT):
    """Ressemblance de forme entre un signe de la police et une tache, où qu'ils soient ; (note, tourné d'un quart de tour ?).

    Le quart de tour couvre les deux points que la police empile et que l'éditeur aligne."""
    x0, y0, x1, y1 = fenetre(t.contours, 0, (10 ** 6, 10 ** 6))
    m, (l, h) = masque(t.contours, (x0, y0, x1, y1), 2) > 127, (x1 - x0, y1 - y0)
    taille = max(l, h) / max(c[2], c[3])
    if 1 / ETIREMENT_BARRE < taille < ETIREMENT_BARRE and _barres_semblables(t, c):
        return 0.75, False
    if not 1 / etirement < taille < etirement:
        return 0.0, False
    n = _normaliser(c[4], c[2], c[3])
    droit, tourne = _iou(_normaliser(m, l, h), n), _iou(_normaliser(np.rot90(m), h, l), n) - 0.1
    return (droit, False) if droit >= tourne else (tourne, True)


def _poser(t, c, tourne, note):
    """Le signe amené exactement sur la tache."""
    x0, y0, x1, y1 = t.boite
    x, y, l, h = c[:4]

    def f(p):
        u, v = (p[:, 0] - x0) / max(1e-6, x1 - x0), (p[:, 1] - y0) / max(1e-6, y1 - y0)
        if tourne:
            u, v = v, 1 - u
        return np.stack([x + u * l, y + v * h], 1)
    return Trace(t.mot, t.rang, transformer(t.contours, f), note, "signe tourné" if tourne else "signe déplacé")


def detaches(img, traces, libres, siennes):
    """Parties sans encre d'une lettre : la police y a soudé un signe (kasra au bout d'un wâw) que l'éditeur sépare.

    L'encre des signes n'appartient pas à la lettre, sauf la tache où elle est elle-même posée (`siennes` : rang -> tache)."""
    toute = (img > 127).astype(np.uint8)
    encre = toute.copy()
    for x, y, l, h, m in libres:
        encre[y:y + h, x:x + l][m] = 0
    sortie = []
    for n, t in enumerate(traces):
        if _taille(t) < TAILLE_LETTRE or (_petit(t) and n not in siennes):
            continue
        f = fenetre(t.contours, 3, img.shape)
        z = encre[f[1]:f[3], f[0]:f[2]].copy()
        if n in siennes:
            x, y, l, h, m = libres[siennes[n]]
            a, b, c, d = max(f[0], x), max(f[1], y), min(f[2], x + l), min(f[3], y + h)      # partie de la tache dans la fenêtre
            if a < c and b < d:
                z[b - f[1]:d - f[1], a - f[0]:c - f[0]] |= m[b - y:d - y, a - x:c - x].astype(np.uint8)
        lettre = masque(t.contours, f, 2) > 127
        for e in (z, toute[f[1]:f[3], f[0]:f[2]]):          # sans, puis avec l'encre des signes voisins : le signe soudé peut en recouvrir un autre
            nu = lettre & ~(cv2.dilate(e, np.ones((5, 5), np.uint8)) > 0)
            nu = cv2.morphologyEx(nu.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            bords, _ = cv2.findContours(nu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            sortie += [Trace(t.mot, t.rang, (Contour((), b[:, 0] + np.array([f[0] + 0.5, f[1] + 0.5])),), 0.0, DETACHE)
                       for b in bords if cv2.contourArea(b) >= 200 and max(cv2.boundingRect(b)[2:]) <= PETIT]
    return sortie


def _centre(t):
    x0, y0, x1, y1 = t.boite
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2])


def _prendre(notes):
    """Couples (note, signe, tache, ...) retenus du meilleur au moins bon, chacun une seule fois."""
    pris_n, pris_c, retenus = set(), set(), []
    for e in sorted(notes, key=lambda e: -e[0]):
        if e[1] not in pris_n and e[2] not in pris_c:
            pris_n.add(e[1])
            pris_c.add(e[2])
            retenus.append(e)
    return retenus


def apparier(img, traces, cadres=()):
    """Copie de `traces` où les petits signes mal posés rejoignent la tache d'encre libre la plus ressemblante.

    `cadres` : carrés d'arrêt ; un signe y est réduit et ses déliés s'y perdent, on y est moins exigeant sur la forme."""
    traces, libres = list(traces), taches(img)
    ctache = np.array([[c[0] + c[2] / 2, c[1] + c[3] / 2] for c in libres]).reshape(-1, 2)

    # 1. ce qui est déjà bien posé garde son encre
    notes = []
    for n, t in enumerate(traces):
        proches = np.flatnonzero(np.abs(ctache - _centre(t)).max(1) < 40).tolist() if _petit(t) else []
        notes += [(v, n, k) for k in proches if (v := _iou_en_place(t, libres[k])) >= PARTIEL]
    bons = _prendre([e for e in notes if e[0] >= RECONNU])
    places, prises = {e[1] for e in bons}, {e[2] for e in bons}
    # une lettre qui porte un signe soudé (hamza sur alif) recouvre moins bien l'encre de la lettre seule
    bons += _prendre([e for e in notes if e[1] not in places and e[2] not in prises and _taille(traces[e[1]]) >= TAILLE_LETTRE
                      and barre(traces[e[1]].contours[0].pts) is None])
    places, prises, fixes = {e[1] for e in bons}, {e[2] for e in bons}, len(traces)

    # 2. le reste cherche, parmi les taches libres, une forme semblable
    traces += detaches(img, traces, libres, {e[1]: e[2] for e in bons})
    notes = []
    for n, t in enumerate(traces):
        if n in places or not _petit(t):
            continue
        distances = np.hypot(*(ctache - _centre(t)).T)
        for k in np.flatnonzero(distances <= PORTEE).tolist():
            if k in prises:
                continue
            c, d = libres[k], float(distances[k])
            reduit = any(x <= ctache[k, 0] <= x + l and y <= ctache[k, 1] <= y + h for x, y, l, h, _ in cadres)
            v, tourne = ressemblance(t, c, ETIREMENT_REDUIT if reduit else ETIREMENT)
            seuil = SEMBLABLE_REDUIT if reduit else SEMBLABLE
            if v >= seuil and (_taille(t) < TAILLE_LETTRE or barre(t.contours[0].pts) is not None or v >= LETTRE_SEMBLABLE):
                notes.append((v - 0.001 * d - 0.15 * abs(np.log(_taille(t) / max(c[2:4]))), n, k, tourne, v))
    deplaces = _prendre(notes)
    for _, n, k, tourne, v in deplaces:
        t = _poser(traces[n], libres[k], tourne, v)
        traces[n] = t if n < fixes else Trace(t.mot, t.rang, t.contours, t.iou, DETACHE)
    trouves = {e[1] for e in deplaces}
    return [t for n, t in enumerate(traces) if n < fixes or n in trouves]       # une partie détachée non retrouvée ne compte pas
