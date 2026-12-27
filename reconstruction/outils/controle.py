"""Contrôle croisé : la police V1 (texte de référence) contre l'encre tracée."""
import cv2
import numpy as np
from appariement import barre
from morceaux import fenetre, masque

COUVERTURE_MIN = 0.55
COUVERTURE_TRAIT = 0.42  # idem pour une fatha ou une kasra : trait mince, vite décalé de quelques pixels
PARTAGE_MAX = 0.60       # part d'un morceau posée sur l'encre d'un autre
DEPLACEMENT_MAX = 25.0   # px
GRILLE = 40
LETTRE_MIN = 60          # px : largeur d'une lettre susceptible d'être allongée
BORD_DROIT, NIVEAU = 40, 45      # px
MEME_PLACE = 12          # px : écart maximal des boîtes d'un morceau de police bien posé sur sa lettre
ALLONGEMENT = 4.0
FORME_ETIREE = 0.42


def masque_page(contours_par_trace, forme, k=2):
    m = np.zeros(forme, np.uint8)
    for cs in contours_par_trace:
        f = fenetre(cs, 3, forme)
        v = m[f[1]:f[3], f[0]:f[2]]
        np.maximum(v, masque(cs, f, k), out=v)
    return m


def manquants(traces_police, encre):
    """Morceaux attendus par la police mais (presque) absents du tracé."""
    out = []
    for t in traces_police:
        f = fenetre(t.contours, 2, encre.shape)
        m = masque(t.contours, f, 2) > 127
        r = float((encre[f[1]:f[3], f[0]:f[2]] > 127)[m].mean()) if m.any() else 0.0
        if r < (COUVERTURE_TRAIT if len(t.contours) == 1 and barre(t.contours[0].pts) is not None else COUVERTURE_MIN):
            out.append((t.mot, t.rang, round(r, 2), tuple(int(v) for v in t.boite)))
    return out


def partages(traces_police, forme):
    """Morceaux posés sur l'encre d'un autre : un point absent ne doit pas « emprunter » une lettre."""
    out, vus = [], np.zeros(forme, np.int32)
    ordre = sorted(range(len(traces_police)), key=lambda i: -np.prod(np.subtract(traces_police[i].boite[2:], traces_police[i].boite[:2])))
    for i in ordre:
        t = traces_police[i]
        f = fenetre(t.contours, 1, forme)
        m = masque(t.contours, f, 2) > 127
        v = vus[f[1]:f[3], f[0]:f[2]]
        r = float((v[m] > 0).mean()) if m.any() else 1.0
        if r > PARTAGE_MAX:
            out.append((t.mot, t.rang, round(r, 2), tuple(int(b) for b in t.boite)))
        v[m] = i + 1
    return out


def deplaces(poses):
    """Morceaux trouvés loin de leur place théorique (déplacés par l'éditeur, ou mal appariés)."""
    out = []
    for i, p in enumerate(poses):
        if not p.decalages:
            continue
        d = np.array(p.decalages)
        ecart = np.hypot(*(d - np.median(d, 0)).T)
        out += [(i, k, round(float(e), 1)) for k, e in enumerate(ecart) if e > DEPLACEMENT_MAX]
    return out


def inattendus(lettres, police, autorisees):
    """Composantes tracées qu'aucun morceau de police ni zone autorisée n'explique."""
    pres = cv2.dilate(police, np.ones((9, 9), np.uint8)) > 127
    out = []
    for n, t in enumerate(lettres):
        x0, y0, x1, y1 = t.boite
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in autorisees):
            continue
        f = fenetre(t.contours, 1, police.shape)
        m = masque(t.contours, f, 2) > 127
        r = float(pres[f[1]:f[3], f[0]:f[2]][m].mean()) if m.any() else 0.0
        if r < COUVERTURE_MIN:
            out.append((n, round(r, 2), (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), int(m.sum())))
    return out


def _etire(t):
    """Forme ramenée à une grille carrée, largeur et hauteur séparément."""
    x0, y0, x1, y1 = fenetre(t.contours, 0, (10 ** 6, 10 ** 6))
    m = masque(t.contours, (x0, y0, x1, y1), 2)
    return cv2.resize(m, (GRILLE, GRILLE), interpolation=cv2.INTER_AREA) > 100


def meme_lettre(a, b):
    """Vrai si b est la lettre a, plus longue ou plus courte : même bord droit, même niveau, même forme une fois ramenée à la même largeur."""
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a.boite, b.boite
    if len(a.contours) == len(b.contours) == 1 and None not in (barre(a.contours[0].pts), barre(b.contours[0].pts)):
        return abs(ax1 - bx1) < BORD_DROIT and abs(ay0 - by0) < NIVEAU            # fatha étirée : même extrémité haute
    la, lb, ha, hb = ax1 - ax0, bx1 - bx0, ay1 - ay0, by1 - by0
    if min(la, lb) < LETTRE_MIN or abs(ax1 - bx1) > BORD_DROIT or abs((ay0 + ay1) - (by0 + by1)) > 2 * NIVEAU:
        return False
    if not 1 / ALLONGEMENT < la / lb < ALLONGEMENT or not 0.5 < ha / hb < 2.0:
        return False
    p, q = _etire(a), _etire(b)
    return float((p & q).sum() / max(1, (p | q).sum())) > FORME_ETIREE


def _boites(traces):
    """Boîtes des morceaux, une par ligne : calculées une seule fois."""
    return np.array([t.boite for t in traces], float).reshape(-1, 4)


def _meme_place(a, b):
    """Pour chaque boîte de a, vrai si une boîte de b occupe la même place."""
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    return (np.abs(a[:, None] - b[None]).max(2) < MEME_PLACE).any(1)


def allongees(police, lettres, absents, inattendus_):
    """Lettres imprimées plus longues ou plus courtes que dans la police : (couples, absents restants, inattendus restants).

    Une lettre qui a déjà son morceau de police ne peut pas en excuser un autre."""
    par_rang = {(t.mot, t.rang): t for t in police}
    b_lettres, b_police = _boites(lettres), _boites(police)
    libres = np.flatnonzero((b_lettres[:, 2] - b_lettres[:, 0] >= LETTRE_MIN) & ~_meme_place(b_lettres, b_police)).tolist()
    couples, restants, pris = [], [], set()
    for a in absents:
        n = next((n for n in libres if n not in pris and meme_lettre(par_rang[a[0], a[1]], lettres[n])), None)
        if n is None:
            restants.append(a)
            continue
        pris.add(n)
        couples.append((a[0], a[1], tuple(int(v) for v in lettres[n].boite)))
    surprises, servis = [], {(m, r) for m, r, _ in couples}
    for i in inattendus_:
        if i[0] in pris:
            continue
        t = next((t for n, t in enumerate(police) if (t.mot, t.rang) not in servis and i[0] in libres and meme_lettre(t, lettres[i[0]])
                  and not _meme_place(b_police[n:n + 1], b_lettres)[0]), None)
        if t is None:
            surprises.append(i)
        else:
            servis.add((t.mot, t.rang))
            couples.append((t.mot, t.rang, tuple(int(v) for v in lettres[i[0]].boite)))
    return couples, restants, surprises
