"""Calage des mots de la police V1 sur l'image d'une page."""
from dataclasses import dataclass, replace
import cv2
import numpy as np
from glyphes import Mot, dessiner

ECHELLES = tuple(np.arange(0.100, 0.1301, 0.003))
INTERLIGNE = 337.5          # px entre deux lignes de base
ECHELLE = 0.1094            # px par unité de police
REDUC = 4
AVANCE_SIGNE = 300
HAUT_SIGNE = 900            # unités : bas d'un signe d'arrêt
SEUIL_MORCEAU = 0.75
PENALITE = 0.004
PENALITE_LOIN = 0.00004     # par px d'éloignement de la place attendue
NOTE_SURE = 0.75
NOTE_DOUTEUSE = 0.62
NOTE_DECALEE = 0.72         # moyenne d'une ligne en dessous de laquelle la lecture est sans doute décalée
DECALAGE_MAX = 4            # mots
JEU_BASE = 40               # px : incertitude sur la ligne de base mesurée
MARGE_MOT = 330             # px : plus grand blanc d'arrêt entre deux mots
MINI_COLONNES = 5           # colonnes de 4 px : en dessous, la ligne est finie
LARGEUR_ROSETTE, ROSETTE_H = 213, 277
ROSETTE_CENTRE = 42         # le centre du médaillon est au-dessus de la ligne de base, px


@dataclass(frozen=True)
class Pose:
    mot: Mot
    genre: str              # 'mot' | 'signe' | 'medaillon'
    ligne: int
    sx: float
    sy: float
    tx: float
    ty: float
    score: float
    decalages: tuple = ()   # (dx,dy) par morceau
    recouvrements: tuple = ()
    base: float = 0.0       # ligne de base mesurée, px


def genre(mot):
    """'mot', 'signe' (d'arrêt) ou 'medaillon' ; à appeler sur le glyphe d'origine, avant amincissement.

    Contrôle : les pages 3 à 604 doivent compter 6224 médaillons (6236 versets moins les 12 des pages 1 et 2)."""
    if mot.avance < AVANCE_SIGNE or mot.boite[1] > HAUT_SIGNE:      # petit, ou suspendu au-dessus de la ligne
        return "signe"
    tailles = [np.ptp(g[0].pts, 0) for g in mot.morceaux]
    for l, h in tailles:                    # l'anneau et sa pièce intérieure ont des proportions constantes
        if l > 1300 and abs(l / h - 0.858) < 0.012 and any(abs(a / l - 1.402) < 0.02 and abs(b / h - 0.794) < 0.02 for a, b in tailles):
            return "medaillon"
    x0, y0, x1, y1 = mot.boite              # variantes où l'anneau est découpé autrement : mêmes hauteurs, à l'unité près
    if abs(y0 + 574) <= 2 and abs(y1 - 1785) <= 2 and 2350 < x1 - x0 < 2600:
        return "medaillon"
    return "mot"


def _contours(mot):
    return [c for g in mot.morceaux for c in g]


def _gabarit(mot, sx, sy, reduc=1, k=4):
    x0, y0, x1, y1 = mot.boite
    sx, sy = sx / reduc, sy / reduc
    t = (int((y1 - y0) * sy) + 5, int((x1 - x0) * sx) + 5)
    return dessiner(_contours(mot), sx, sy, 2 - x0 * sx, 2 + y1 * sy, t, k)


def _chercher(img, gab, x0, x1, y0, y1):
    """Meilleure position du coin haut-gauche dans la fenêtre donnée."""
    h, w = gab.shape
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    zone = img[y0:int(y1) + h, x0:int(x1) + w]
    if zone.shape[0] < h or zone.shape[1] < w:
        return -1.0, 0, 0
    r = cv2.matchTemplate(zone, gab, cv2.TM_CCOEFF_NORMED)
    _, v, _, p = cv2.minMaxLoc(r)
    return float(v), p[0] + x0, p[1] + y0


def _essayer(petit, mot, droite, base, limite, echelles):
    """Cherche le mot juste à gauche de `droite`, sans dépasser `limite` ; le plus proche l'emporte à ressemblance égale."""
    d, meilleur = JEU_BASE / REDUC, (-1.0, droite, base, ECHELLE)
    for e in echelles:
        gab = _gabarit(mot, e, e, REDUC, 2)
        xg = droite / REDUC - gab.shape[1]
        haut = (base - mot.boite[3] * e) / REDUC
        gauche = min(xg, max(limite / REDUC - 6, xg - MARGE_MOT / REDUC))
        v, x, y = _chercher(petit, gab, gauche, xg + 40 / REDUC, haut - d, haut + d)
        if v > 0:
            v -= PENALITE_LOIN * max(0.0, xg - x) * REDUC
        if v > meilleur[0]:
            meilleur = (v, x * REDUC, y * REDUC, e)
    return meilleur


class _Ligne:
    """Ce que l'image montre sur une ligne : colonnes d'encre du corps des lettres, et médaillons."""

    def __init__(self, petit, base, med):
        z = petit[max(0, int((base - 105) / REDUC)):int((base + 12) / REDUC)] > 127
        self.colonnes = np.flatnonzero(z.sum(0) >= 2) * REDUC
        self.base = base
        self.med = sorted((x for x, y in med if abs(y + ROSETTE_H / 2 - (base - ROSETTE_CENTRE)) < INTERLIGNE / 2), reverse=True)

    def encre(self, a, b):
        """Nombre de colonnes (x4 px) encrées entre a et b."""
        return int(((self.colonnes >= a) & (self.colonnes < b)).sum()) if b > a else 0

    def depart(self, droite, limite):
        """Bord droit de la première encre à gauche de `droite`."""
        c = self.colonnes[(self.colonnes < droite) & (self.colonnes > limite)]
        return int(c.max()) + REDUC if len(c) else droite


def _poser_suite(petit, l, mots, bords, echelles):
    """Pose une suite de (rang, mot, genre) sur une ligne, de droite à gauche : [(rang, note, x, y, échelle)].

    S'arrête quand la ligne n'a plus ni encre ni médaillon. `echelles` : une seule valeur = échelle imposée."""
    gauche, droit = bords
    droite, vues, out = droit + 30, [], []
    for rang, mot, g in mots:
        if g == "signe":
            out.append((rang, None, 0, 0, 0)); continue
        m = [x for x in l.med if x < droite - 20]
        if l.encre(gauche - 10, droite - 10) <= MINI_COLONNES and not m:
            break
        if g == "medaillon":
            droite = m[0] if m else droite
            out.append((rang, None, droite if m else -1, 0, 0)); continue
        limite = m[0] + LARGEUR_ROSETTE if m else gauche - 10
        if m and l.encre(limite, droite - 10) <= MINI_COLONNES:     # le mot est déjà derrière ce médaillon
            droite, limite = m[0], (m[1] + LARGEUR_ROSETTE if len(m) > 1 else gauche - 10)
        if len(echelles) > 1 and len(vues) > 1:
            e = float(np.median(vues))
            essais = (e - 0.002, e, e + 0.002)
        else:
            essais = echelles
        v, x, y, e = _essayer(petit, mot, droite if vues else l.depart(droite, limite - 20), l.base, limite, essais)
        vues.append(e)
        out.append((rang, v, x, y, e))
        droite = x + 2
    return out


def lignes_de_base(petit, bords, exclus=()):
    """Ordonnées (px) des lignes de base, d'après l'encre : le trait de liaison des lettres fait un pic par ligne.

    `petit` : encre au quart, sans médaillons ; `exclus` : bandes (y0, y1) de basmala."""
    p = (petit[:, int(bords[0] / REDUC):int(bords[1] / REDUC)] > 127).sum(1).astype(np.float32)
    for a, b in exclus:
        p[int(a / REDUC):int(b / REDUC)] = 0
    # corps des lettres : 60 px au-dessus de la ligne de base
    n = 60 // REDUC
    corps = np.convolve(p, np.ones(n) / n, "full")[:len(p)]
    bases, seuil = [], 0.22 * float(np.sort(corps)[-len(corps) // 12])
    while True:
        y = int(corps.argmax())
        if corps[y] < seuil:
            return sorted(bases)
        bases.append(y * REDUC + 4)
        d = int(0.62 * INTERLIGNE / REDUC)
        corps[max(0, y - d):y + d] = 0


def _couper(petit, suivante, suite, debut, o, bords):
    """Retire de la fin de ligne les mots qui appartiennent à la suivante (un reste d'encre a pu les y attirer).

    Seuls les derniers mots mal reconnus peuvent partir ; la qualité de la ligne suivante tranche."""
    rangs = [j for j, (_, v, *_) in enumerate(o) if v is not None][-3:]
    if not rangs or min(o[j][1] for j in rangs) >= NOTE_DOUTEUSE:
        return o

    def valeur(c):
        q = _poser_suite(petit, suivante, suite[debut + c:], bords, ECHELLES)
        notes = [v for _, v, *_ in [*o[:c], *q] if v is not None]
        return float(np.mean(notes or [0]))
    coupes = [j for j in rangs if j and all(p[1] is not None or suite[p[0]][2] == "signe" for p in o[j:])]     # jamais avant un médaillon trouvé
    coupes = [c for c in coupes if all(p[1] is None or p[1] < NOTE_DOUTEUSE for p in o[c:])]       # un mot bien reconnu reste où il est
    if not coupes:
        return o
    v, c = max((valeur(c), c) for c in coupes)
    return o[:c] if v > valeur(len(o)) + 0.02 else o


def _poser_oublies(petit, l, num, oublies, suivants, bords):
    """Mots sautés en début de ligne : cherchés dans l'encre restée libre à droite du premier mot reconnu."""
    o = _poser_suite(petit, l, suivants, bords, ECHELLES)
    limite = next((x + (suivants[j][1].boite[2] - suivants[j][1].boite[0]) * e for j, (_, v, x, _, e) in enumerate(o) if v is not None), bords[0])
    sortie, droite = [], bords[1] + 30
    for _, m, g in oublies:
        if g != "mot":
            sortie.append(Pose(m, g, num, ECHELLE, ECHELLE, 0, 0, -1, base=l.base))
            continue
        v, x, y, e = _essayer(petit, m, l.depart(droite, limite - 20), l.base, limite - 20, ECHELLES)
        sortie.append(Pose(m, g, num, e, e, x - m.boite[0] * e, y + m.boite[3] * e, v, base=l.base))
        droite = x + 2
    return sortie


def placer(img, mots, genres, med, bords, exclus=()):
    """Place les mots dans l'ordre de lecture ; chaque médaillon recale la lecture.

    `exclus` : bandes (y0, y1) sans texte de la police (basmala). `Pose.base` est la ligne de base mesurée."""
    petit = cv2.resize(img, None, fx=1 / REDUC, fy=1 / REDUC, interpolation=cv2.INTER_AREA)
    lignes = [(i, _Ligne(petit, b, med)) for i, b in enumerate(lignes_de_base(petit, bords, exclus))]
    lignes = [(i, l) for i, l in lignes if l.med or l.encre(*bords) > MINI_COLONNES]
    suite = [(r, m, g) for r, (m, g) in enumerate(zip(mots, genres))]
    poses, debut = [], 0
    moyenne = lambda o: float(np.mean([v for _, v, *_ in o if v is not None] or [0]))
    for n, (num, l) in enumerate(lignes):
        o = _poser_suite(petit, l, suite[debut:], bords, ECHELLES)
        if n and moyenne(o) < NOTE_DECALEE:                 # la ligne précédente a pris un mot de trop, ou en a laissé
            essais = [(moyenne(_poser_suite(petit, l, suite[max(0, debut + k):], bords, ECHELLES)), -abs(k), k) for k in range(-DECALAGE_MAX, DECALAGE_MAX + 1)]
            v, _, k = max(essais)
            if k and v > max(NOTE_DECALEE, moyenne(o) + 0.08):
                if k < 0:
                    poses = poses[:k]                       # repris par cette ligne
                else:
                    poses += _poser_oublies(petit, l, num, suite[debut:debut + k], suite[debut + k:], bords)
                debut += k
                o = _poser_suite(petit, l, suite[debut:], bords, ECHELLES)
        notes = [v for _, v, *_ in o if v is not None]
        if notes and min(notes) < NOTE_SURE:            # échelle mal devinée : on impose la même à toute la ligne
            bonnes = [e for _, v, _, _, e in o if v is not None and v > NOTE_SURE]
            candidates = ([float(np.median(bonnes))] if bonnes else []) + list(ECHELLES)
            for e in candidates:
                q = _poser_suite(petit, l, suite[debut:], bords, (e,))
                if len(q) == len(o) and moyenne(q) > moyenne(o) + 0.01:       # le nombre de mots, lui, vient de l'encre
                    o = q
                if e == candidates[0] and bonnes and moyenne(o) > 0.86:
                    break
        if n + 1 < len(lignes):
            o = _couper(petit, lignes[n + 1][1], suite, debut, o, bords)
        for rang, v, x, y, e in o:
            mot, g = mots[rang], suite[rang][2]
            if v is None:
                poses.append(Pose(mot, g, num, ECHELLE, ECHELLE, x, 0, -2 if x == -1 else -1, base=l.base))
            else:
                poses.append(Pose(mot, g, num, e, e, x - mot.boite[0] * e, y + mot.boite[3] * e, v, base=l.base))
        debut += len(o)
        if debut >= len(suite):
            break
    fin = lignes[-1][0] if lignes else 0
    return poses + [Pose(m, g, fin, ECHELLE, ECHELLE, 0, 0, -2) for _, m, g in suite[debut:]]     # non placés : signalés


def affiner(demi, p):
    """Ajuste échelle et position sur l'image à demi-taille (descente par paliers)."""
    x0, _, _, y1 = p.mot.boite

    def note(sx, sy, tx, ty, rayon):
        gab = _gabarit(p.mot, sx, sy, 2, 2)
        x, y = (tx + x0 * sx) / 2 - 2, (ty - y1 * sy) / 2 - 2
        v, bx, by = _chercher(demi, gab, x - rayon, x + rayon, y - rayon, y + rayon)
        return v, sx, sy, (bx + 2) * 2 - x0 * sx, (by + 2) * 2 + y1 * sy
    m = note(p.sx, p.sy, p.tx, p.ty, 8)
    for pas in (0.04, 0.02, 0.01, 0.005):
        for _ in range(3):
            essais = [note(m[1] * (1 + a * pas), m[2] * (1 + b * pas), m[3], m[4], 3)
                      for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            meilleur = max(essais, key=lambda e: e[0])
            if meilleur[0] <= m[0]:
                break
            m = meilleur
    return replace(p, score=m[0], sx=m[1], sy=m[2], tx=m[3], ty=m[4])


def recaler_echelle_fixe(img, p, sx, sy, rayon=16):
    """Replace le mot avec l'échelle commune de sa ligne."""
    gab = _gabarit(p.mot, sx, sy)
    cx = p.tx + (p.mot.boite[0] + p.mot.boite[2]) / 2 * p.sx
    x = cx - (p.mot.boite[2] - p.mot.boite[0]) / 2 * sx - 2
    y = p.ty - p.mot.boite[3] * sy - 2
    v, bx, by = _chercher(img, gab, x - rayon, x + rayon, y - rayon, y + rayon)
    return replace(p, score=v, sx=sx, sy=sy, tx=bx + 2 - p.mot.boite[0] * sx, ty=by + 2 + p.mot.boite[3] * sy)


def affiner_page(img, poses):
    """Affinage libre, puis échelle commune par ligne, puis calage par morceau."""
    est_mot = lambda p: p.genre == "mot"
    demi = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    echelle, par_ligne = {}, {}
    for p in poses:
        if est_mot(p):
            par_ligne.setdefault(p.ligne, []).append(p)
    for l, ps in par_ligne.items():         # l'échelle d'une ligne se mesure sur ses mots larges et bien placés
        choix = sorted(ps, key=lambda p: -min(p.score, 0.85) * (p.mot.boite[2] - p.mot.boite[0]) ** 0.5)[:4]
        fins = [affiner(demi, p) for p in choix]
        echelle[l] = (float(np.median([p.sx for p in fins])), float(np.median([p.sy for p in fins])))

    def finir(p):
        sx, sy = echelle.get(p.ligne, (ECHELLE, ECHELLE))
        if not est_mot(p):
            return replace(p, sx=sx, sy=sy)
        q = recaler_echelle_fixe(img, p, sx, sy)
        if q.score < 0.80:                                      # mot élargi ou resserré par l'éditeur
            f = affiner(demi, replace(q))
            if abs(f.sx / sx - 1) < 0.06:
                r = recaler_echelle_fixe(img, f, f.sx, sy)
                q = r if r.score > q.score + 0.01 else q
        return caler_morceaux(img, q)
    return [finir(p) for p in poses]


def caler_morceaux(img, p):
    """Cale chaque lettre/point/signe séparément ; renvoie décalage et recouvrement."""
    dec, rec = [], []
    for groupe in p.mot.morceaux:
        d, r = _caler_un(img, p, groupe, 22)
        if r < SEUIL_MORCEAU:
            d2, r2 = _caler_un(img, p, groupe, 60)
            if r2 > r + 0.1:
                d, r = d2, r2
        dec.append(d); rec.append(r)
    return replace(p, decalages=tuple(dec), recouvrements=tuple(rec))


def _caler_un(img, p, groupe, rayon):
    seul = Mot(p.mot.code, p.mot.avance, (groupe,))
    x0, _, _, y1 = seul.boite
    gab = _gabarit(seul, p.sx, p.sy)
    fx, fy = p.tx + x0 * p.sx - 2, p.ty - y1 * p.sy - 2
    X, Y = int(round(fx)), int(round(fy))
    x_min, y_min = max(0, X - rayon), max(0, Y - rayon)
    z = img[y_min:Y + rayon + gab.shape[0], x_min:X + rayon + gab.shape[1]]
    if z.shape[0] < gab.shape[0] or z.shape[1] < gab.shape[1]:
        return (0.0, 0.0), 0.0
    r = cv2.matchTemplate(z, gab, cv2.TM_CCOEFF_NORMED)
    yy, xx = np.indices(r.shape)
    r = r - PENALITE * np.hypot(yy - (Y - y_min), xx - (X - x_min))   # à qualité égale, rester sur place
    _, _, _, q = cv2.minMaxLoc(r)
    cible = z[q[1]:q[1] + gab.shape[0], q[0]:q[0] + gab.shape[1]] > 127
    g = gab > 127
    return (q[0] + x_min - fx, q[1] + y_min - fy), float((cible & g).sum() / max(1, g.sum()))
