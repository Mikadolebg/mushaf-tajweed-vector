"""Contrôle d'une page dessinée par la police de référence (QPC V1) : chaque lettre, point et signe attendu doit avoir son encre, et réciproquement.

python controler.py N"""
import gzip
import json
import pickle
import sys
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import reconstruire as R                                              # noqa: E402
from appariement import DETACHE, apparier, barre                                 # noqa: E402
from calage import ECHELLE, affiner_page, genre, placer                        # noqa: E402
from canaux import mini                                               # noqa: E402
from controle import allongees, deplaces, inattendus, manquants, masque_page, partages  # noqa: E402
from glyphes import Contour, amincir, dedoubler                       # noqa: E402
from morceaux import (IOU_BON, Trace, en_page, fenetre, iou, masque, raccourcir,  # noqa: E402
                      reduire_dans, transformer)
from priorite import discret                                          # noqa: E402
from reconstruire import composantes, sans_rosettes                   # noqa: E402
from soudures import separer                                          # noqa: E402

FINESSE = 14            # unités retirées de chaque bord pour retrouver la graisse imprimée
TAILLE_MIN = 110        # unités : en dessous, éclat parasite de la police (le plus petit point en fait 190)
SIGNES = RACINE / "modeles" / "signes.npz"        # construire_signes.py
PORTEE_SIGNE, SIGNE_MIN = 330, 0.42      # px, recouvrement
LIAISON_MIN = 95        # px : largeur minimale d'une lettre dont la liaison peut être allongée ou raccourcie
MOT_RECONNU = 0.5       # recouvrement moyen des morceaux d'un mot
PORTEE = 110            # px : déplacement maximal d'un signe par l'éditeur
BASMALA_MIN, MIHRAB_MIN = 0.6, 0.62       # ressemblance avec le modèle


def ajuster_mot(img, i, pose):
    if pose.genre != "mot":
        return []
    groupes = [g for g in en_page(pose) if max(np.ptp(g[0].pts, 0)) > TAILLE_MIN * pose.sy]
    sortie = []
    for k, g in enumerate(groupes):
        f = fenetre(g, 12, img.shape)
        z = img[f[1]:f[3], f[0]:f[2]].copy()
        m = masque(g, f)
        for j, h in enumerate(groupes):
            if j != k:
                z[(masque(h, f, 2) > 127) & (m < 128)] = 0
        v, note = iou(m, z), ""
        if v < IOU_BON and np.ptp(g[0].pts[:, 0]) > LIAISON_MIN and barre(g[0].pts) is None:
            v2, g2, info = raccourcir(g, img)
            if info and (v2 > v + 0.15 or v2 >= IOU_BON):       # une lettre soudée à une autre ne se corrige pas ainsi
                g, v, note = g2, v2, "liaison ajustée"
        sortie.append(Trace(i, k, g, v, note))
    return sortie


def _douteux(img, traces):
    """Rangs des morceaux sans encre propre : absents, ou posés sur l'encre d'un autre."""
    absents = {(m, r) for m, r, *_ in manquants(traces, img)}
    doubles = {(m, r) for m, r, *_ in partages(traces, img.shape)}
    return [n for n, t in enumerate(traces) if (t.mot, t.rang) in absents | doubles]


def _encre_libre(img, traces, sauf, cadres=()):
    """Encre qu'aucun morceau sûr n'explique ; intérieur et filets des carrés retirés."""
    m = masque_page([t.contours for n, t in enumerate(traces) if n not in sauf], img.shape)
    libre = np.where(cv2.dilate(m, np.ones((5, 5), np.uint8)) > 127, 0, img).astype(np.uint8)
    for x, y, l, h, e in cadres:
        libre[y - e - 2:y + h + e + 2, x - e - 2:x + l + e + 2] = 0
    return libre


def seconde_chance(img, traces, cadres):
    """Cherche plus loin, dans l'encre encore libre, les morceaux douteux : une encre ne sert qu'une fois."""
    traces, doute = list(traces), _douteux(img, traces)
    if not doute:
        return traces
    libre = _encre_libre(img, traces, set(doute), cadres)
    essais = []
    for n in doute:
        t = traces[n]
        x0, y0, x1, y1 = fenetre(t.contours, 2, img.shape)
        gab = masque(t.contours, (x0, y0, x1, y1), 2)
        a, b = max(0, x0 - PORTEE), max(0, y0 - PORTEE)
        z = libre[b:y1 + PORTEE, a:x1 + PORTEE]
        r = cv2.matchTemplate(z, gab, cv2.TM_CCOEFF_NORMED)
        yy, xx = np.indices(r.shape)
        r = r - 0.0015 * np.hypot(xx - (x0 - a), yy - (y0 - b))
        _, v, _, q = cv2.minMaxLoc(r)
        essais.append((v, n, q[0] + a - x0, q[1] + b - y0))
    for v, n, dx, dy in sorted(essais, reverse=True):
        t = traces[n]
        g = transformer(t.contours, lambda q: q + (dx, dy))
        f = fenetre(g, 3, img.shape)
        m = masque(g, f, 2) > 127
        z = libre[f[1]:f[3], f[0]:f[2]]
        if v > 0.45 and (z > 127)[m].mean() > 0.6:
            traces[n] = Trace(t.mot, t.rang, g, iou(m.astype(np.uint8) * 255, z), "retrouvé à (%d, %d)" % (dx, dy))
            z[cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
    return traces


def signes_des_carres(rgb, img, traces, cadres):
    """Signes que l'éditeur a réduits dans un carré : au plus un morceau par signe dessiné, le plus ressemblant."""
    sombre, traces = 255 - mini(rgb), list(traces)
    doute = set(_douteux(_encre_libre(img, [], set(), cadres), traces))     # sans encre hors des carrés
    for x, y, l, h, _ in cadres:
        z = sombre.copy()
        places = len(composantes(sombre[y + 2:y + h - 2, x + 2:x + l - 2] > 45, 25))
        for _ in range(places):
            essais = []
            for n in doute:
                bx = traces[n].boite
                cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                if abs(cx - x - l / 2) < 110 and abs(cy - y - h / 2) < 110:
                    essais.append((*reduire_dans(traces[n].contours, z, (x + 1, y + 1, l - 2, h - 2)), n))
            essais = [e for e in essais if e[1] is not None]
            if not essais:
                break
            v, g, n = max(essais, key=lambda e: e[0])
            if v < 0.33:
                break
            traces[n] = Trace(traces[n].mot, traces[n].rang, g, v, "signe réduit")
            doute.discard(n)
            f = fenetre(g, 3, img.shape)
            z[f[1]:f[3], f[0]:f[2]][cv2.dilate(masque(g, f), np.ones((5, 5), np.uint8)) > 60] = 0
    return traces


def reste(img, traces, cadres):
    """Encre non expliquée par les lettres de la police ni les filets des carrés."""
    m = masque_page([t.contours for t in traces], img.shape)
    r = (img > 127) & ~(cv2.dilate(m, np.ones((9, 9), np.uint8)) > 127)
    for x, y, l, h, e in cadres:
        r[y - e - 3:y + h + e + 3, x - e - 3:x + l + e + 3] = False
    return r


def poser_signes(poses, restes, img):
    """Signes d'arrêt : chaque glyphe rejoint le groupe d'encre libre de même taille et de même forme, près de la fin de son mot."""
    libres = []
    for k in (9, 5):                    # le point du jîm rejoint son corps ; plus serré, un signe se détache de la fatha voisine
        m = cv2.dilate(restes.astype(np.uint8), np.ones((k, k), np.uint8))
        q = k // 2
        libres += [(x + q, y + q, l - 2 * q, h - 2 * q) for x, y, l, h, _ in composantes(m, 200) if l - 2 * q < 130 and h - 2 * q < 130]
    libres = sorted(set(libres))
    signes, essais = {}, []
    for i, p in enumerate(poses):
        if p.genre != "signe":
            continue
        g = [c for mo in p.mot.morceaux for c in mo]
        q = np.vstack([c.pts for c in g])
        o, t = q.min(0), np.ptp(q, 0)
        signes[i] = (i, p.ligne + 1, [int(v) for v in t], len(g))      # taille et nombre de contours : identifie le signe
        prec = next((poses[j] for j in range(i - 1, -1, -1) if poses[j].genre == "mot"), None)
        gauche, haut = (prec.tx + prec.mot.boite[0] * prec.sx if prec else 3400), p.base - 215
        for k, (x, y, l, h) in enumerate(libres):
            d = np.hypot(x + l / 2 - gauche, y + h / 2 - haut)
            if d > PORTEE_SIGNE or not all(0.6 < a / (b * ECHELLE) < 1.6 for a, b in ((l, t[0]), (h, t[1]))):
                continue
            z = transformer(g, lambda a: np.stack([x + (a[:, 0] - o[0]) * l / t[0], y + h - (a[:, 1] - o[1]) * h / t[1]], 1))
            f = fenetre(z, 6, img.shape)
            v = iou(masque(z, f), img[f[1]:f[3], f[0]:f[2]])
            if v > SIGNE_MIN:
                essais.append((v - 0.0008 * d, i, k, Trace(i, 0, z, v, "signe d'arrêt")))
    sortie, pris = {}, set()
    for _, i, k, t in sorted(essais, key=lambda e: -e[0]):
        if i not in sortie and k not in pris:
            sortie[i] = t
            pris.add(k)
    return list(sortie.values()), [v for i, v in signes.items() if i not in sortie], [c for k, c in enumerate(libres) if k not in pris]


def autres_signes(img, libres):
    """[((x0, y0, x1, y1), type)] : signes d'arrêt que l'éditeur imprime à la place d'un autre, reconnus par leur forme."""
    z, sortie = np.load(SIGNES), []
    cote = z["gabarits"].shape[1]
    for x, y, l, h in libres:
        m = cv2.resize(img[y:y + h, x:x + l], (cote - 4, cote - 4), interpolation=cv2.INTER_AREA) > 100
        m = np.pad(m, 2)
        notes = [(float((m & g).sum() / max(1, (m | g).sum())), k) for k, (g, r, t) in enumerate(zip(z["gabarits"], z["rapports"], z["tailles"]))
                 if abs(np.log(l / h / r)) < 0.35 and 0.6 < l / (t[0] * ECHELLE) < 1.6]
        if notes and max(notes)[0] > SIGNE_MIN:
            sortie.append(((x, y, x + l, y + h), int(max(notes)[1])))
    return sortie


def police_de_page(numero):
    return [dedoubler(m) for m in pickle.loads((RACINE / "cache-polices" / f"p{numero:03d}.pkl").read_bytes())]


def controler(rgb, img, mots, zone, cadres, med, ouvertures):
    """Pose la police sur la page : (poses, morceaux attendus, signes, signes introuvables, autres signes imprimés)."""
    texte = sans_rosettes(img, img, med)
    poses = affiner_page(texte, placer(texte, [amincir(m, FINESSE) for m in mots], [genre(m) for m in mots], [q[:2] for q in med], (zone[0] + 15, zone[2] - 35), ouvertures))
    police = [t for i, p in enumerate(poses) for t in ajuster_mot(texte, i, p)]
    police = signes_des_carres(rgb, texte, apparier(texte, seconde_chance(texte, police, cadres), cadres), cadres)
    douteux = set(_douteux(texte, police))                  # un signe égaré sur un signe d'arrêt ne doit pas le masquer
    surs = [t for n, t in enumerate(police) if n not in douteux]
    signes, introuvables, libres = poser_signes(poses, reste(texte, surs, cadres), img)
    return poses, police, signes, introuvables, autres_signes(img, libres)


def trouver_modele(img, modele, zone, seuil):
    """[(x0, y0, x1, y1)] où l'encre ressemble au modèle (réduit au quart), de haut en bas."""
    petit = cv2.resize(img[zone[1]:zone[3], zone[0]:zone[2]], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, l = modele.shape
    r = cv2.matchTemplate(petit, modele, cv2.TM_CCOEFF_NORMED)
    z = []
    while True:
        _, v, _, (x, y) = cv2.minMaxLoc(r)
        if v < seuil:
            return sorted(z, key=lambda b: b[1])
        z.append((zone[0] + 4 * x - 8, zone[1] + 4 * y - 8, zone[0] + 4 * (x + l) + 8, zone[1] + 4 * (y + h) + 8))
        r[max(0, y - h):y + h, max(0, x - l):x + l] = -1


def dans(boite, zones, marge=0):
    cx, cy = (boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2
    return any(a - marge <= cx <= c + marge and b - marge <= cy <= d + marge for a, b, c, d in zones)


def est_trait(boite):
    """Trait horizontal au-dessus des mots de la prosternation."""
    l, h = boite[2] - boite[0], boite[3] - boite[1]
    return l > 90 and h < 22 and l > 6 * h


def mal_reconnus(poses, police):
    """Mots dont la majorité des morceaux recouvre mal l'encre : calage probablement faux."""
    notes = {}
    for t in police:
        notes.setdefault(t.mot, []).append((t.iou, np.ptp(t.contours[0].pts, 0).max()))
    r = {i: float(np.average([a for a, _ in v], weights=[b for _, b in v])) for i, v in notes.items()}
    return [(i, poses[i].ligne + 1, round(v, 2)) for i, v in r.items() if v < MOT_RECONNU]


def lettres_tracees(numero):
    """Lettres du dessin, relues depuis le disque."""
    brut = pickle.loads(gzip.decompress(R.fichiers(numero)[2].read_bytes()))
    return [Trace(-1, n, tuple(Contour((), p.astype(np.float64)) for p in cs), 1.0) for n, cs in enumerate(brut)]


def signes_soudes(lettres, paires):
    """Paires de signes distincts dans l'original que le dessin réunit en une seule tache."""
    def dedans(t, p):
        x0, y0, x1, y1 = t.boite
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and cv2.pointPolygonTest(t.contours[0].pts.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0

    return [[*a, *b] for a, b in paires if any(dedans(t, a) and dedans(t, b) for t in lettres)]


def controler_page(page):
    """(anomalies, informations) ; toute anomalie exige un examen."""
    modele, p = dict(np.load(R.MODELES)), page
    lettres = lettres_tracees(p.numero)
    paires = R.paires_a_separer(p.numero)
    _, touchent = separer(R.champ_lettres(p), paires)                           # leurs encres se rejoignent à l'impression : les séparer serait une faute
    ouvertures = trouver_modele(p.img, modele["basmala"], p.zone, BASMALA_MIN)
    mihrabs = trouver_modele(p.img, modele["mihrab"], p.zone, MIHRAB_MIN)      # signe de prosternation, propre à l'éditeur
    img = np.where(R.sans_filets(p.champ, p.rgb, p.cadres) > 0.5, 255, 0).astype(np.uint8)      # un filet de carré ne soude plus deux signes
    poses, police, signes, introuvables, autres = controler(p.rgb, img, police_de_page(p.numero), p.zone, p.cadres, p.med, [(b[1], b[3]) for b in ouvertures])

    R.fichiers(p.numero)[2].with_suffix(".police").write_bytes(gzip.compress(pickle.dumps(      # pour l'examen des alertes
        [(t.mot, t.rang, t.note, [c.pts.astype(np.float32) for c in t.contours]) for t in police + signes]), 3))

    # le mihrab et le trait de la prosternation n'ont pas le même dessin dans la police : comptés à part
    police = [t for t in police if not (dans(t.boite, mihrabs, 40) or est_trait(t.boite))]
    traits = [t.boite for t in lettres if est_trait(t.boite)]
    m_police, m_lettres = (masque_page([t.contours for t in ts], p.img.shape) for ts in (police + signes, lettres))
    connus = [(x, y, x + l, y + h) for x, y, l, h, _ in p.cadres] + [t.boite for t in signes] + [b for b, _ in autres] + ouvertures + mihrabs + traits
    attendus = {g: sum(q.genre == g for q in poses) for g in ("mot", "medaillon", "signe")}
    longues, absents, surprises = allongees(police + signes, lettres, manquants(police + signes, m_lettres), inattendus(lettres, m_police, connus))
    anomalies = {
        "attendus_mais_absents": absents,
        "poses_sur_l_encre_d_un_autre": partages([t for t in police if t.note not in ("signe réduit", DETACHE)], p.img.shape),
        "presents_mais_inattendus": surprises,
        "decomptes": [f"médaillons {len(p.med)}/{attendus['medaillon']}"] if len(p.med) != attendus["medaillon"] else [],
        "medaillons_non_retrouves": [i for i, q in enumerate(poses) if q.genre == "medaillon" and q.score == -2],
        "mots_mal_reconnus": mal_reconnus(poses, police),
        "signes_soudes": signes_soudes(lettres, [q for q in paires if q not in touchent]),
    }
    return {k: v for k, v in anomalies.items() if v}, {
        "mots": attendus["mot"], "morceaux_police": len(police), "signes": len(signes), "basmalas": ouvertures, "mihrabs": mihrabs,
        "traits": traits, "signes_non_imprimes": introuvables, "signes_differents": autres, "lettres_allongees": longues, "deplaces": deplaces(poses),
        "ajustes": [(t.mot, t.rang, round(t.iou, 2), t.note) for t in police if t.note]}


if __name__ == "__main__":
    discret()
    anomalies, informations = controler_page(R.preparer(int(sys.argv[1])))
    for titre, contenu in (("INFORMATIONS", informations), ("ANOMALIES", anomalies or "aucune")):
        print(titre, ":", json.dumps(contenu, ensure_ascii=False, default=lambda v: v.item()))
    sys.exit(2 if anomalies else 0)
