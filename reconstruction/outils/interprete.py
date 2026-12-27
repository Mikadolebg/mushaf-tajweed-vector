"""Relit une page d'un PDF produit ici et la rend exactement comme l'éditeur a rendu les siennes : 4 x 4 points par pixel d'origine, sans autre lissage.

Ne connaît que le fichier PDF : chemins, découpes, formes partagées et polices CFF incorporées. Tout opérateur inconnu est une erreur."""
import re
import zlib
from io import BytesIO
import numpy as np
from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import RecordingPen
from numba import njit
from arbre_pdf import _REF, ArbrePdf, _valeur
from comptes import COTE, GAMMA

FLECHE = 0.004          # px d'origine : écart toléré entre une courbe et ses cordes
JETON = re.compile(rb"<<|>>|<[0-9A-Fa-f]*>|/[^\s/<>\[\]()]+|[^\s/<>\[\]()]+|[\[\]]")
BLANC = (255, 255, 255)


@njit(cache=True)
def _aplatir(courbes, droites, fins, a, b, c, d, e, f):
    """Courbes (n, 4, 2) transformées -> (sommets, bornes des contours) ; `fins` : rang de fin de chaque contour."""
    total, nb = 0, np.empty(len(courbes), np.int64)
    q = np.empty_like(courbes)
    for i in range(len(courbes)):
        for k in range(4):
            x, y = courbes[i, k]
            q[i, k, 0], q[i, k, 1] = a * x + c * y + e, b * x + d * y + f
        u = 0.0
        for k2 in range(2):
            u = max(u, np.hypot(q[i, k2, 0] - 2 * q[i, k2 + 1, 0] + q[i, k2 + 2, 0], q[i, k2, 1] - 2 * q[i, k2 + 1, 1] + q[i, k2 + 2, 1]))
        nb[i] = 1 if droites[i] else min(200, max(1, int(np.ceil(np.sqrt(.75 * u / (FLECHE * COTE))))))
        total += nb[i]
    P, bornes, m, k = np.empty((total, 2)), np.zeros(len(fins) + 1, np.int64), 0, 0
    for i in range(len(courbes)):
        while k < len(fins) and i == fins[k]:
            k += 1
            bornes[k] = m
        for s in range(nb[i]):
            t = s / nb[i]
            u = 1 - t
            for z in range(2):
                P[m, z] = u * u * u * q[i, 0, z] + 3 * t * u * u * q[i, 1, z] + 3 * t * t * u * q[i, 2, z] + t * t * t * q[i, 3, z]
            m += 1
    while k < len(fins):
        k += 1
        bornes[k] = m
    return P, bornes


@njit(cache=True)
def _couvrir(P, bornes, x0, y0, l, h, paire):
    """Points de la grille intérieurs au chemin, dans la fenêtre."""
    m = np.zeros((h, l + 1), np.int32)
    for k in range(len(bornes) - 1):
        for i in range(bornes[k], bornes[k + 1]):
            j = i + 1 if i + 1 < bornes[k + 1] else bornes[k]
            xa, ya, xb, yb = P[i, 0] - x0, P[i, 1] - y0, P[j, 0] - x0, P[j, 1] - y0
            if ya == yb:
                continue
            s = 1
            if ya > yb:
                xa, ya, xb, yb, s = xb, yb, xa, ya, -1
            p = (xb - xa) / (yb - ya)
            for r in range(max(0, int(np.ceil(ya))), min(h, int(np.ceil(yb)))):
                m[r, min(max(int(np.ceil(xa + (r - ya) * p)), 0), l)] += s
    sortie = np.zeros((h, l), np.bool_)
    for r in range(h):
        v = 0
        for c in range(l):
            v += m[r, c]
            sortie[r, c] = v % 2 != 0 if paire else v != 0
    return sortie


@njit(cache=True)
def _moyenne(points, lineaire, h, l):
    """Moyenne des 16 points de chaque pixel, par canal, dans l'échelle où l'éditeur les additionne."""
    s = np.zeros((h, l, 3), np.float32)
    for r in range(points.shape[0]):
        for c in range(points.shape[1]):
            for k in range(3):
                s[r // COTE, c // COTE, k] += lineaire[points[r, c], k]
    return s / (COTE * COTE)


class Chemin:
    """Sous-chemins en construction, puis tableaux prêts à aplatir."""

    def __init__(self):
        self.c, self.droites, self.fins = [], [], []
        self.depart = self.p = None

    def aller(self, x, y):
        self.fermer()
        self.depart = self.p = (x, y)

    def ligne(self, x, y):
        self.c.append((self.p, self.p, (x, y), (x, y)))
        self.droites.append(True)
        self.p = (x, y)

    def courbe(self, a, b, q):
        self.c.append((self.p, a, b, q))
        self.droites.append(False)
        self.p = q

    def fermer(self):
        debut = self.fins[-1] if self.fins else 0
        if len(self.c) > debut:
            if self.p != self.depart:           # retour au départ, implicite dans un remplissage
                self.ligne(*self.depart)
            self.fins.append(len(self.c))
        self.p = self.depart

    def tableaux(self):
        self.fermer()
        if not self.c:
            return None
        return np.array(self.c, np.float64), np.array(self.droites), np.array(self.fins, np.int64)


def _composer(m, n):
    """Matrice « m puis n » (convention PDF)."""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F)


class Police:
    def __init__(self, donnees):
        jeu = CFFFontSet()
        jeu.decompile(BytesIO(donnees), None)
        self._t = jeu[jeu.fontNames[0]]
        self.matrice = tuple(self._t.FontMatrix)
        self._glyphes = {}

    def glyphe(self, nom):
        if nom not in self._glyphes:
            plume, c = RecordingPen(), Chemin()
            self._t.CharStrings[nom].draw(plume)
            for op, a in plume.value:
                if op == "moveTo":
                    c.aller(*a[0])
                elif op == "lineTo":
                    c.ligne(*a[0])
                elif op == "curveTo":
                    c.courbe(*a)
                elif op in ("closePath", "endPath"):
                    c.fermer()
                else:
                    raise ValueError(f"tracé de glyphe inconnu : {op}")
            self._glyphes[nom] = c.tableaux()
        return self._glyphes[nom]


class Livre:
    """PDF ouvert en lecture : pages, formes partagées (gardées), polices."""

    def __init__(self, fichier):
        self.pdf = ArbrePdf(fichier)
        self.pages = self.pdf.pages()
        self._formes = {}

    def _flux(self, num):
        d = self.pdf._dico(num)
        return zlib.decompress(self.pdf.flux(num, d))

    def _sous_dico(self, num, cle):
        ressources = self.pdf._resoudre(_valeur(self.pdf.objet(num), b"Resources")) or b""
        v = self.pdf._resoudre(_valeur(ressources, cle)) or b""
        return {m[1].decode("latin1"): int(m[2]) for m in re.finditer(rb"/(\w+)\s+(\d+)\s+0\s+R", v)}

    def police(self, num):
        d = self.pdf.objet(num)
        description = self.pdf.objet(int(_REF.match(_valeur(d, b"FontDescriptor"))[1]))
        noms = [x.decode("latin1") for x in re.findall(rb"/(g\d+)", _valeur(_valeur(d, b"Encoding"), b"Differences"))]
        return Police(self._flux(int(_REF.match(_valeur(description, b"FontFile3"))[1]))), noms

    def page(self, rang):
        """(opérations du contenu, formes, polices) de la page de rang 0, 1..."""
        num = self.pages[rang]
        formes = {}
        for nom, n in self._sous_dico(num, b"XObject").items():
            if n not in self._formes:
                boite = [float(v) for v in _valeur(self.pdf._dico(n), b"BBox")[1:-1].split()]
                jetons = JETON.findall(self._flux(n))
                self._formes[n] = boite, jetons, compiler(jetons)
            formes[nom] = self._formes[n]
        contenu = JETON.findall(self._flux(int(_REF.match(_valeur(self.pdf.objet(num), b"Contents"))[1])))
        return contenu, formes, {nom: self.police(n) for nom, n in self._sous_dico(num, b"Font").items()}


class Toile:
    """Image d'indices de couleur, un par point de la grille 4 x 4."""

    def __init__(self, h, l):
        self.h, self.l = h, l
        self.points = np.zeros((h * COTE, l * COTE), np.uint8)
        self.couleurs = [BLANC]
        self._aplatis = {}

    def couverture(self, tableaux, m, paire, cle=None):
        """(x0, y0, masque) du chemin dans la toile, ou None."""
        P, bornes = _aplatir(*tableaux, *m)
        a, b = np.floor(P.min(0)).astype(int), np.ceil(P.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(0, a[0]), max(0, a[1]), min(self.points.shape[1], b[0]), min(self.points.shape[0], b[1])
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, _couvrir(P, bornes, x0, y0, x1 - x0, y1 - y0, paire)

    def peindre(self, zone, decoupes, rvb):
        if zone is None:
            return
        x0, y0, m = zone
        for x, y, q in decoupes:
            f = np.zeros_like(m)
            a, b, c, d = max(x0, x), max(y0, y), min(x0 + m.shape[1], x + q.shape[1]), min(y0 + m.shape[0], y + q.shape[0])
            if c > a and d > b:
                f[b - y0:d - y0, a - x0:c - x0] = q[b - y:d - y, a - x:c - x]
            m = m & f
        if rvb not in self.couleurs:
            self.couleurs.append(rvb)
        self.points[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m] = self.couleurs.index(rvb)

    def lineaire(self):
        """Encre moyenne par pixel et par canal, 0 (noir) à 1 (blanc), dans l'échelle de l'éditeur."""
        table = (np.array(self.couleurs, np.float32) / 255) ** GAMMA
        return _moyenne(self.points, table.astype(np.float32), self.h, self.l)


def compiler(jetons):
    """[(couleur, tableaux, paire-impaire)] d'une forme faite seulement d'aplats, pour ne la lire qu'une fois ; None si elle contient autre chose."""
    sortie, args, chemin, rvb = [], [], Chemin(), (0, 0, 0)
    for j in jetons:
        if j[:1] in b"0123456789-+.":
            args.append(float(j))
            continue
        op = j.decode("latin1")
        if op == "m":
            chemin.aller(*args)
        elif op == "l":
            chemin.ligne(*args)
        elif op == "c":
            chemin.courbe((args[0], args[1]), (args[2], args[3]), (args[4], args[5]))
        elif op == "h":
            chemin.fermer()
        elif op == "rg":
            rvb = tuple(int(round(v * 255)) for v in args)
        elif op in ("f", "f*"):
            t = chemin.tableaux()
            if t is not None:
                sortie.append((rvb, t, op == "f*"))
            chemin = Chemin()
        else:
            return None
        args = []
    return sortie


def executer(jetons, toile, matrice, formes, polices, pile_decoupe=(), rvb=(0, 0, 0)):
    """Dessine un flux d'opérations PDF ; `matrice` : unités du flux -> points de la toile."""
    args, chemin, etats, decoupes, a_decouper = [], Chemin(), [], tuple(pile_decoupe), None
    police, texte = None, None
    for j in jetons:
        c = j[:1]
        if c in b"0123456789-+.":
            args.append(float(j))
            continue
        if c in b"/<":
            args.append(j)
            continue
        op = j.decode("latin1")
        if op == "m":
            chemin.aller(*args)
        elif op == "l":
            chemin.ligne(*args)
        elif op == "c":
            chemin.courbe((args[0], args[1]), (args[2], args[3]), (args[4], args[5]))
        elif op == "h":
            chemin.fermer()
        elif op == "re":
            x, y, l, h = args
            chemin.aller(x, y)
            chemin.ligne(x + l, y); chemin.ligne(x + l, y + h); chemin.ligne(x, y + h)
            chemin.fermer()
        elif op in ("W", "W*"):
            a_decouper = op == "W*"
        elif op in ("f", "f*", "n"):
            t = chemin.tableaux()
            if op != "n" and t is not None:
                toile.peindre(toile.couverture(t, matrice, op == "f*"), decoupes, rvb)
            if a_decouper is not None:
                z = toile.couverture(t, matrice, a_decouper) if t is not None else None
                decoupes = (*decoupes, z if z is not None else (0, 0, np.zeros((1, 1), bool)))
                a_decouper = None
            chemin = Chemin()
        elif op == "rg":
            rvb = tuple(int(round(v * 255)) for v in args)
        elif op == "q":
            etats.append((matrice, decoupes, rvb))
        elif op == "Q":
            matrice, decoupes, rvb = etats.pop()
        elif op == "cm":
            matrice = _composer(args, matrice)
        elif op == "Do":
            (a, b, c, d), contenu, aplats = formes[args[0][1:].decode("latin1")]
            limite = Chemin()                       # une forme ne déborde pas de sa boîte
            limite.aller(a, b)
            limite.ligne(c, b); limite.ligne(c, d); limite.ligne(a, d)
            z = toile.couverture(limite.tableaux(), matrice, False)
            if z is not None and aplats is not None:
                for ton, t, paire in aplats:
                    toile.peindre(toile.couverture(t, matrice, paire), (*decoupes, z), ton)
            elif z is not None:
                executer(contenu, toile, matrice, formes, polices, (*decoupes, z), rvb)
        elif op in ("BT", "ET"):
            texte = None
        elif op == "Tf":
            police, taille = polices[args[0][1:].decode("latin1")], args[1]
        elif op == "Tm":
            texte = tuple(args)
        elif op == "Tj":
            code = bytes.fromhex(args[0][1:-1].decode("latin1"))
            if len(code) != 1:
                raise ValueError("un seul glyphe par pose est attendu")
            t = police[0].glyphe(police[1][code[0] - 1])
            m = _composer(_composer(police[0].matrice, (taille, 0, 0, taille, 0, 0)), _composer(texte, matrice))
            toile.poser(t, m) if isinstance(toile, _Releve) else toile.peindre(toile.couverture(t, m, False), decoupes, rvb)
        else:
            raise ValueError(f"opérateur PDF inconnu : {op}")
        args = []


def _vers_points(recalage, hauteur):
    """Matrice page (y vers le haut) -> points de la grille, le premier au centre de son quart de pixel ; `recalage` : px de page -> px d'origine."""
    kx, ky, tx, ty = recalage[0, 0], recalage[1, 1], recalage[0, 2], recalage[1, 2]
    return kx * COTE, 0, 0, -ky * COTE, (tx + .5 - .5 * kx) * COTE - .5, ((hauteur - .5) * ky + ty + .5) * COTE - .5


class _Releve(Toile):
    """Au lieu de peindre, garde les courbes des glyphes posés."""

    def __init__(self):
        super().__init__(1, 1)
        self.glyphes = []

    def couverture(self, tableaux, m, paire, cle=None):
        return None

    def poser(self, tableaux, m):
        courbes, _, fins = tableaux
        a, b, c, d, e, f = m
        q = (np.stack([courbes[..., 0] * a + courbes[..., 1] * c + e, courbes[..., 0] * b + courbes[..., 1] * d + f], -1) + .5) / COTE
        self.glyphes += [q[i:j] for i, j in zip((0, *fins[:-1]), fins)]


def lettres_posees(livre, rang, recalage, hauteur=5904):
    """[courbes (k, 4, 2)] : chaque contour des glyphes posés sur la page, en px d'origine, tel que le fichier le contient."""
    releve = _Releve()
    contenu, formes, polices = livre.page(rang)
    executer(contenu, releve, _vers_points(recalage, hauteur), formes, polices)
    return releve.glyphes


def rendre_page(livre, rang, recalage, forme, hauteur):
    """Toile de la page, dans le repère de l'image d'origine de taille `forme` ; `recalage` : page -> image."""
    toile = Toile(*forme)
    contenu, formes, polices = livre.page(rang)
    executer(contenu, toile, _vers_points(recalage, hauteur), formes, polices)
    return toile
