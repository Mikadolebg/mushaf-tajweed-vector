"""Lecture minimale d'un PDF d'images : suit l'arbre des pages, sans dépendance externe.

Suppose un PDF non chiffré avec une image principale par page (la plus grande)."""
import json
import mmap
import re
import zlib
from pathlib import Path

_AVANT_OBJ = re.compile(rb"(?<![0-9])(\d{1,7}) \d{1,3}\Z")
_REF = re.compile(rb"(\d+)\s+\d+\s+R")
_ESPACE = rb"\s*"


class PdfIllisible(ValueError):
    pass


def _valeur(dico, cle):
    """Texte brut de la valeur de /cle : référence, nombre, nom, tableau ou dictionnaire."""
    m = re.search(rb"/" + cle + rb"(?![A-Za-z0-9])" + _ESPACE, dico)
    if not m:
        return None
    s = dico[m.end():]
    for ouvre, ferme in ((b"<<", b">>"), (b"[", b"]")):
        if s.startswith(ouvre):
            prof, i = 0, 0
            while i < len(s):
                if s.startswith(ouvre, i):
                    prof += 1; i += len(ouvre)
                elif s.startswith(ferme, i):
                    prof -= 1; i += len(ferme)
                    if not prof:
                        return s[:i]
                else:
                    i += 1
            raise PdfIllisible("structure non fermée")
    m = re.match(rb"\d+\s+\d+\s+R|/?[^\s/<>\[\]()]+", s)
    return m[0] if m else None


class ArbrePdf:
    def __init__(self, chemin):
        self._f = open(chemin, "rb")
        self.m = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self._pos, self._compresses = {}, {}
        self._indexer()

    def _indexer(self):
        i = self.m.find(b" obj")
        while i >= 0:
            x = _AVANT_OBJ.search(self.m[max(0, i - 12):i])
            if x and self.m[i + 4:i + 5] in (b"\r", b"\n", b" ", b"<", b"["):
                self._pos[int(x[1])] = i + 4        # la dernière définition l'emporte
            i = self.m.find(b" obj", i + 4)
        for num in list(self._pos):
            d = self._dico(num)
            if d is not None and re.search(rb"/Type\s*/ObjStm", d):
                u = zlib.decompress(self.flux(num, d))
                n, premier = int(_valeur(d, b"N")), int(_valeur(d, b"First"))
                tete = list(map(int, u[:premier].split()))
                for (o, dep), fin in zip(zip(tete[0:2 * n:2], tete[1:2 * n:2]), [*tete[3:2 * n:2], None]):
                    self._compresses[o] = u[premier + dep:None if fin is None else premier + fin]

    def _dico(self, num):
        p = self._pos[num]
        z = self.m[p:p + 4000]
        if not z.lstrip().startswith(b"<<"):
            return None
        fin = re.search(rb"stream\r?\n|endobj", z)
        return z[:fin.start()] if fin else self.m[p:self.m.find(b"endobj", p)]

    def objet(self, num):
        if num in self._compresses:
            return self._compresses[num]
        if num not in self._pos:
            raise PdfIllisible(f"objet {num} absent")
        return self._dico(num) or self.m[self._pos[num]:self.m.find(b"endobj", self._pos[num])]

    def entier(self, v):
        r = _REF.fullmatch(v.strip())
        return int(self.objet(int(r[1])).split()[0]) if r else int(v)

    def flux(self, num, d=None):
        d = d or self._dico(num)
        p = self._pos[num]
        s = re.compile(rb"stream\r?\n").search(self.m, p + len(d) - 1)
        return self.m[s.end():s.end() + self.entier(_valeur(d, b"Length"))]

    def _resoudre(self, v):
        r = _REF.fullmatch(v.strip()) if v else None
        return self.objet(int(r[1])) if r else v

    def pages(self):
        """Numéros d'objet des pages, dans l'ordre de lecture."""
        cat = [d for d in (*self._compresses.values(), *(self._dico(n) for n in self._pos)) if d and re.search(rb"/Type\s*/Catalog", d)]
        if not cat:
            raise PdfIllisible("catalogue absent")
        ordre = []

        def descendre(num, vus):
            if num in vus:
                raise PdfIllisible("arbre de pages en boucle")
            d = self.objet(num)
            if re.search(rb"/Type\s*/Pages", d):
                for r in _REF.finditer(self._resoudre(_valeur(d, b"Kids"))):
                    descendre(int(r[1]), vus | {num})
            else:
                ordre.append(num)
        descendre(int(_REF.match(_valeur(cat[-1], b"Pages"))[1]), frozenset())
        return ordre

    def image_de_page(self, num_page):
        """Numéro d'objet de la plus grande image de la page."""
        res = self._resoudre(_valeur(self.objet(num_page), b"Resources"))
        xo = self._resoudre(_valeur(res, b"XObject"))
        cands = []
        for r in _REF.finditer(xo or b""):
            d = self._dico(int(r[1])) if int(r[1]) in self._pos else None
            if d and re.search(rb"/Subtype\s*/Image", d):
                cands.append((self.entier(_valeur(d, b"Width")) * self.entier(_valeur(d, b"Height")), int(r[1])))
        if not cands:
            raise PdfIllisible(f"page (objet {num_page}) sans image")
        return max(cands)[1]


def index_images(chemin, cache):
    """[(numéro d'objet)] de l'image de chaque page, mis en cache avec la taille du fichier."""
    cache, taille = Path(cache), Path(chemin).stat().st_size
    if cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c["taille"] == taille:
            return c["images"]
    a = ArbrePdf(chemin)
    images = []
    for p in a.pages():
        n = a.image_de_page(p)
        d = a._dico(n)
        s = re.compile(rb"stream\r?\n").search(a.m, a._pos[n] + len(d) - 1)
        images.append({"objet": n, "debut": s.end(), "longueur": a.entier(_valeur(d, b"Length")), "largeur": a.entier(_valeur(d, b"Width")),
                       "hauteur": a.entier(_valeur(d, b"Height")), "filtre": (_valeur(d, b"Filter") or b"").decode("latin1"),
                       "espace": _espace_couleur(a, d)})
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps({"taille": taille, "images": images}), encoding="utf-8")
    return images


def _espace_couleur(a, d):
    v = a._resoudre(_valeur(d, b"ColorSpace"))
    return (v or b"").decode("latin1")[:80]
