"""Écriture d'un PDF vectoriel minimal (chemins, découpes, formes partagées, polices propres à une page)."""
import json
import zlib
from police_page import CADRATIN

ECH = 10        # les coordonnées sont des entiers en dixièmes de point


def _n(v):
    return str(int(round(v * ECH)))


def chemin(ops):
    """Opérateurs PDF d'un contour ; Q (quadratique) est converti en cubique exacte."""
    out, p = [], None
    for o in ops:
        if o[0] == "M":
            out.append(f"{_n(o[1][0])} {_n(o[1][1])} m")
        elif o[0] == "L":
            out.append(f"{_n(o[1][0])} {_n(o[1][1])} l")
        else:
            if o[0] == "Q":
                c, q = o[1], o[2]
                a = [p[i] + 2 / 3 * (c[i] - p[i]) for i in (0, 1)]
                b = [q[i] + 2 / 3 * (c[i] - q[i]) for i in (0, 1)]
            else:
                a, b, q = o[1], o[2], o[3]
            out.append(" ".join(_n(v) for v in (*a, *b, *q)) + " c")
        p = o[-1]
    return " ".join(out) + " h"


def ops_cubiques(courbes):
    """Contour issu de trace.tracer -> opérations M/C."""
    return [("M", tuple(courbes[0][0])), *(("C", tuple(c[1]), tuple(c[2]), tuple(c[3])) for c in courbes)]


def couleur(rvb):
    return " ".join(f"{v / 255:.3f}".rstrip("0").rstrip(".") or "0" for v in rvb) + " rg"


def rect(x0, y0, x1, y1):
    return f"{_n(x0)} {_n(y0)} {_n(x1 - x0)} {_n(y1 - y0)} re"


def polygone(pts):
    return chemin([("M", pts[0]), *(("L", q) for q in pts[1:])])


def emballer(contenu, polices=()):
    """Page prête à garder sur disque : tout ce qui la dessine, polices comprises. `polices` : [(octets CFF, boîte, nombre de glyphes)]."""
    tete = json.dumps([len(contenu.encode("latin1")), [[len(d), boite, n] for d, boite, n in polices]]).encode()
    return zlib.compress(tete + b"\n" + contenu.encode("latin1") + b"".join(d for d, _, _ in polices), 6)


def deballer(octets):
    """(contenu, polices) d'une page emballée."""
    tete, _, reste = zlib.decompress(octets).partition(b"\n")
    n, liste = json.loads(tete)
    polices, a = [], n
    for t, boite, glyphes in liste:
        polices.append((reste[a:a + t], boite, glyphes))
        a += t
    return reste[:n].decode("latin1"), polices


class Pdf:
    def __init__(self):
        self._objs = [None, None]       # 1 = catalogue, 2 = arbre des pages
        self._pages, self._formes = [], {}

    def _ajouter(self, corps):
        self._objs.append(corps)
        return len(self._objs)

    @staticmethod
    def _flux(dico, contenu):
        z = zlib.compress(contenu if isinstance(contenu, bytes) else contenu.encode("latin1"), 9)
        return b"<< %s /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream" % (dico.encode(), len(z), z)

    @property
    def formes(self):
        return tuple(self._formes)

    def forme(self, nom, contenu, boite):
        b = " ".join(_n(v) for v in boite)
        self._formes[nom] = self._ajouter(self._flux(f"/Type /XObject /Subtype /Form /BBox [{b}]", contenu))

    def _police(self, donnees, boite, glyphes):
        """Police CFF incorporée ; les codes 1 à `glyphes` désignent les glyphes g0, g1..."""
        fichier = self._ajouter(self._flux("/Subtype /Type1C", donnees))
        boite = [round(v * 1000 / CADRATIN) for v in boite]             # le descripteur est en millièmes de cadratin
        b = " ".join(map(str, boite))
        description = self._ajouter(f"<< /Type /FontDescriptor /FontName /Lettres /Flags 4 /FontBBox [{b}] /ItalicAngle 0 /Ascent {boite[3]} /Descent {boite[1]} "
                                    f"/CapHeight {boite[3]} /StemV 80 /FontFile3 {fichier} 0 R >>".encode())
        noms = " ".join(f"/g{i}" for i in range(glyphes))
        return self._ajouter(f"<< /Type /Font /Subtype /Type1 /BaseFont /Lettres /FirstChar 1 /LastChar {glyphes} /Widths [{'1000 ' * glyphes}] "
                             f"/FontDescriptor {description} 0 R /Encoding << /Type /Encoding /Differences [1 {noms}] >> >>".encode())

    def page(self, contenu, largeur, hauteur, polices=()):
        """`contenu` est en px page, y vers le bas ; `polices` : celles qu'il nomme P0, P1..."""
        c = f"q {1 / ECH} 0 0 {-1 / ECH} 0 {hauteur} cm\n{contenu}\nQ"
        flux = self._ajouter(self._flux("", c))
        x = " ".join(f"/{n} {i} 0 R" for n, i in self._formes.items())
        lettres = " ".join(f"/P{k} {self._police(*p)} 0 R" for k, p in enumerate(polices))
        self._pages.append(self._ajouter(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {largeur} {hauteur}] "
            f"/Resources << /XObject << {x} >> /Font << {lettres} >> >> /Contents {flux} 0 R >>".encode()))

    def ecrire(self, chemin_fichier):
        self._objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        k = " ".join(f"{i} 0 R" for i in self._pages)
        self._objs[1] = f"<< /Type /Pages /Kids [{k}] /Count {len(self._pages)} >>".encode()
        out, pos = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n"), []
        for i, o in enumerate(self._objs, 1):
            pos.append(len(out))
            out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
        x = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(pos) + 1)
        out += b"".join(b"%010d 00000 n \n" % p for p in pos)
        out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(pos) + 1, x)
        with open(chemin_fichier, "wb") as f:
            f.write(out)
        return len(out)
