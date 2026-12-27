"""Extrait les signets du PDF d'origine -> modeles/signets.json : [{titre, page, niveau}]"""
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from arbre_pdf import ArbrePdf, _valeur      # noqa: E402
from source_pdf import PDF_ORIGINAL          # noqa: E402

_ECHAP = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}


def chaine(d, cle):
    """Valeur texte de /cle : (littérale) ou <hexadécimale>, UTF-16 ou Latin-1."""
    i = re.search(rb"/" + cle + rb"\s*", d).end()
    if d[i:i + 1] == b"<":
        b = bytes.fromhex(re.sub(rb"\s", b"", d[i + 1:d.index(b">", i)]).decode())
    else:
        out, i, prof = bytearray(), i + 1, 1
        while True:
            c = d[i:i + 1]
            if c == b"\\":
                n = d[i + 1:i + 2]
                if n in b"01234567":
                    m = re.match(rb"[0-7]{1,3}", d[i + 1:i + 4])[0]
                    out.append(int(m, 8) & 255); i += 1 + len(m)
                else:
                    out += _ECHAP.get(n, n); i += 2
                continue
            prof += (c == b"(") - (c == b")")
            if not prof:
                break
            out += c; i += 1
        b = bytes(out)
    return b[2:].decode("utf-16-be") if b[:2] == b"\xfe\xff" else b.decode("latin1")


def ref(v):
    return int(re.match(rb"(\d+)\s+\d+\s+R", v)[1]) if v else None


def lire(chemin):
    a = ArbrePdf(chemin)
    pages = {n: i + 1 for i, n in enumerate(a.pages())}
    cat = next(d for d in (*a._compresses.values(), *(a._dico(n) for n in a._pos)) if d and re.search(rb"/Type\s*/Catalog", d))
    r = ref(_valeur(cat, b"Outlines"))
    out = []

    def suivre(n, niveau):
        while n:
            d = a.objet(n)
            dest = _valeur(d, b"Dest") or b""
            if not dest and _valeur(d, b"A"):
                dest = _valeur(a._resoudre(_valeur(d, b"A")), b"D") or b""
            dest = a._resoudre(dest) if re.fullmatch(rb"\d+\s+\d+\s+R", dest.strip()) else dest
            m = re.search(rb"(\d+)\s+\d+\s+R", dest)
            out.append({"titre": chaine(d, b"Title"), "page": pages.get(int(m[1])) if m else None, "niveau": niveau})
            suivre(ref(_valeur(d, b"First")), niveau + 1)
            n = ref(_valeur(d, b"Next"))
    if r:
        suivre(ref(_valeur(a.objet(r), b"First")), 0)
    return out


if __name__ == "__main__":
    s = lire(PDF_ORIGINAL)
    (RACINE / "modeles" / "signets.json").write_text(json.dumps(s, ensure_ascii=False, indent=0), encoding="utf-8")
    print(len(s), "signets ; sans page :", sum(x["page"] is None for x in s))
    for x in s[:8] + s[-4:]:
        print(x)
