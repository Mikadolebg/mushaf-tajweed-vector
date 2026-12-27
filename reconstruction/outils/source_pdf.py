"""Lecture seule des images de pages du PDF original."""
import mmap, re, zlib
from pathlib import Path
import numpy as np

PDF_ORIGINAL = Path(__file__).resolve().parents[2] / "QuranHighQualityWithBookmark.pdf"
LARGEUR, HAUTEUR = 3604, 5904
_LONGUEUR = re.compile(rb"/Length (\d+)")
_PALETTE = re.compile(rb"(\d+) 0 R \]")


class SourcePdf:
    """Accès aux images (palette + Flate) dans l'ordre des pages."""

    def __init__(self, chemin=PDF_ORIGINAL):
        self._f = open(chemin, "rb")
        self._m = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self._images = self._indexer()

    def __len__(self):
        return len(self._images)

    def _indexer(self):
        m, images, pos = self._m, [], 0
        while (s := m.find(b"/Subtype /Image", pos)) >= 0:
            e = m.find(b"stream", s)
            entete = m[s:e]
            debut = e + (8 if m[e + 6:e + 8] == b"\r\n" else 7)
            longueur = int(_LONGUEUR.search(entete)[1])
            images.append((int(_PALETTE.search(entete)[1]), debut, longueur))
            pos = debut + longueur
        return images

    def _palette(self, num):
        m = self._m
        i = m.find(b"\n%d 0 obj" % num)
        s = m.find(b"stream", i)
        n = int(_LONGUEUR.search(m[i:s])[1])
        return np.frombuffer(zlib.decompress(m[s + 7:s + 7 + n]), np.uint8).reshape(-1, 3)

    def page(self, numero):
        """Image RGB de la page `numero` (1 à 604)."""
        if not 1 <= numero <= len(self):
            raise ValueError(f"page {numero} hors de 1..{len(self)}")
        pal, debut, n = self._images[numero - 1]
        brut = np.frombuffer(zlib.decompress(self._m[debut:debut + n]), np.uint8)
        brut = brut.reshape(HAUTEUR, LARGEUR + 1)
        if brut[:, 0].any():
            raise ValueError(f"page {numero} : filtre PNG inattendu")
        return self._palette(pal)[brut[:, 1:]]
