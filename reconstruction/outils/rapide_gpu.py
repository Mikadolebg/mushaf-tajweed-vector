"""Ajustement des courbes sur la carte graphique : mêmes entrées, mêmes exigences et même forme de résultat que rapide.ajuster_groupes.

Rust (rapide_gpu/) prépare des lots de reprises indépendantes et choisit celles qu'il garde ; CUDA (noyau.cu) les calcule toutes à la fois.
Compilation : cargo build --release puis compiler.bat, dans rapide_gpu/."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import numpy as np
from rapide import CHAMPS, tableaux

DOSSIER = Path(__file__).resolve().parents[1] / "rapide_gpu"
BIBLIOTHEQUES = DOSSIER / "target" / "release" / "rapide_gpu.dll", DOSSIER / "noyau.dll"
DETENTES = 2            # tours de tous les arcs, avant la première coupe
COUPES = 24.0, 10.0, 5.0        # désaccords au-delà desquels une courbe est coupée d'office
ESSAIS = 4              # lots de coupes par passe : des coupes voisines ne peuvent pas partager un lot


class Reglages(C.Structure):
    _fields_ = [("souple", C.c_float), ("virage", C.c_float), ("marge", C.c_float), ("tours", C.c_int32)]


@lru_cache
def _modules():
    for f in BIBLIOTHEQUES:
        if not f.exists():
            raise FileNotFoundError(f"{f} : à compiler, voir rapide_gpu.py")
    r, g = (C.CDLL(str(f)) for f in BIBLIOTHEQUES)
    p, n = C.c_void_p, C.c_int64
    for nom, rend, args in (("gpu_ouvrir", p, [n, *[p] * 9, n]), ("gpu_preparer", n, [p, n, n, n, p, p]), ("gpu_appliquer", n, [p, p, n]), ("gpu_couper", n, [p, C.c_double]), ("gpu_noeuds", n, [p]), ("gpu_fermer", None, [p] * 4)):
        f = getattr(r, nom)
        f.restype, f.argtypes = rend, args
    g.gpu_essais.argtypes = [p, C.c_int, p, C.c_size_t, p, C.c_size_t, p, p]
    a, b, h, l = C.c_int(), C.c_int(), C.c_int(), C.c_int()
    g.gpu_tailles(C.byref(a), C.byref(b), C.byref(h), C.byref(l))
    x, y = C.c_int64(), C.c_int64()
    r.gpu_structures(C.byref(x), C.byref(y))
    if (a.value, b.value) != (x.value, y.value):
        raise RuntimeError("Rust et CUDA ne décrivent pas les mêmes structures : recompiler les deux")
    return r, g, b.value


def ajuster_groupes(groupes, reglages, fils=2, suivi=None):
    """`groupes` et `reglages` : voir rapide.ajuster_groupes ; `fils` : fils du processeur pour préparer les lots ; `suivi` : liste où noter les lots."""
    rust, cuda, taille = _modules()
    entrees, pixels, bc, tailles, contours = tableaux(groupes, reglages)
    a = rust.gpu_ouvrir(len(groupes), *(t.ctypes.data for t in entrees), fils)
    souple, _, _, passes, _, locaux, _, marge, virage = reglages
    ou, combien = (C.c_void_p * 3)(), (C.c_uint64 * 3)()

    def lot(phase, passe, tout, tours):
        n = rust.gpu_preparer(a, phase, passe, tout, ou, combien)
        if not n:
            return 0, 0
        sorties = (C.c_uint8 * (n * taille))()
        r = Reglages(souple, virage, marge, int(tours))
        if cuda.gpu_essais(ou[0], n, ou[1], combien[1], ou[2], combien[2], C.byref(r), sorties):
            raise RuntimeError("le calcul CUDA a échoué")
        g = rust.gpu_appliquer(a, sorties, n)
        if suivi is not None:
            suivi.append((phase, passe, n, g))
        return n, g

    def detendre(tout, fois=1):
        for _ in range(fois):
            for phase in range(3):
                lot(phase, 0, tout, locaux)

    detendre(1, DETENTES)
    for seuil in COUPES:                                    # d'abord toutes les courbes loin du compte, sans essai préalable
        rust.gpu_couper(a, seuil)
        detendre(0, 2)
    for passe in range(int(passes)):                        # puis une par une, si les pixels y gagnent
        for _ in range(ESSAIS):
            if not lot(3, passe, 0, locaux)[0]:
                break
        detendre(0)
    noeuds, debuts, ecarts = np.empty((rust.gpu_noeuds(a), CHAMPS)), np.empty(len(contours) + 1, np.int64), np.empty(pixels[-1], np.int8)
    rust.gpu_fermer(a, noeuds.ctypes.data, debuts.ctypes.data, ecarts.ctypes.data)
    return [([noeuds[debuts[c]:debuts[c + 1]] for c in range(bc[g], bc[g + 1])], ecarts[pixels[g]:pixels[g + 1]].reshape(tailles[g])) for g in range(len(groupes))]
