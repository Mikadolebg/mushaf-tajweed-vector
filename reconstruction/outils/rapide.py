"""Accès au module Rust (dossier rapide/) : ajustement des courbes sur les comptes de l'éditeur.

Compilation : cargo build --release, dans rapide/."""
import ctypes as C
import os
from functools import lru_cache
from pathlib import Path
import numpy as np

BIBLIOTHEQUE = Path(__file__).resolve().parents[1] / "rapide" / "target" / "release" / "rapide.dll"
CHAMPS = 7              # x, y, direction de départ, direction d'arrivée, poignée après, poignée avant, angle vif


@lru_cache
def _module():
    if not BIBLIOTHEQUE.exists():
        raise FileNotFoundError(f"{BIBLIOTHEQUE} : lancer « cargo build --release » dans rapide/")
    m, p = C.CDLL(str(BIBLIOTHEQUE)), C.c_void_p
    m.rapide_ajuster.restype, m.rapide_ajuster.argtypes = p, [C.c_int64, *[p] * 9, C.c_int64]
    m.rapide_noeuds.restype, m.rapide_noeuds.argtypes = C.c_int64, [p]
    m.rapide_copier.restype, m.rapide_copier.argtypes = None, [p] * 4
    return m


def tableaux(groupes, reglages):
    """(tableaux C dans l'ordre attendu par Rust, bornes en pixels, bornes en contours, tailles, contours)."""
    tailles = np.array([q.shape for q, _, _ in groupes], np.int64)
    contours = [c for _, _, liste in groupes for c in liste]
    bornes = lambda n: np.cumsum([0, *n]).astype(np.int64)
    pixels, bc, bn = bornes([q.size for q, _, _ in groupes]), bornes([len(x) for _, _, x in groupes]), bornes([len(n) for _, _, n in contours])
    entrees = [tailles, pixels, np.concatenate([q.ravel() for q, _, _ in groupes]).astype(np.uint8), np.concatenate([d.ravel() for _, d, _ in groupes]).astype(np.uint8), bc, bn,
               np.array([(s, w) for s, w, _ in contours], np.float64), np.concatenate([n for _, _, n in contours]).astype(np.float64), np.array(reglages, np.float64)]
    return [np.ascontiguousarray(a) for a in entrees], pixels, bc, tailles, contours


def ajuster_groupes(groupes, reglages, fils=1):
    """`groupes` : [(comptes h x l, domaine h x l, [(signe, sens, noeuds n x 7)...])...] ; rend [([noeuds de chaque contour], écarts h x l)...].

    Fait par la carte graphique si un serveur est ouvert (serveur_gpu.py), sinon ici, par le processeur."""
    if "RAPIDE_SERVEUR" in os.environ and groupes:
        from serveur_gpu import demander
        return demander(groupes, reglages)
    return ajuster_ici(groupes, reglages, fils)


def ajuster_ici(groupes, reglages, fils=1):
    """`ajuster_groupes` par le processeur."""
    entrees, pixels, bc, tailles, contours = tableaux(groupes, reglages)          # référencés ici pendant tout l'appel
    m = _module()
    r = m.rapide_ajuster(len(groupes), *(a.ctypes.data for a in entrees), fils)
    if not r:
        raise RuntimeError("le module Rust a échoué sur un groupe de signes")
    noeuds, debuts, ecarts = np.empty((m.rapide_noeuds(r), CHAMPS)), np.empty(len(contours) + 1, np.int64), np.empty(pixels[-1], np.int8)
    m.rapide_copier(r, noeuds.ctypes.data, debuts.ctypes.data, ecarts.ctypes.data)
    return [([noeuds[debuts[c]:debuts[c + 1]] for c in range(bc[g], bc[g + 1])], ecarts[pixels[g]:pixels[g + 1]].reshape(tailles[g])) for g in range(len(groupes))]
