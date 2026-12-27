"""Mesure sur la page des lignes du cadre, des cartouches et de la légende."""
from dataclasses import dataclass
import numpy as np

CLAIR = 200
EPAISSEUR = 80          # épaisseur nominale du cadre, px
LARGEUR_MIN, LARGEUR_MAX = 380, 1500    # px, cartouches
NUMERO = (1400, 5735, 2200, 5895)       # px : fenêtre du numéro de page
FILET_CARTOUCHE = (9, 8)                # px : épaisseur du filet vert d'un cartouche et de son bord adouci


class MesureImpossible(ValueError):
    pass


@dataclass(frozen=True)
class Geometrie:
    interieur: tuple        # x0, y0, x1, y1 du blanc de la zone de texte
    exterieur: tuple        # x0, y0, x1, y1 du bord extérieur du filet vert
    cartouche_g: tuple      # x0, y0, x1, y1 bord extérieur du filet
    cartouche_d: tuple
    legende: tuple          # x du 1er filet, x du 2e filet, x droit, y haut, y bas


def dans_filet(cartouche):
    """Intérieur (x0, y0, x1, y1) d'un cartouche d'en-tête, sans son filet vert."""
    (x0, y0, x1, y1), (a, b) = cartouche, FILET_CARTOUCHE
    return x0 + a, y0 + b, x1 - a, y1 - b


def fronts(profil, origine, seuil=CLAIR):
    """Positions sous-pixel des passages clair/foncé (minimum des canaux)."""
    v = profil.min(-1).astype(float)
    clair = v > seuil                       # une valeur égale au seuil compte aussi comme passage
    i = np.flatnonzero(clair[:-1] != clair[1:])
    return origine + i + 0.5 + (v[i] - seuil) / (v[i] - v[i + 1])


def _un(rgb, nom, y, x, axe, choix, seuil=CLAIR):
    profil = np.median(rgb[y[0]:y[1], x[0]:x[1]], axe)
    f = fronts(profil, x[0] if axe == 0 else y[0], seuil)
    if not len(f):
        raise MesureImpossible(nom)
    return float(f[choix])


def _cartouche(rgb, fenetre, cy, nom):
    """(x0, y0, x1, y1) : le blanc du cartouche est suivi jusqu'à son filet droit (il s'élargit si la page compte plusieurs sourates)."""
    x0 = _un(rgb, f"cartouche {nom}", (150, 165), fenetre, 0, 0)
    r, v = (np.median(rgb[int(cy[0]) + 8:int(cy[0]) + 14, :, c], 0) for c in (0, 1))
    vert = np.flatnonzero((r < 90) & (v > 120))                             # le texte, noir, n'est pas pris pour le filet
    suite = vert[vert > x0 + LARGEUR_MIN - 20]
    if not len(suite):
        raise MesureImpossible(f"cartouche {nom}, filet droit")
    x = int(suite[0])
    x1 = _un(rgb, f"cartouche {nom}, bord droit", (int(cy[0]) + 8, int(cy[0]) + 14), (x - 4, min(x + 14, len(r))), 0, -1)
    if not LARGEUR_MIN < x1 - x0 < LARGEUR_MAX:
        raise MesureImpossible(f"cartouche {nom} : largeur {x1 - x0:.0f}")
    return x0, cy[0], x1, cy[1]


def mesurer(rgb):
    """Mesures sur une page recalée ; les fenêtres couvrent les décalages observés entre pages."""
    m = lambda nom, y, x, axe, choix, s=CLAIR: _un(rgb, nom, y, x, axe, choix, s)
    corps, milieu = (1000, 4500), (1000, 2600)
    ext_h, leg_h = m("extérieur haut", (160, 200), milieu, 1, 0, 108), m("légende haut", (5380, 5425), (450, 1790), 1, -1)
    # un bandeau de sourate peut frôler le cadre : la fenêtre s'arrête juste après le filet attendu
    h, b = round(ext_h) + EPAISSEUR, round(leg_h) - EPAISSEUR
    interieur = (m("intérieur gauche", corps, (55, 105), 0, -1, 128), m("intérieur haut", (h - 8, h + 6), milieu, 1, -1, 128),
                 m("intérieur droit", corps, (3495, 3550), 0, 0, 128), m("intérieur bas", (b - 6, b + 8), milieu, 1, 0, 128))
    e = (interieur[1] - ext_h + leg_h - interieur[3]) / 2             # épaisseur du cadre, mesurée en haut et en bas
    exterieur = (interieur[0] - e, ext_h, interieur[2] + e, leg_h)
    cy = (m("cartouche haut", (125, 158), (440, 460), 1, 0), interieur[1] + 0.6)          # le bas du cartouche se confond avec le filet intérieur
    cg, cd = (_cartouche(rgb, x, cy, nom) for x, nom in (((400, 455), "gauche"), ((2695, 2755), "droit")))
    leg = (m("filet 1", (5420, 5700), (415, 450), 0, 0), m("filet 2", (5420, 5700), (1783, 1817), 0, 0),
           m("légende droite", (5420, 5700), (3570, 3604), 0, 0), leg_h, m("légende bas", (5695, 5730), (450, 1790), 1, 0))
    return Geometrie(interieur, exterieur, cg, cd, leg)
