"""Pages de l'édition numérique non agrandie, recalées dans le repère du PDF d'origine (3604 x 5904)."""
import json
import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np
from source_pdf import HAUTEUR, LARGEUR, SourcePdf

RACINE = Path(__file__).resolve().parents[1]
FICHIER = RACINE.parent / "source-authentique" / "Hafs-Mushaf.pdf"
CACHE = RACINE / "cache-authentique"
COUVERTURE = 1          # page de couverture avant la page 1
TAILLE_NATIVE = (2953, 2067, 3)
CYAN = np.array((5, 184, 250), int)
REDUC = 6               # l'affinage se fait à 1/6 de la taille finale (la mise en page tolère 1 px)


class RecalageImpossible(ValueError):
    pass


class SourceAuthentique:
    """Affichage de chaque page à sa définition native (300 ppp) par Ghostscript, gardé en cache."""

    def __init__(self, fichier=FICHIER, cache=CACHE):
        self._fichier, self._cache = Path(fichier), Path(cache)
        if not self._fichier.exists():
            raise FileNotFoundError(self._fichier)

    def brute(self, numero):
        """Image RGB native de la page `numero` du mushaf (1 à 604)."""
        if not 1 <= numero <= 604:
            raise ValueError(f"page {numero} hors de 1..604")
        png = self._cache / f"a{numero:03d}.png"
        if not png.exists():
            self._cache.mkdir(parents=True, exist_ok=True)
            tmp = png.with_suffix(".tmp.png")
            n = str(numero + COUVERTURE)
            subprocess.run([_ghostscript(), "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=png16m", "-r300",
                            f"-dFirstPage={n}", f"-dLastPage={n}", f"-sOutputFile={tmp}", str(self._fichier)], check=True)
            tmp.replace(png)
        im = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
        if im.shape != TAILLE_NATIVE:
            raise ValueError(f"page {numero} : taille inattendue {im.shape}")
        return im


def _ghostscript():
    gs = shutil.which("gswin64c") or shutil.which("gs")
    if not gs:
        raise RuntimeError("Ghostscript introuvable")
    return gs


def boite_cadre(rgb):
    """Boîte (x0, y0, x1, y1) du cadre bleu à motifs."""
    bleu = lambda z: np.abs(z.astype(int) - CYAN).max(2) < 70
    # le cadre est le seul élément bleu présent sur presque toute la hauteur / largeur (échantillon d'1 ligne sur 7)
    cols, ligs = bleu(rgb[::7]).mean(0), bleu(rgb[:, ::7]).mean(1)
    x, y = np.flatnonzero(cols > 0.25), np.flatnonzero(ligs > 0.25)
    if len(x) < 2 or len(y) < 2:
        raise RecalageImpossible("cadre bleu introuvable")
    return float(x[0]), float(y[0]), float(x[-1] + 1), float(y[-1] + 1)


def _echelle(sx, sy):
    """Passage taille pleine -> taille réduite, en coordonnées de centres de pixels (matrice 3x3)."""
    return np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])


def matrice_recalage(auth, orig):
    """(matrice 2x3 page -> authentique, corrélation)."""
    a, o = boite_cadre(auth), boite_cadre(orig)
    kx, ky = (a[2] - a[0]) / (o[2] - o[0]), (a[3] - a[1]) / (o[3] - o[1])
    m = np.array([[kx, 0, a[0] - kx * o[0]], [0, ky, a[1] - ky * o[1]], [0, 0, 1.0]])
    petit = cv2.cvtColor(cv2.resize(orig, (LARGEUR // REDUC, HAUTEUR // REDUC), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    ha, la = auth.shape[:2]
    gris = cv2.resize(cv2.cvtColor(auth, cv2.COLOR_RGB2GRAY), (la // 3, ha // 3), interpolation=cv2.INTER_AREA)
    so = _echelle(petit.shape[1] / LARGEUR, petit.shape[0] / HAUTEUR)
    sa = _echelle(gris.shape[1] / la, gris.shape[0] / ha)
    masque = np.zeros(gris.shape, np.uint8)          # zone de texte, dans le repère authentique réduit
    (x0, y0), (x1, y1) = ((sa @ m @ np.array([*c, 1.0]))[:2] for c in ((95, 270), (3505, 5310)))
    masque[int(y0):int(y1), int(x0):int(x1)] = 255
    mr = (sa @ m @ np.linalg.inv(so))[:2].astype(np.float32)
    corr, mr = cv2.findTransformECC(petit, gris, mr, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-5), masque, 5)
    if corr < 0.8:
        raise RecalageImpossible(f"corrélation {corr:.2f}")
    return (np.linalg.inv(sa) @ np.vstack([mr, [0, 0, 1]]) @ so)[:2], float(corr)


def appliquer(auth, m):
    return cv2.warpAffine(auth, m, (LARGEUR, HAUTEUR), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def page_recalee(numero):
    """(native, image recalée, matrice, corrélation) ; la matrice est gardée en cache."""
    native = SourceAuthentique().brute(numero)
    f = CACHE / f"m{numero:03d}.json"
    if f.exists():
        c = json.loads(f.read_text())
        m, corr = np.array(c["m"]), c["corr"]
    else:
        m, corr = matrice_recalage(native, SourcePdf().page(numero))
        f.write_text(json.dumps({"m": m.tolist(), "corr": corr}))
    return native, appliquer(native, m), m, corr
