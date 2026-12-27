"""Bibliothèque des signes d'arrêt de la police V1 (un exemplaire par type) -> modeles/signes.npz

L'éditeur du mushaf coloré en imprime parfois un autre que l'édition de référence : le contrôle doit savoir les reconnaître."""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
from calage import genre                        # noqa: E402
from glyphes import dedoubler, remplir          # noqa: E402

COTE = 64
PAGES = sorted({*range(3, 604, 13), 30})        # la page 30 porte les trois points (mu‘ânaqa), rares


def gabarit(contours):
    """Forme étirée sur une grille carrée ; le rapport largeur / hauteur est gardé à part."""
    q = np.vstack(contours)
    o, t = q.min(0), np.ptp(q, 0)
    return remplir([(c - o) * (COTE - 4) / t + 2 for c in contours], (COTE, COTE), 4) > 127, float(t[0] / t[1])


def signes_de(n):
    out = []
    for m in pickle.loads((RACINE / "cache-polices" / f"p{n:03d}.pkl").read_bytes()):
        if genre(m) == "signe":
            c = [k.pts * (1, -1) for g in dedoubler(m).morceaux for k in g]
            out.append((*gabarit(c), [int(v) for v in np.ptp(np.vstack(c), 0)]))
    return out


if __name__ == "__main__":
    types = []                                  # [gabarit, rapport, taille, effectif]
    with ProcessPoolExecutor(3) as ex:
        for g, r, t in (s for lot in ex.map(signes_de, PAGES) for s in lot):
            for x in types:
                if (x[0] & g).sum() / (x[0] | g).sum() > 0.62 and abs(np.log(r / x[1])) < 0.3:
                    x[3] += 1
                    break
            else:
                types.append([g, r, t, 1])
    types = sorted((x for x in types if x[3] > 1), key=lambda x: -x[3])
    np.savez_compressed(RACINE / "modeles" / "signes.npz", gabarits=np.stack([x[0] for x in types]), rapports=np.array([x[1] for x in types]),
                        tailles=np.array([x[2] for x in types]), effectifs=np.array([x[3] for x in types]))
    print([(x[2], x[3]) for x in types])
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1], np.hstack([np.pad(255 - cv2.resize(x[0].astype(np.uint8) * 255, (int(110 * x[1]) + 1, 110)), 8, constant_values=200) for x in types]))
