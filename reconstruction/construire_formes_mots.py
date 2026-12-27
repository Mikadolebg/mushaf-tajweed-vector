"""Mots mis en forme par la police du Complexe du Roi Fahd -> modeles/formes_mots.json (à refaire seulement si le texte source change)

Pour chaque mot : [[rang du caractère, glyphe, x, y, avance], ...] en millièmes de cadratin, lettres sans ligature pour que chacune garde sa place."""
import json
import sys
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication, QTextLayout, QTextOption

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import texte_coran as T                         # noqa: E402
from calage_lettres import FORMES, POLICE       # noqa: E402

LIGATURES = ("liga", "clig", "calt", "dlig", "rlig")
LARGE = 1e5             # largeur de ligne qu'aucun mot n'atteint


def police():
    f = QFont(QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(POLICE)))[0])
    f.setPixelSize(1000)
    f.setHintingPreference(QFont.PreferNoHinting)
    f.setStyleStrategy(QFont.NoFontMerging)
    for nom in LIGATURES:
        f.setFeature(QFont.Tag(nom), 0)
    return f


def former(mot, f):
    mise = QTextLayout(mot, f)
    option = QTextOption()
    option.setTextDirection(Qt.RightToLeft)
    mise.setTextOption(option)
    mise.beginLayout()
    ligne = mise.createLine()
    ligne.setLineWidth(LARGE)
    mise.endLayout()
    sortie = []
    for g in ligne.glyphRuns(-1, -1, QTextLayout.GlyphRunRetrievalFlag.RetrieveAll):
        for i, n, p, a in zip(g.stringIndexes(), g.glyphIndexes(), g.positions(), g.rawFont().advancesForGlyphIndexes(g.glyphIndexes())):
            sortie.append([i, n, round(p.x()), round(ligne.ascent() - p.y()), round(a.x())])
    return sortie


if __name__ == "__main__":
    application = QGuiApplication(["formes", "-platform", "offscreen"])
    f = police()
    mots = sorted({m for v in T.versets().values() for _, m in v})
    FORMES.write_text(json.dumps({m: former(m, f) for m in mots}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(len(mots), "mots", FORMES.stat().st_size, "octets")
