"""Couche de texte invisible posée sous les lettres dessinées : c'est elle que les lecteurs sélectionnent, cherchent et copient.

Une police sans dessin, à deux octets par caractère. Le premier octet donne la largeur, en crans ; le second le signe (octet bas de l'unicode arabe U+06xx).
Chaque lettre occupe ainsi exactement sa place sur la page. Son tashkîl n'avance pas : il répond sur le bout gauche de la lettre, là où l'on finit de la lire.

L'ordre d'écriture convient à tous les lecteurs essayés (Chrome, Firefox, Qt, Xpdf) :
- dans un morceau, les signes vont de gauche à droite, comme dans tout PDF arabe : les lecteurs remettent eux-mêmes l'ordre de lecture ;
- les morceaux d'une ligne vont de droite à gauche, sans quoi Firefox copie les mots à l'envers ;
- un morceau finit juste avant le tashkîl final d'un mot, qui passe au morceau suivant avec l'espace : sans cela, Firefox colle les mots ;
- plusieurs signes d'une même lettre restent dans l'ordre de lecture : PDFium (Chrome, Edge, Android) ne les retourne pas. Les lecteurs qui les retournent
  rendent un texte équivalent au sens d'Unicode."""
import unicodedata
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from io import BytesIO

NOM = "Tx"
PAS = 12                    # millièmes de corps par cran de largeur
CRANS = 128
SUIVIE = 128                # ajouté à la largeur d'une lettre qui porte un tashkîl
PART = 0.7                  # part de la lettre qui répond pour elle-même ; le reste répond pour son tashkîl
LETTRES_MIN = 0.36          # part de lettres d'un morceau ; Firefox demande 0,3
LARGEUR_SIGNE = 1           # cran : sans avance du tout, Xpdf sépare les lettres
ESPACE = (12, 45)           # crans : plus étroite, Xpdf colle les mots ; plus large, Firefox les range à l'envers
SERREE = 101                # millièmes de corps : espace après un tashkîl au milieu d'un morceau ; il faut plus de 100 à Xpdf, et moins de 102 à Firefox
CODE_SERREE = 4
DOUBLE = 9                  # crans, au moins, pour deux lettres qui se suivent et ont un signe en commun : plus près, Xpdf croit à une ombre et en ôte un
SPECIAUX = {" ": 1, "\ufd3e": 2, "\ufd3f": 3}     # à la place de signes arabes inutilisés


def est_signe(c):
    """Tashkîl : signe porté par la lettre qui précède."""
    return unicodedata.category(c) == "Mn"


def code(caractere):
    if caractere in SPECIAUX:
        return SPECIAUX[caractere]
    n = ord(caractere)
    if not 0x610 <= n <= 0x6FF:
        raise ValueError(f"caractère hors de la couche de texte : U+{n:04X}")
    return n & 0xFF


def _chaine(octets):
    """Chaîne PDF littérale."""
    r = "".join(map(chr, octets)).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").replace("\r", "\\r")
    return f"({r})"


def grappes(texte):
    """Découpe un texte en lettres suivies de leur tashkîl."""
    sortie = []
    for c in texte:
        if est_signe(c) and sortie and sortie[-1] != " ":
            sortie[-1] += c
        else:
            sortie.append(c)
    return sortie


def _bornes(ligne, k):
    """Largeurs admises, en crans, de la grappe k d'une ligne."""
    grappe = ligne[k][0]
    if grappe.isdigit():
        return len(grappe), CRANS - 1
    if grappe == " ":
        return ESPACE
    double = any(0 <= v < len(ligne) and set(ligne[v][0]) & set(grappe) for v in (k - 1, k + 1))
    return (DOUBLE if double else 1) + (len(grappe) - 1) * LARGEUR_SIGNE, CRANS - 1


def _partager(total, n):
    return [total * (i + 1) // n - total * i // n for i in range(n)]


def _coder(ligne, cran, coupes=()):
    """[(octets, avance en crans, garde son ordre)] dans l'ordre de lecture ; `coupes` : grappes dont le tashkîl ouvre un morceau. Les arrondis ne s'accumulent pas."""
    x, sortie = ligne[0][1], []
    for k, (grappe, _, gauche) in enumerate(ligne):
        if grappe == " " and k and est_signe(ligne[k - 1][0][-1]) and k - 1 not in coupes:
            sortie.append(((0, CODE_SERREE), SERREE / PAS, False))
            x -= SERREE / PAS * cran
            continue
        mini, maxi = _bornes(ligne, k)
        total = max(mini, min(maxi, round((x - gauche) / cran)))
        x -= total * cran
        if grappe.isdigit():                    # un nombre se lit de gauche à droite
            sortie += [((w, code(c)), w, True) for c, w in zip(grappe, _partager(total, len(grappe)))]
            continue
        lettre, signes = grappe[0], grappe[1:]
        w = total - len(signes) * LARGEUR_SIGNE
        sortie.append(((w + (SUIVIE if signes else 0), code(lettre)), w, False))
        for i, c in enumerate(signes, 1):
            sortie.append(((w if i == len(signes) else 0, code(c)), LARGEUR_SIGNE, True))
    return sortie


def _assez_de_lettres(texte):
    """Firefox tient pour latin un morceau où les lettres sont trop rares devant leurs signes."""
    return sum(not est_signe(c) and c != " " for c in texte) >= LETTRES_MIN * len(texte)


def _couper(ligne):
    """(bornes des morceaux, en caractères, dans l'ordre de lecture ; grappes coupées) : un morceau commence au tashkîl final d'un mot."""
    texte = "".join(g for g, *_ in ligne)
    fins, rang, grappe_de = [], 0, {}
    for k, (grappe, *_) in enumerate(ligne):
        if est_signe(grappe[-1]) and (k + 1 == len(ligne) or ligne[k + 1][0] == " "):
            fins.append(rang + 1)
            grappe_de[rang + 1] = k
        rang += len(grappe)
    coupes, reste = [0], fins.pop() if fins and all(map(est_signe, texte[fins[-1]:])) else len(texte)
    for c in fins:
        if _assez_de_lettres(texte[coupes[-1]:c]):
            coupes.append(c)
    while len(coupes) > 1 and not _assez_de_lettres(texte[coupes[-1]:reste]):
        coupes.pop()
    bornes = sorted({*coupes, reste, len(texte)})
    return bornes, {grappe_de[b] for b in bornes if b in grappe_de}


def _visuel(lot):
    """Ordre d'écriture, de gauche à droite : les lettres sont retournées, les signes d'une même lettre et les chiffres gardent leur ordre."""
    sortie, a = [], len(lot)
    while a:
        b = a
        while a and lot[a - 1][2]:
            a -= 1
        sortie += lot[a:b]
        if a:
            a -= 1
            sortie.append(lot[a])
    return sortie


def ligne_pdf(ligne, bas, corps, ech):
    """Opérateurs d'une ligne ; `ligne` = [(grappe, droite, gauche)] dans l'ordre de lecture, jointives, en px page."""
    cran = corps * PAS / 1000
    bornes, coupes = _couper(ligne)
    signes = _coder(ligne, cran, coupes)
    droite, sortie = ligne[0][1], []
    for a, b in zip(bornes, bornes[1:]):
        lot = signes[a:b]
        gauche = droite - sum(w for _, w, _ in lot) * cran
        if lot[-1][2]:
            sortie.append("/S BMC EMC")         # tashkîl final de la ligne, seul : Firefox le rattacherait au début du mot
        sortie.append(f"1 0 0 -1 {gauche * ech:.0f} {bas * ech:.0f} Tm {_chaine([o for paire, _, _ in _visuel(lot) for o in paire])} Tj")
        droite = gauche
    return "\n".join(sortie)


def couche(lignes, corps, ech):
    """Bloc de texte invisible de la page ; à poser avant le dessin. `corps` : hauteur d'une ligne en px, moindre que leur écart."""
    return f"q BT 3 Tr /{NOM} {corps * ech:g} Tf\n" + "\n".join(ligne_pdf(s, bas, corps, ech) for s, bas in lignes) + "\nET Q"


def _zone(gauche, droite):
    """Contour sans surface : rien à peindre, mais une zone que les lecteurs savent sélectionner."""
    plume = TTGlyphPen(None)
    plume.moveTo((round(gauche), 0))
    plume.lineTo((round(droite), 1000))
    plume.lineTo((round((gauche + droite) / 2), 500))
    plume.closePath()
    return plume.glyph()


def _glyphes():
    """Glyphes de la police : lettre seule, lettre suivie d'un tashkîl, tashkîl, pour chaque largeur."""
    g = {".notdef": _zone(0, 0)}
    for w in range(CRANS):
        l = w * PAS
        g[f"l{w}"], g[f"s{w}"], g[f"t{w}"] = _zone(0, l), _zone(l * (1 - PART), l), _zone(0, LARGEUR_SIGNE * PAS + l * (1 - PART) if w else 1)      # w nul : signe suivi d'un autre, qui répond pour lui
    return g


def _signe(c):
    return c > CODE_SERREE and est_signe(chr(0x600 + c))


def _rang_glyphe(cid):
    """Glyphe d'un code : 1 + 3 x largeur + genre."""
    w, c = cid >> 8, cid & 0xFF
    if _signe(c):
        return 1 + 3 * (w % CRANS) + 2
    return 1 + 3 * (w % CRANS) + (1 if w >= SUIVIE else 0)


def _avance(w, c):
    return SERREE if c == CODE_SERREE else (LARGEUR_SIGNE if _signe(c) else w % CRANS) * PAS


def fichier_police():
    """Police TrueType sans dessin."""
    glyphes = _glyphes()
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(list(glyphes))
    fb.setupCharacterMap({})
    fb.setupGlyf(glyphes)
    for g in glyphes.values():
        g.recalcBounds(fb.font["glyf"])
    fb.setupHorizontalMetrics({n: (0 if n[0] in ".t" else int(n[1:]) * PAS, g.xMin) for n, g in glyphes.items()})      # sans le vrai xMin, la zone serait recalée à gauche
    fb.setupHorizontalHeader(ascent=1000, descent=0)
    fb.setupOS2(sTypoAscender=1000, sTypoDescender=0, usWinAscent=1000, usWinDescent=0)
    fb.setupPost(keepGlyphNames=False)
    fb.setupNameTable({"familyName": "Texte", "styleName": "Regular", "psName": "Texte"})
    fb.font.recalcTimestamp = False
    fb.font["head"].created = fb.font["head"].modified = 0          # deux assemblages donnent le même fichier
    b = BytesIO()
    fb.save(b)
    return b.getvalue()


def cmap_unicode(plages, seuls, octets=2):
    """Table ToUnicode ; `plages` et `seuls` : lignes déjà écrites."""
    def blocs(genre, l):
        return "".join(f"{len(l[i:i + 100])} begin{genre}\n" + "\n".join(l[i:i + 100]) + f"\nend{genre}\n" for i in range(0, len(l), 100))
    return ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            f"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<{'00' * octets}> <{'FF' * octets}>\nendcodespacerange\n"
            + blocs("bfchar", seuls) + blocs("bfrange", plages) + "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n")


def _largeurs():
    """Table /W : une plage par suite de codes de même avance."""
    sortie, debut = [], 0
    avances = [_avance(cid >> 8, cid & 0xFF) for cid in range(65536)]
    for i in range(1, 65537):
        if i == 65536 or avances[i] != avances[debut]:
            sortie.append(f"{debut} {i - 1} {avances[debut]}")
            debut = i
    return " ".join(sortie)


def ajouter_police(pdf):
    """Numéro de l'objet police, prêt à être nommé dans les pages."""
    fichier = pdf._ajouter(pdf._flux("", fichier_police()))
    description = pdf._ajouter(f"<< /Type /FontDescriptor /FontName /Texte /Flags 4 /FontBBox [0 0 {CRANS * PAS} 1000] /ItalicAngle 0 /Ascent 1000 /Descent 0 "
                               f"/CapHeight 1000 /StemV 80 /FontFile2 {fichier} 0 R >>".encode())
    glyphes = pdf._ajouter(pdf._flux("", b"".join(_rang_glyphe(cid).to_bytes(2, "big") for cid in range(65536))))
    cid = pdf._ajouter(f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Texte /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
                       f"/FontDescriptor {description} 0 R /DW 0 /W [{_largeurs()}] /CIDToGIDMap {glyphes} 0 R >>".encode())
    unicode = pdf._ajouter(pdf._flux("", cmap_unicode([f"<{w:02X}10> <{w:02X}FF> <0610>" for w in range(256)],
                                                      [f"<{w:02X}{k:02X}> <{ord(c):04X}>" for w in range(256) for c, k in (*SPECIAUX.items(), (" ", CODE_SERREE))])))
    return pdf._ajouter(f"<< /Type /Font /Subtype /Type0 /BaseFont /Texte /Encoding /Identity-H /DescendantFonts [{cid} 0 R] /ToUnicode {unicode} 0 R >>".encode())
