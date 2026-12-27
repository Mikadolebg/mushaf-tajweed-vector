"""Le livre assemblé : dessin des pages, texte invisible à sélectionner, signets, adresse et zones de chaque verset.

- Chaque page a deux flux : le texte invisible (outils/couche_texte.py), puis le dessin, déclaré comme n'étant pas du texte.
- Chaque verset a une adresse, « 2:255 » : fichier.pdf#nameddest=2:255 l'ouvre.
- `versets.json`, joint au PDF, donne le texte et les rectangles de chaque verset et de chaque mot, pour des applications."""
import json
import zlib
import allegement as A
import texte_page as X
from couche_texte import NOM as NOM_TEXTE, ajouter_police, cmap_unicode
from pdf import ECH, Pdf
from police_page import CADRATIN
from source_pdf import HAUTEUR, LARGEUR
from texte_coran import SOURCE, versets

TITRE = "Mushaf at-Tajwid - reconstruction vectorielle"
SOURCE_TEXTE = "Texte sélectionnable : Tanzil Quran Text (Uthmani, Version 1.1), Copyright (C) 2007-2026 Tanzil Project, License Creative Commons Attribution 3.0, https://tanzil.net"
AVANT, APRES = "/Artifact BMC /Span << /ActualText <FEFF200B> >> BDC", "EMC EMC"
# ^ le dessin tout entier ne vaut qu'une espace sans largeur, que les lecteurs ôtent à la copie ; écrit ici et non en ressource, que Xpdf ignore
FEUILLE = 64                    # noms par feuille de l'arbre des adresses
PAR_LOT = 120                   # objets par lot compressé
MARGE = 60                      # px laissés autour d'un verset qu'on ouvre par son adresse


def texte_pdf(t):
    return b"<" + (b"\xfe\xff" + t.encode("utf-16-be")).hex().encode() + b">"


def rectangle(boite):
    """Boîte en px page, y vers le bas -> [gauche, bas, droite, haut] en points PDF, y vers le haut."""
    x0, y0, x1, y1 = boite
    return [round(x0), round(HAUTEUR - y1), round(x1), round(HAUTEUR - y0)]


class PdfLivre(Pdf):
    """Pdf où le motif du cadre, les largeurs et les noms de glyphes sont partagés par toutes les pages."""

    def __init__(self):
        super().__init__()
        self.motif, self._numero_motif, self._tables = None, None, {}
        self._sans_texte = self._ajouter(self._flux("", cmap_unicode([], [f"<{i:02X}> <200B>" for i in range(256)], 1)))
        self._police_texte = ajouter_police(self)

    def forme(self, nom, contenu, boite):
        if nom == A.NOM:
            self.motif = A.en_police(contenu, [v * ECH for v in boite])
        else:
            super().forme(nom, contenu, boite)

    def _table(self, glyphes):
        """(largeurs, codage) communs à toutes les polices de `glyphes` glyphes."""
        if glyphes not in self._tables:
            noms = " ".join(f"/g{i}" for i in range(glyphes))
            self._tables[glyphes] = (self._ajouter(f"[{' '.join(['1000'] * glyphes)}]".encode()),
                                     self._ajouter(f"<< /Type /Encoding /Differences [1 {noms}] >>".encode()))
        return self._tables[glyphes]

    def _police(self, donnees, boite, glyphes):
        motif = self.motif is not None and donnees is self.motif.police[0]
        if motif and self._numero_motif is not None:
            return self._numero_motif
        fichier = self._ajouter(self._flux("/Subtype /Type1C", donnees))
        b = [round(v * 1000 / CADRATIN) for v in boite]                 # le descripteur est en millièmes de cadratin
        description = self._ajouter(f"<< /Type /FontDescriptor /FontName /Lettres /Flags 4 /FontBBox [{' '.join(map(str, b))}] /ItalicAngle 0 /Ascent {b[3]} "
                                    f"/Descent {b[1]} /CapHeight {b[3]} /StemV 80 /FontFile3 {fichier} 0 R >>".encode())
        largeurs, codage = self._table(glyphes)
        numero = self._ajouter(f"<< /Type /Font /Subtype /Type1 /BaseFont /Lettres /FirstChar 1 /LastChar {glyphes} /Widths {largeurs} 0 R "
                               f"/FontDescriptor {description} 0 R /Encoding {codage} 0 R /ToUnicode {self._sans_texte} 0 R >>".encode())
        if motif:
            self._numero_motif = numero
        return numero

    def page_du_livre(self, contenu, polices, texte, taille=(LARGEUR, HAUTEUR)):
        """`contenu` : dessin, en px page, y vers le bas ; `texte` : couche invisible, dans le même repère."""
        if self.motif is not None:
            contenu, polices = A.poser(contenu, self.motif, f"P{len(polices)}"), [*polices, self.motif.police]
        largeur, hauteur = taille
        repere = f"q {1 / ECH} 0 0 {-1 / ECH} 0 {hauteur} cm\n"
        flux = [self._ajouter(self._flux("", f"{repere}{c}\nQ")) for c in (texte, f"{AVANT}\n{contenu}\n{APRES}")]
        formes = " ".join(f"/{n} {i} 0 R" for n, i in self._formes.items())
        lettres = " ".join(f"/P{k} {self._police(*p)} 0 R" for k, p in enumerate(polices))
        self._pages.append(self._ajouter(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {largeur} {hauteur}] /Resources << /XObject << {formes} >> /Font << {lettres} /{NOM_TEXTE} {self._police_texte} 0 R >> >> "
            f"/Contents [{flux[0]} 0 R {flux[1]} 0 R] >>".encode()))

    def signets(self, liste):
        racine = self._ajouter(b"")
        nums = [self._ajouter(b"") for _ in liste]
        for i, (n, s) in enumerate(zip(nums, liste)):
            voisins = (b" /Prev %d 0 R" % nums[i - 1] if i else b"") + (b" /Next %d 0 R" % nums[i + 1] if i + 1 < len(nums) else b"")
            self._objs[n - 1] = (b"<< /Title " + texte_pdf(s["titre"]) + b" /Parent %d 0 R" % racine + voisins
                                 + b" /Dest [%d 0 R /XYZ null null null] >>" % self._pages[s["page"] - 1])
        self._objs[racine - 1] = b"<< /Type /Outlines /First %d 0 R /Last %d 0 R /Count %d >>" % (nums[0], nums[-1], len(nums))
        return b"/Outlines %d 0 R /PageMode /UseOutlines" % racine

    def _arbre(self, entrees):
        """Arbre de noms ; `entrees` = [(nom, valeur)]."""
        entrees, feuilles = sorted((n.encode("latin1"), v) for n, v in entrees), []
        for i in range(0, len(entrees), FEUILLE):
            lot = entrees[i:i + FEUILLE]
            feuilles.append(self._ajouter(b"<< /Limits [(%s) (%s)] /Names [%s] >>" % (lot[0][0], lot[-1][0], b" ".join(b"(%s) %s" % e for e in lot))))
        return self._ajouter(b"<< /Kids [%s] >>" % b" ".join(b"%d 0 R" % f for f in feuilles))

    def adresses(self, zones):
        """Une adresse par verset ; `zones` = {(sourate, verset): [(rang de la page dans ce fichier, boîte)]}."""
        entrees = []
        for (s, v), lieux in zones.items():
            rang, boite = lieux[0]
            haut = min(HAUTEUR, rectangle(boite)[3] + MARGE)
            entrees.append((f"{s}:{v}", b"[%d 0 R /XYZ 0 %d null]" % (self._pages[rang], haut)))
        return b"/Dests %d 0 R" % self._arbre(entrees)

    def joindre(self, nom, donnees, description):
        flux = zlib.compress(donnees, 9)
        fichier = self._ajouter(b"<< /Type /EmbeddedFile /Subtype /application#2Fjson /Params << /Size %d >> /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream"
                                % (len(donnees), len(flux), flux))
        piece = self._ajouter(b"<< /Type /Filespec /F (%s) /UF (%s) /Desc %s /AFRelationship /Data /EF << /F %d 0 R /UF %d 0 R >> >>"
                              % (nom.encode(), nom.encode(), texte_pdf(description), fichier, fichier))
        return b"/EmbeddedFiles %d 0 R" % self._arbre([(nom, b"%d 0 R" % piece)]), b"/AF [%d 0 R]" % piece

    def ecrire(self, fichier, catalogue=b""):
        info = self._ajouter(b"<< /Title " + texte_pdf(TITRE) + b" /Subject " + texte_pdf(SOURCE_TEXTE) + b" >>")
        self._objs[0] = b"<< /Type /Catalog /Pages 2 0 R /Lang (ar) /ViewerPreferences << /Direction /R2L >> " + catalogue + b" >>"
        self._objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{i} 0 R' for i in self._pages)}] /Count {len(self._pages)} >>".encode()
        with open(fichier, "wb") as f:              # écriture au fil de l'eau : le livre ne tient pas deux fois en mémoire
            f.write(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
            return self._ecrire_objets(f, info)

    def _ecrire_objets(self, f, info):
        """Les flux sont écrits tels quels ; les autres objets, par lots compressés (« object streams » de PDF 1.5), et la table des places aussi."""
        places, lot = [(0, 0, 65535)], []           # (genre, place ou numéro du lot, rang dans le lot)
        total = len(self._objs)
        numero_lot = total + 1

        def sortir(numero, corps):
            place = f.tell()
            f.write(b"%d 0 obj\n%s\nendobj\n" % (numero, corps))
            return place

        def vider():
            nonlocal numero_lot
            if lot:
                debuts, corps = [], b""
                for n, o in lot:
                    debuts.append(b"%d %d" % (n, len(corps)))
                    corps += o + b"\n"
                tete = b" ".join(debuts) + b"\n"
                lots.append(sortir(numero_lot, self._flux(f"/Type /ObjStm /N {len(lot)} /First {len(tete)}", tete + corps)))
                numero_lot += 1
                lot.clear()

        lots = []
        for n, o in enumerate(self._objs, 1):
            if b"stream\n" in o:
                places.append((1, sortir(n, o), 0))
                continue
            places.append((2, numero_lot, len(lot)))
            lot.append((n, o))
            if len(lot) == PAR_LOT:
                vider()
        vider()
        places += [(1, p, 0) for p in lots]
        x = f.tell()
        places.append((1, x, 0))
        table = b"".join(g.to_bytes(1, "big") + p.to_bytes(5, "big") + r.to_bytes(2, "big") for g, p, r in places)
        sortir(numero_lot, self._flux(f"/Type /XRef /Size {len(places)} /W [1 5 2] /Root 1 0 R /Info {info} 0 R", table))
        f.write(b"startxref\n%d\n%%%%EOF\n" % x)
        return f.tell()


def donnees_des_versets(pages):
    """(octets de versets.json, {(sourate, verset): [(rang de la page, boîte)]}) pour les pages données, dans l'ordre du fichier."""
    lieux, mots = {}, []
    for rang, n in enumerate(pages):
        v, m = X.zones(n)
        for s, a, boites in v:
            lieux.setdefault((s, a), []).extend((rang, b) for b in boites)
        mots += [[s, a, r, rang + 1, *rectangle(b)] for s, a, r, _, b in m]
    avis = [l.lstrip("# ").rstrip() for l in (SOURCE / "quran-uthmani-nu.txt").read_text(encoding="utf-8").splitlines() if l.startswith("#")]
    contenu = {
        "format": "Un rectangle vaut [gauche, bas, droite, haut] en points PDF, origine en bas à gauche de la page. Les pages sont numérotées à partir de 1.",
        "taille_page": [LARGEUR, HAUTEUR],
        "source_du_texte": [l for l in avis if l.strip("= ")],
        "versets": [{"sourate": s, "verset": a, "texte": " ".join(m for m, _ in versets()[s, a]), "zones": [{"page": r + 1, "rect": rectangle(b)} for r, b in l]}
                    for (s, a), l in lieux.items()],
        "mots_champs": ["sourate", "verset", "rang", "page", "gauche", "bas", "droite", "haut"],
        "mots": mots,
    }
    return json.dumps(contenu, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), lieux
