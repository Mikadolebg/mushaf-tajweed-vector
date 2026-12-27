"""Relit une page du livre assemblé : son dessin, comme `interprete.Livre` relit une page seule, et la preuve que le texte ajouté ne se voit pas."""
import re
import zlib
from arbre_pdf import _REF, _valeur
from couche_texte import NOM as NOM_TEXTE
from interprete import JETON, Livre, Police, compiler
from livre_pdf import APRES, AVANT

_CHAINE = rb"\((?:[^\\()]|\\[\\()r])*\)"
_TEXTE = re.compile(rb"q [\d.]+ 0 0 -[\d.]+ 0 \d+ cm\nq BT 3 Tr /" + NOM_TEXTE.encode() + rb" \d+ Tf\n(?:(?:/S BMC EMC\n)?1 0 0 -1 \d+ \d+ Tm " + _CHAINE + rb" Tj\n)+ET Q\nQ", re.S)


class LivreAssemble(Livre):
    """Les largeurs et les noms de glyphes y sont partagés, et chaque page a deux flux : texte invisible, puis dessin."""

    def police(self, num):
        d = self.pdf.objet(num)
        if b"/Type0" in d:                  # celle du texte invisible : le dessin ne s'en sert pas
            return None
        description = self.pdf.objet(int(_REF.match(_valeur(d, b"FontDescriptor"))[1]))
        codage = self.pdf._resoudre(_valeur(d, b"Encoding"))
        noms = [x.decode("latin1") for x in re.findall(rb"/(g\d+)", _valeur(codage, b"Differences"))]
        return Police(self._flux(int(_REF.match(_valeur(description, b"FontFile3"))[1]))), noms

    def flux(self, rang):
        """(texte invisible, dessin), en octets."""
        texte, dessin = (int(n) for n in _REF.findall(_valeur(self.pdf.objet(self.pages[rang]), b"Contents")))
        return self._flux(texte), self._flux(dessin)

    def page(self, rang):
        texte, dessin = self.flux(rang)
        if not _TEXTE.fullmatch(texte):     # mode 3 (ni rempli, ni tracé) d'un bout à l'autre, et rien d'autre que du texte
            raise ValueError(f"page {rang + 1} : le flux de texte contient autre chose que du texte invisible")
        num, formes = self.pages[rang], {}
        for nom, n in self._sous_dico(num, b"XObject").items():
            if n not in self._formes:
                boite = [float(v) for v in _valeur(self.pdf._dico(n), b"BBox")[1:-1].split()]
                jetons = JETON.findall(self._flux(n))
                self._formes[n] = boite, jetons, compiler(jetons)
            formes[nom] = self._formes[n]
        return self._sans_marques(JETON.findall(dessin)), formes, {nom: self.police(n) for nom, n in self._sous_dico(num, b"Font").items()}

    @staticmethod
    def _sans_marques(jetons):
        """Dessin sans les marques qui le déclarent hors du texte ; elles doivent l'entourer tout entier."""
        avant, apres = AVANT.encode().split(), APRES.encode().split()
        tete = next(i for i, j in enumerate(jetons) if j == b"cm") + 1
        fin = len(jetons) - 1 - len(apres)
        if jetons[tete:tete + len(avant)] != avant or jetons[fin:] != [*apres, b"Q"]:
            raise ValueError("le dessin n'est pas déclaré hors du texte")
        return [*jetons[:tete], *jetons[tete + len(avant):fin], b"Q"]
