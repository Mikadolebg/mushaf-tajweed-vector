"""Fabrique et vérifie une série de pages : python produire.py PROCESSUS [--sans-police] [--sans-gpu] [N | A-B]...

--sans-gpu : laisse la carte graphique à un autre programme (prechauffer.py) ; deux à la fois débordent sa mémoire.

Quatre étapes par page : dessin, superposition au pixel (superposer.py), vérification par un autre logiciel de rendu (verifier.py), contrôle par la police (sauf pages 1 et 2, enluminées).
Une étape est refaite dès que son propre code change ; un nouveau dessin identique au précédent garde ses contrôles. Une page est conforme si aucune alerte ne reste sans explication."""
import gzip
import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "outils"))
import controler                        # noqa: E402
import examens                          # noqa: E402
import reconstruire as R                # noqa: E402
import reconstruire_ouverture as O      # noqa: E402
import superposer                       # noqa: E402
from priorite import ceder, discret     # noqa: E402
from serveur_gpu import Serveur         # noqa: E402
from verifier import verifier_page      # noqa: E402

OUTILS_DESSIN = ("ajustement", "bandeaux", "cadre", "canaux", "comptes", "contour_sain", "couleurs", "coupes", "decor", "ecritures", "exactitude", "finesse", "geometrie", "glyphes", "lettres", "medaillon", "morceaux",
                 "nettoyage", "noeuds", "noms", "notes", "pdf", "police_page", "rapide", "soudures", "source_authentique", "source_pdf", "trace")
DESSIN = (*(f"outils/{m}.py" for m in OUTILS_DESSIN), "reconstruire.py", "rapide/target/release/rapide.dll", "modeles/cadre.json", "modeles/decor_authentique.npz",
          "modeles/noms.json")
SUPERPOSITION = ("superposer.py", *(f"outils/{m}.py" for m in ("arbre_pdf", "comptes", "contour_sain", "geometrie", "interprete", "source_authentique", "source_pdf")))
OUVERTURE = (*DESSIN, "outils/enluminure.py", "outils/dedouble.py", "reconstruire_ouverture.py")
VERIFICATION = ("verifier.py", *(f"outils/{m}.py" for m in ("canaux", "couleurs", "geometrie", "glyphes", "source_authentique", "source_pdf")))
POLICE = ("controler.py", "modeles/signes.npz", "modeles/decor_authentique.npz", *(f"outils/{m}.py" for m in ("appariement", "calage", "controle", "glyphes", "morceaux")))
PAGES_OUVERTURE = (1, 2)


def sans_date(dll):
    """Octets d'une bibliothèque compilée, sans la date, l'identifiant ni le compteur propres à chaque compilation : le même code garde la même empreinte."""
    date = int.from_bytes(dll[60:64], "little") + 8                 # en-tête PE : TimeDateStamp, recopié ailleurs dans le fichier
    d = bytearray(dll.replace(dll[date:date + 4], bytes(4)))
    if (i := d.find(b"RSDS")) >= 0:
        d[i + 4:i + 24] = bytes(20)
    return bytes(d)


def empreinte(noms):
    h = hashlib.sha1()
    for f in noms:
        contenu = (RACINE / f).read_bytes()
        h.update(sans_date(contenu) if f.endswith(".dll") else contenu)
    return h.hexdigest()[:12]


def versions():
    return {"dessin": empreinte(DESSIN), "ouverture": empreinte(OUVERTURE), "superposition": empreinte(SUPERPOSITION), "verification": empreinte(VERIFICATION), "police": empreinte(POLICE)}


def de_page(n, v):
    """Versions qui concernent la page n."""
    if n in PAGES_OUVERTURE:                    # leur module dessine et vérifie à la fois
        return {"dessin": v["ouverture"], "superposition": v["superposition"], "verification": v["verification"] + v["ouverture"]}
    paires = hashlib.sha1(json.dumps([R.paires_a_separer(n), R.retouches_de(n)]).encode()).hexdigest()[:6]        # relevées page par page : seules celles qui changent sont refaites
    return {"dessin": f"{v['dessin']}-{paires}", "superposition": v["superposition"], "verification": v["verification"], "police": v["police"]}


def a_refaire(b, v, avec_police):
    """Étapes à exécuter pour une page dont `b` est le bilan précédent ({} si aucun) ; `v` : versions de cette page."""
    w = b.get("versions", {})
    if "echec" in b or w.get("dessin") != v["dessin"]:
        return [e for e in v if e != "police" or avec_police]
    return [e for e in v if w.get(e) != v[e] and (e != "police" or avec_police)]


def empreinte_flux(n):
    return hashlib.sha1(R.fichiers(n)[0].read_bytes()).hexdigest()


@lru_cache
def empreinte_communes():
    """Empreinte des formes partagées par toutes les pages : elles comptent dans l'aspect de chacune."""
    formes = json.loads((RACINE / "modeles" / "formes.json").read_text(encoding="utf-8"))["formes"]
    return hashlib.sha1(json.dumps(formes, sort_keys=True).encode()).hexdigest()[:12]


def empreinte_lecture(page):
    """Empreinte de ce que le contrôle par la police lit de la page : encre, carrés, médaillons."""
    h = hashlib.sha1(np.packbits(page.img > 0).tobytes())
    h.update(json.dumps([page.zone, page.cadres, page.med], default=int).encode())
    return h.hexdigest()[:12]


def empreinte_lettres(n):
    """Empreinte des lettres tracées de la page (sans les ornements, ni les cartouches)."""
    f = R.fichiers(n)[2]
    return hashlib.sha1(gzip.decompress(f.read_bytes())).hexdigest()[:12] if f.exists() else None


def acquises(ancien, nouveau, v):
    """Étapes qui restent valables après un nouveau dessin : celles du code actuel, si ce qu'elles lisent est identique à l'octet près.

    La vérification lit la page entière ; le contrôle par la police, les lettres tracées et l'encre de l'original."""
    if "echec" in ancien:
        return {}
    meme = lambda *cles: all(ancien.get(k) is not None and ancien.get(k) == nouveau.get(k) for k in cles)
    valables = [e for e, cles in (("superposition", ("flux", "communes")), ("verification", ("flux", "communes")), ("police", ("lettres", "lecture"))) if meme(*cles)]
    return {e: w for e, w in ancien.get("versions", {}).items() if e in valables and w == v.get(e)}


def conforme(n, b, v):
    """Dessinée, vérifiée et contrôlée par le code actuel, sans alerte inexpliquée."""
    return "echec" not in b and b.get("versions") == v and not examens.restantes(n, b)


def _executer(n, b, v, etapes):
    page = R.preparer(n) if n not in PAGES_OUVERTURE and {"dessin", "police"} & set(etapes) else None
    faites = dict(b.get("versions", {}))
    if "dessin" in etapes:
        neuf = {"page": n, "dessin": O.dessiner_page(n) if n in PAGES_OUVERTURE else R.dessiner_page(page), "flux": empreinte_flux(n),
                "communes": empreinte_communes(), "lecture": empreinte_lecture(page) if page else None,
                "lettres": empreinte_lettres(n)}
        faites = acquises(b, neuf, v)
        b = {**(b if faites else {}), **neuf}
        etapes = [e for e in etapes if e not in faites]
    if "superposition" in etapes:
        b = {**b, "superposition": O.superposer(n) if n in PAGES_OUVERTURE else superposer.superposer(n)[0]}
    if "verification" in etapes:
        r = O.verifier(n) if n in PAGES_OUVERTURE else verifier_page(n, R.fichiers(n)[1])
        b = {**b, "formes": r["formes"], "plages_de_couleur": r["plages_de_couleur"], "ecarts": r["ecarts"]}
    if "police" in etapes:
        anomalies, infos = controler.controler_page(page)
        b = {**b, "anomalies": anomalies, "police": infos}
    return {**b, "versions": {**faites, **{e: v[e] for e in etapes}}}


def une(n, v, avec_police):
    f = R.SORTIE / f"page{n:03d}.json"
    b = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    v = de_page(n, v)
    flux = R.fichiers(n)[0]
    if b and "echec" not in b and not (flux.exists() and empreinte_flux(n) == b["flux"]):       # dessin retouché ou perdu depuis
        b = {}
    etapes = a_refaire(b, v, avec_police)
    t = time.time()
    if etapes:
        try:
            if "dessin" in etapes:
                R.effacer_page(n)
            b = json.loads(json.dumps(_executer(n, b, v, etapes), default=lambda x: x.item()))
        except Exception:               # noqa: BLE001  l'échec est écrit dans le bilan, jamais tu
            b = {"page": n, "echec": traceback.format_exc()}
    b["conforme"] = conforme(n, b, v)
    f.write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
    return n, b, time.time() - t


def pages(args):
    for a in args:
        d, _, f = a.partition("-")
        yield from range(int(d), int(f or d) + 1)


def resume(n, b):
    if "echec" in b:
        return "ECHEC " + b["echec"].strip().splitlines()[-1]
    alertes = examens.restantes(n, b)
    if alertes:
        return json.dumps(alertes, ensure_ascii=False)[:700]
    return "conforme" if b["conforme"] else "dessin vérifié"


if __name__ == "__main__":
    police = "--sans-police" not in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    v, liste = versions(), list(pages(args[1:]))
    ok = 0
    R.formes_communes(R.Pdf())          # une seule fois, avant que les processus ne les lisent
    ceder()
    with nullcontext() if "--sans-gpu" in sys.argv else Serveur(), ProcessPoolExecutor(int(args[0]), initializer=discret) as ex:       # le serveur ne prend la carte graphique que s'il reste des courbes à calculer
        for i, r in enumerate(as_completed([ex.submit(une, n, v, police) for n in liste]), 1):
            n, b, s = r.result()
            ok += b["conforme"]
            print(f"[{i}/{len(liste)}] p{n} {s:.0f} s : {resume(n, b)}", flush=True)
    print(f"{ok} conformes sur {len(liste)}")
