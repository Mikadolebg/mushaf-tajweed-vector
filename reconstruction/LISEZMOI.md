# Reconstruction vectorielle du mushaf

604 pages redessinées en courbes à partir de l'édition numérique non agrandie, aux couleurs exactes de l'éditeur.

## Le principe
L'éditeur a rendu ses lettres sur une grille de 4 x 4 points par pixel, et additionné les encres dans une échelle connue (`outils/comptes.py`).
Chaque gris de l'original dit donc combien de points sur seize tombent dans la lettre. Les courbes sont ajustées jusqu'à redonner ces comptes.
Rien n'est embelli : là où les pixels ne disent rien, la courbe la plus simple est choisie, réglée sur des pixels cachés au calcul.

## Refaire le livre
0. `python prechauffer.py 9 3-604` : calcule les courbes exactes sur la carte graphique, et les garde dans `cache-courbes/`. Facultatif : l'étape suivante le ferait aussi.
1. `python produire.py 8 1-604` : dessine, superpose, vérifie et contrôle chaque page ; reprend où il s'était arrêté.
2. `python bilan.py` : compte versets, bandeaux, basmalas, prosternations et signets du livre entier.
3. `python construire_texte.py 8` : place chaque lettre du texte à copier sur les 604 pages (10 minutes). À refaire seulement si le dessin ou le texte source change.
4. `python assembler.py` : réunit les pages dans `../Mushaf-Tajwid-vectoriel.pdf`, avec les signets, le texte et les zones des versets. Refuse toute page non certifiée.
5. `python superposer_livre.py 6 [fichier.pdf]` : superpose les 604 pages du livre assemblé à l'original. Lettres, titres et alertes doivent être exactement ceux des pages contrôlées une à une, et le texte ajouté doit être invisible.
6. `python controler_texte.py 6 [fichier.pdf]` : relit le texte de chaque page avec PDFium (Chrome) et Xpdf (ancêtre de Poppler, lecteur courant sous Linux), et le compare au Coran, au caractère près.

`python -m unittest discover -s tests` : tests rapides, dont des fautes injectées que la vérification doit refuser.

## Les quatre étapes d'une page
- **Dessin** (`reconstruire.py`, et `reconstruire_ouverture.py` pour les pages 1 et 2) : lettres, couleurs, cadre, bandeaux, médaillons, carrés d'arrêt, notes de marge. Écrit `sortie/pageNNN.flux` et `.pdf`.
- **Superposition** (`superposer.py`) : le fichier PDF est relu et rendu au procédé de l'éditeur, puis comparé à l'original pixel par pixel. Signale tout manque ou excès d'encre, et toute épine ou repli d'un contour.
- **Vérification** (`verifier.py`) : le PDF est affiché par Ghostscript et comparé à l'original, formes et couleurs, y compris le cadre, la légende et les cartouches. N'utilise rien du dessin.
- **Contrôle par la police** (`controler.py`) : chaque lettre, point et signe de la police de référence QPC V1 doit avoir son encre, et réciproquement. La police ne sert jamais à dessiner.

Le bilan de chaque page est dans `sortie/pageNNN.json`. Une étape est refaite dès que son code change ; recompiler `rapide/` sans changer son code ne compte pas. Un dessin refait à l'identique, à l'octet près, garde ses contrôles.
`python temoin.py 6 1-604` : second avis facultatif, contre le PDF agrandi.

## Le calcul des courbes
- `outils/exactitude.py` lit les comptes de points et réunit les signes voisins ; `outils/nettoyage.py` ôte ensuite les cornes de moins d'un pixel.
- Un groupe de signes qui garde un amas de pixels faux est ajusté de nouveau depuis d'autres départs (`insister`), et le meilleur l'emporte.
- `outils/ecritures.py` : l'ajustement déplace des contours, il n'en crée pas. Un titre, ou un signe isolé, dont il manque un morceau est donc retracé en entier d'après l'original.
- `rapide/` (Rust) : l'ajustement, sur le processeur. `cargo build --release`.
- `rapide_gpu/` (Rust et CUDA) : le même, par milliers d'essais à la fois sur la carte graphique, confiés par `outils/serveur_gpu.py`. `cargo build --release`, puis `compiler.bat`.
- `outils/coupes.py` : l'éditeur a coloré ses lettres en les coupant par des lignes droites ; chaque coupe est retrouvée comme une droite, d'après la part de chaque encre dans les pixels.
- Le filet d'un carré d'arrêt passe par-dessus les lettres, sauf rares exceptions reconnues à la couleur : il en est retiré avant l'ajustement, puis dessiné après elles. Ses quatre côtés ont la même épaisseur, lue là où aucune lettre ne les touche.
- Au-delà d'une coupe, un pixel qui porte clairement l'encre de l'autre lettre garde sa couleur : l'éditeur n'a coupé que le trait.
- Les lettres sont rangées dans des polices propres à chaque page (`outils/police_page.py`) : mêmes courbes, trois fois plus légères.
- Vitesse d'affichage : le motif du cadre est posé 230 fois par page. Répété comme une forme PDF, il prenait neuf dixièmes du temps d'affichage. `outils/allegement.py` en fait un petit caractère de police commun à tout le livre, dont les lecteurs gardent l'image : 0,13 s par page au lieu de 1,35. Les fichiers `sortie/pageNNN.pdf`, eux, restent lents.
- Le cadre, la légende et les bandeaux (`outils/cadre.py`, `construire_cadre.py`) sont posés au quart de pixel. Leur motif a été retrouvé en recoupant ses répétitions (`essais_methode/`).

## Le texte à sélectionner et à copier
- Texte : Tanzil, écriture othmanienne (`texte-source/`), pris tel quel, sans les signes d'arrêt : cette édition imprime les siens. Il est comparé lettre à lettre à celui du Complexe du Roi Fahd.
- `outils/texte_coran.py` range les 77433 mots dans l'ordre des glyphes de la police QPC V1 : la page et le verset de chaque mot en viennent.
- `outils/calage_lettres.py` trouve la place de chaque lettre : l'encre de la ligne est comparée, avec un alignement élastique, aux mêmes mots écrits avec la police du Complexe. Le contrôle par la police donne une seconde mesure ; quand elles divergent, la forme des mots tranche.
- `outils/couche_texte.py` écrit ce texte, invisible, avec une police sans dessin. Son en-tête explique l'ordre d'écriture, seul à convenir à la fois à Chrome, Firefox, Qt et Xpdf.
- Le dessin, lui, est déclaré hors du texte : sans cela, les lecteurs copieraient ses glyphes comme des symboles sans sens.
- Zones des versets et des mots : `versets.json`, joint au PDF. Adresse d'un verset : `fichier.pdf#nameddest=2:255`.
- Licence de Tanzil : texte non modifié, source et lien indiqués ; ils sont dans les propriétés du PDF et dans `versets.json`, et doivent y rester.

## Alertes expliquées
`modeles/examens.json` : alertes regardées à l'oeil, avec leur motif. Une entrée ne vaut que pour la zone, le type et le dessin examinés (empreinte de son flux).
`modeles/retouches.json` : défauts d'impression réparés, avec leur motif : rayure de la page 543, accroc de la page 312, poussières à côté de 21 numéros de verset. Seules les pages qu'il concerne sont refaites quand il change.

## Particularités de l'original
- Page 543 : une rayure blanche d'un quart à un pixel, colonnes 538 à 785 de l'image, coupait plusieurs mots. L'encre est rétablie pixel par pixel d'après celle qui reste, jamais en mêlant les rangées voisines : cela abîmait la dent du nûn et le bout du ‘ayn.
- Pages 268 à 299 : couture verticale très pâle (deux seizièmes) à travers toute la page, laissée par l'éditeur ; non reproduite.
- Pages 1 et 2 : l'éditeur a réduit leur image (flou symétrique de deux pixels), puis l'a agrandie en recopiant une rangée et une colonne sur sept. `outils/dedouble.py` retire ces copies ; les lettres sont tracées à mi-gris, leur vrai bord, et les écritures et cernes plus fins qu'un pixel sont restitués, flou défait. La superposition refait la même réduction.
- Cadre : fines lignes pâles entre deux motifs, défaut de rendu de l'éditeur, non reproduites.
- Page 2 : dans un rectangle en bas de page, l'export a fait virer l'or, le bleu et le rose de l'enluminure, trois pastilles de la légende et des lettres grises. Leurs couleurs sont rétablies ; le dessin est celui de la page.
- Pages 207 et 312 : macule ou manque d'encre dans le bandeau ; il est dessiné comme les autres.
- Pages 262, 267, 282, 293 et 396 : même bandeau, mais aux bords adoucis autrement ; la superposition le signale.
- Pages 591 et 598 à 604 : grand cartouche d'en-tête, rapporté par l'éditeur un demi-pixel plus haut que le cadre ; reproduit.
- Page 57 : cadre imprimé penché d'un pixel sur sa hauteur ; reproduit.
- Page 5 : pastilles dorées du côté droit du cadre décalées ; dessinées comme sur les autres pages.
- 58 médaillons ont le bas noir ; ceux du verset 200 page 31 et du verset 25 page 296 ont un trait plus épais : reproduits.
- Fentes pâles de moins d'un demi-pixel entre deux couleurs d'un même trait, laissées par la découpe : comblées. Sept d'entre elles (pages 42, 258, 267, 270, 391, 434 et 436) le sont par `modeles/retouches.json`.
- Liserés noirs ou gris laissés par l'éditeur au bord de lettres colorées : non reproduits.
- Pages 26, 64, 77, 92, 251, 268 et 344 : une note de lecture de la marge déborde sur le cadre. La page étant un recadrage de l'édition, la note y est coupée au bord ; elle est entière dans le fichier.
- L'éditeur imprime parfois un autre signe d'arrêt que l'édition de Médine 1405H, et jamais son petit « lâ ».

## Sources
- `../source-authentique/Hafs-Mushaf.pdf` : dessin, couleurs et décor (affiché à 300 ppp, gardé dans `cache-authentique/`).
- `../QuranHighQualityWithBookmark.pdf` : mise en page et signets. Jamais modifié ; ses lettres, agrandies par IA, ne sont pas recopiées.
- `polices-v1/` : police QPC V1, pour le contrôle, et pour savoir quel mot est sur quelle page.
- `texte-source/` : texte de Tanzil (tanzil.net), texte et police du Complexe du Roi Fahd (dépôt GitHub thetruetruth/quran-data-kfgqpc).

## Préparer les modèles (déjà fait)
`construire_modeles.py`, `construire_signes.py`, `precalcul.py`, `precalcul_polices.py`, `signets.py`, `construire_formes_mots.py`.
`modeles/medaillons.json` et `modeles/genres_glyphes.json` : place des médaillons, et genre de chaque glyphe des polices de page ; relevés une fois sur les pages dessinées.
