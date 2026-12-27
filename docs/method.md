# The method

1. [What I started from](#1-what-i-started-from)
2. [What did not work](#2-what-did-not-work)
3. [The law of the greys](#3-the-law-of-the-greys)
4. [From counts to curves](#4-from-counts-to-curves)
5. [The colours](#5-the-colours)
6. [What needed its own treatment](#6-what-needed-its-own-treatment)
7. [The frame and the ornament](#7-the-frame-and-the-ornament)
8. [Fast enough for 604 pages](#8-fast-enough-for-604-pages)
9. [One light PDF](#9-one-light-pdf)
10. [Proving it](#10-proving-it)
11. [Text that can be copied](#11-text-that-can-be-copied)
12. [The defects of the print](#12-the-defects-of-the-print)
13. [What is not perfect](#13-what-is-not-perfect)
14. [Doing it again](#14-doing-it-again)

One rule came before all the others: this is the Quran, no letter may change.
A sharp drawing of a wrong shape is worse than a blurred original. Two dots
must stay two dots, a hamza must stay a hamza, even in the smallest note.

## 1. What I started from

Two files of the same edition, the Tajweed Quran of Dar Al-Maarifah, Damascus:

| | Size | What it gave |
|---|---|---|
| A PDF enlarged by an AI, 3604 × 5904 pixels a page | 1.2 GB | The layout and the bookmarks |
| The digital edition, not enlarged, 300 dpi | 1.4 GB | Every letter, every colour, the frame |

The first one looks better at a glance. It is the wrong one to copy: the
enlargement filled in what it did not know, and lost small marks on the way,
such as the kasra of المؤمنون in the running headers of pages 342 to 349. So
the shapes come from the second file only.

The two do not line up exactly. Each page of the edition is registered on the
layout, first by its blue frame, then by correlation, and the matrix is kept
(`modeles/recalages.json`).

## 2. What did not work

**Tracing the enlarged file.** Smooth, and faithful to the wrong thing.

**Using a font.** The King Fahd Complex publishes fonts of the same
calligraphy, one per page of the Madinah mushaf. They come from a coarser
digitisation: closed eyes, heavier strokes. No public font or vector file of
this exact copy was found.

**Tracing the edges at mid-grey.** The usual way: call a pixel black when it is
more than half dark, follow the edge, smooth it. The letters came out too thin,
because mid-grey is not half ink, as the next section shows.

Measured on eight full pages, 594 words, as the share of the ink that falls in
the right place:

| | |
|---|---|
| King Fahd font | 87.8 |
| Tracing at mid-grey | 95.2 |
| Curves fitted to the greys | 98.3 |

## 3. The law of the greys

The pixels on the edge of a letter are neither black nor white. Their values
fall on a small number of levels, and there are 17 of them, from 0 to 16. That
is what a page looks like when a program draws outlines by testing 4 × 4
points in each pixel and adding up those that fall in the ink.

The levels are not evenly spaced in grey, but they are once the display curve
is undone:

```
ink = 1 - (grey / 255) ^ 1.775        and        count = 16 × ink
```

So a pixel of grey 128 is not half covered but about 70 %, and half ink is grey
173. An edge followed at mid-grey runs inside the letter: this is what made the
first tracing too thin.

![Pixels with their counts, and the curve that gives them back](images/grey-to-count.png)

The image is no longer a picture of the letter. It is a table of measurements
of it, 16 levels deep, made by the very outlines I was looking for. The code is
in `outils/comptes.py`: one function reads the counts from the greys, another
draws curves the publisher's way and counts again.

## 4. From counts to curves

For each sign, the question becomes: which is the simplest curve that gives
back exactly these counts?

1. **A first outline** follows the edge, corners kept (`outils/trace.py`).
2. **Every contour moves along its normals.** Each pixel pulls on it, harder
   and harder as long as its count is wrong, and lets go once it is right. In
   return, a penalty on changes of curvature keeps the line smooth. It is
   lifted at the sharp corners, so that they stay sharp (`outils/precision.py`).
3. **Neighbours are fitted together.** Two signs that share a pixel share its
   count.
4. **If a cluster of wrong pixels remains**, the group starts again from other
   first outlines, and the best result wins.
5. **Horns and folds smaller than a pixel** are removed, unless the pixels ask
   for them (`outils/nettoyage.py`).

How strong should the smoothing be? Too little and the curve trembles to please
the noise; too much and it betrays the letter. It was set on hidden pixels:
some are kept out of the fit, and the setting that predicts them best is kept.

Moving contours cannot create one. When a sign is missing from the first
outline, or a tiny ring is filled in, the fit cannot repair it. So any piece of
writing whose ink does not come back is traced again from scratch
(`outils/ecritures.py`).

## 5. The colours

Each rule of the tajweed has its colour, and a single stroke can carry two or
three. The publisher coloured the letters by cutting them with straight lines:
580 boundaries out of the 589 measured are vertical to a sixteenth of a pixel.

So the boundaries are not traced. Each one is found as a straight line, from
the share of each ink in the pixels it crosses (`outils/coupes.py`).

Where two colours meet, the original sometimes shows a pale slit thinner than
half a pixel, left by the cut. It is closed.

## 6. What needed its own treatment

- **The small squares** at the stopping places are drawn over the letters.
  They are lifted out before the fit, then drawn after the letters. Their four
  sides have the same thickness, read where no letter touches them.
- **Grey letters** (not pronounced) have their own full ink, so their own scale
  of counts.
- **Titles, headers and page numbers** are judged as strictly as the text.
- **Pages 1 and 2** were damaged by the publisher: the image was reduced, then
  enlarged again by copying one row and one column in seven. Once the pattern
  was found, the copies were removed, and the letters traced on what is left
  (`outils/dedouble.py`).
- **The notes under pages 1 and 2** are too small to trace. Their typeface was
  identified, and they were set again over the scan. Their bold words are the
  page's own large text, reduced.

## 7. The frame and the ornament

The frame repeats one motif 230 times a page. It was recovered by crossing its
repetitions: each one falls differently between the pixels, and together they
tell more than any of them (`essais_methode/tuile_cadre.py`). It is drawn once,
clean, and laid down at the nearest quarter of a pixel. The banners, the
corners and the legend were made the same way.

## 8. Fast enough for 604 pages

The fit moves every contour of every letter, again and again. It began in
Python compiled with Numba, which was enough for a page but not for a book. The
core was rewritten in Rust (`rapide/`), then for the graphics card in CUDA
(`rapide_gpu/`), which tries thousands of candidates at once. One process talks to the card; the ones drawing the pages hand it their
letters and wait (`outils/serveur_gpu.py`).

The curves are kept, indexed by the pixels they came from. Changing the frame
or the assembly does not compute a single letter again.

## 9. One light PDF

- **The letters go into fonts**, one small set per page (`outils/police_page.py`):
  the same curves, three times lighter than drawing instructions.
- **The motif of the frame** took nine tenths of the display time, being drawn
  again 230 times. Turned into one character of a font shared by the whole
  book, it is kept by the viewer: 0.13 s a page instead of 1.35 s
  (`outils/allegement.py`).

1.2 GB became 137 MB.

## 10. Proving it

A page enters the book only after four checks that do not share their
reasoning:

1. **Overlay.** The finished PDF is read back, rendered the publisher's way,
   and compared with the original pixel by pixel. Nothing is smoothed or
   tolerated: every pixel is classed, and every visible gap is listed
   (`superposer.py`).
2. **Another renderer.** Ghostscript displays the PDF, and shapes and colours
   are compared again. This step knows nothing of how the page was drawn
   (`verifier.py`).
3. **The font as a witness.** Every letter, dot and mark the King Fahd font
   expects on the page must have its ink, and every ink its sign. The font
   never draws anything (`controler.py`).
4. **The eye.** Each alert left is looked at, original and drawing side by side,
   and either corrected or explained in writing (`modeles/examens.json`). An
   explanation is only valid for that exact drawing: change the page and the
   question comes back.

The checks are checked too: the tests inject faults, a missing dot or a shifted
mark, and require them to be refused (`tests/`).

Then the assembled book itself is laid over the 604 originals once more, in
case the assembly changed anything (`superposer_livre.py`). It did not.

![A line in the original, in our PDF, and the difference](images/overlay.png)

| Pages 3 to 604 | Identical | Within 1/16 | Visible at most |
|---|---|---|---|
| Letters, 301 million pixels | 96.8 % | 99.7 % | 0.03 % |
| Titles, headers, numbers | 98.5 % | 99.8 % | 0.03 % |
| Frame and ornament | 79.1 % | 90.4 % | 1.5 % |

## 11. Text that can be copied

The drawing is only shapes. Under it lies an invisible text, so that a verse
can be selected, searched and copied, down to one vowel mark.

![A verse selected in Chrome](images/selection.png)

- **The text** is Tanzil's, in Uthmani script, unmodified. It was compared
  letter by letter with the King Fahd Complex's.
- **The place of each letter** is found by comparing the ink of the line with
  the same words written in a font whose letters are known. The comparison
  stretches freely, because the calligrapher lengthens the joins to fill the
  line (`outils/calage_lettres.py`).
- **The order in which it is written** matters more than it seems. Viewers do
  not rebuild Arabic the same way: one glues the words together, another copies
  them backwards, a third swaps the marks. A single order suits Chrome,
  Firefox, Qt and Xpdf, and it is explained at the top of
  `outils/couche_texte.py`.
- **Verses and words have their rectangles**, in a `versets.json` attached to
  the PDF, and every verse has an address: `file.pdf#nameddest=2:255`.

The whole book was then copied out of PDFium and Xpdf and compared with
Tanzil: 6 348 verses and basmalas, no difference.

## 12. The defects of the print

The rule was to reproduce the print, and to repair only what is plainly an
accident. The repairs made by hand are listed with their reason in
`modeles/retouches.json`.

Repaired:

- Page 543: a white scratch across several words. The ink was restored pixel by
  pixel from what was left. Averaging the rows above and below had been tried,
  and it damaged a tooth of a nun
- Page 312: a snag. 21 verse numbers: specks of dust beside them
- Page 2: colours turned by the export in the lower part
- Black or grey rims left by the publisher along coloured letters
- Pages 268 to 299: a very pale vertical seam through the whole page

Kept as printed:

- Page 57: a frame that leans by one pixel over its height
- Pages 591 and 598 to 604: a header half a pixel higher than the frame
- Two medallions with a thicker line, on pages 31 and 296
- The stopping signs, where this edition differs from the Madinah one

## 13. What is not perfect

- **Pages 1 and 2** are less certain than the others, because their source is
  damaged: 86 % of their text's pixels are within 1/16.
- **The frame** is one clean motif, where the print has 230 slightly different
  ones. It was a choice, and it shows in the numbers.
- **The outlines are the simplest ones** that give back the pixels, not the
  publisher's own. From the pixels alone, nobody could tell them apart, but
  they are not the same file.
- **Viewers**: the text layer was tried in Chrome, Firefox, Qt and Xpdf, not in
  Acrobat, on phones or in Apple's Preview.

## 14. Doing it again

You need your own copies of the two source files, the King Fahd fonts and the
Tanzil text, at the places given in
[reconstruction/LISEZMOI.md](../reconstruction/LISEZMOI.md) (in French), which
also describes each command. In short:

```
pip install -r requirements.txt     Python 3.9
cargo build --release               in rapide/ and rapide_gpu/
python prechauffer.py 9 3-604       the curves, on the graphics card
python produire.py 8 1-604          draws and checks every page
python construire_texte.py 8        places the letters of the text
python assembler.py                 the book
python superposer_livre.py 6        the last overlay
python controler_texte.py 6         the text, read back
python -m unittest discover -s tests
```

It also calls Ghostscript (10.05) and Xpdf's `pdftotext`. CUDA (12.6) is
optional: without it, the same curves are computed by the processor.

The shapes measured on the print (frame, banners, titles) are not in the
repository, as they belong to the publisher's drawing. The `construire_*.py`
scripts measure them again.
