# mushaf-tajweed-vector

A mushaf is a printed copy of the Quran. In the one this project is about, the
Tajweed Quran of Dar Al-Maarifah, in Damascus, the letters are coloured to show
how to recite them: where to lengthen a vowel and for how long, where the sound
passes through the nose, which letters are written but not pronounced. These
rules of recitation are called tajweed.

I redrew its 604 pages so that they stay sharp at any size, without changing a
letter. This page explains how it was done, from the attempts that failed to
the checks on the finished book. You don't need to know anything about fonts or
image files to follow.

**[Download the PDF](https://github.com/Mikadolebg/mushaf-tajweed-vector/releases/latest/download/Mushaf-Tajwid-vectoriel.pdf)** (604 pages, 137 MB)

<p align="center"><img src="docs/images/page.png" alt="Page 50 of the finished PDF" width="440"></p>

You can zoom in as far as you like. You can also select a verse and copy it
with its vowels, search for a word, or go to one of the 114 chapters, called
surahs, from the bookmarks. If you open the file in a browser such as Chrome,
you can also go straight to a verse: at the end of the address, after `.pdf`,
add `#nameddest=2:255` for verse 255 of surah 2.

1. [Why the pages had to be redrawn](#why-the-pages-had-to-be-redrawn)
2. [No letter may change](#no-letter-may-change)
3. [What I tried first](#what-i-tried-first)
4. [Where the grey pixels come from](#where-the-grey-pixels-come-from)
5. [From the counts back to the curve](#from-the-counts-back-to-the-curve)
6. [The colours](#the-colours)
7. [The parts that needed their own solution](#the-parts-that-needed-their-own-solution)
8. [The frame](#the-frame)
9. [Getting through 604 pages](#getting-through-604-pages)
10. [Putting the book together](#putting-the-book-together)
11. [How I know that no letter changed](#how-i-know-that-no-letter-changed)
12. [The text you can copy](#the-text-you-can-copy)
13. [What I repaired, and what I left as printed](#what-i-repaired-and-what-i-left-as-printed)
14. [What is not perfect](#what-is-not-perfect)
15. [The code, and doing it again](#the-code-and-doing-it-again)

## Why the pages had to be redrawn

I started with a PDF of this mushaf that weighed 1.2 GB. Each of its pages was
a picture, that is, a grid of small coloured squares, the pixels. When you zoom
in on a picture, you end up seeing the squares. To push that limit back, the
pages had been enlarged by an AI program to 3604 × 5904 pixels each. They
looked sharper, but the file was so heavy that it was slow to read.

There is another way to store a letter, which is to describe its outline: a
list of curves that says where the edge starts, how it bends and where it ends.
A program can redraw the letter from that list at any size, and it is always
sharp. The list also takes far less room than the picture. The fonts on your
computer work like this. Images stored this way are called vector images, and
that is where the name of this project comes from.

I looked for the outlines of this mushaf and found no public copy of them, only
pictures. So they had to be recovered from a picture.

## No letter may change

This is the Quran, so I set one rule before anything else: no letter may
change, even slightly.

Arabic makes that rule demanding. The letters ب, ت and ث have the same body.
What tells them apart is one dot below, two dots above or three dots above.
Vowels are short strokes written over and under the letters, and a hamza is
hardly bigger than a dot. If a program smooths a small sign a little too much,
it turns into another sign. Outlines make this worse, because they are always
sharp. In a blurred picture you can see that a sign is unclear. With a wrong
outline, you would see a clean sign and have no reason to doubt it.

The enlarged PDF had already made that kind of mistake. This is the title at
the top of page 342, سورة المؤمنون, in three versions. Look inside the red
circles.

<p align="center"><img src="docs/images/ai-damage.png" alt="The same title in the enlarged PDF, in the publisher's file, and redrawn" width="620"></p>

The circle on the left holds a hamza, and the one on the right the two dots of
the letter ة. In the enlarged PDF, the hamza has become a blob and the two dots
have become a bar. An AI that enlarges a picture has to make up the pixels that
are missing, and here it made up the wrong ones.

So I looked for the same edition as it was before being enlarged, and found it
as another PDF. Its pages are pictures too, but smaller, 2067 × 2953 pixels.
That is the second version above, and I call it "the publisher's file" in the
rest of this page. It looks rougher, but nothing in it was made up, so every
letter was redrawn from it. I kept the enlarged PDF for two things only, the
layout of the pages and the bookmarks.

The two files don't line up exactly. Each page of the publisher's file is first
placed over the same page of the enlarged PDF, using the blue frame, then the
text itself, until the two match.

## What I tried first

My first idea was to avoid drawing at all. The King Fahd Complex, which prints
the Quran in Madinah, publishes fonts made from the same handwriting. I could
have typed the text with them and coloured it. But those fonts were made
separately, from a coarser copy. Their strokes are heavier, and the small
openings inside some letters are closed. The pages would have been close to
this mushaf without being the same.

Then I had the enlarged PDF traced by a program. That gives very smooth
outlines of what the AI had guessed.

Then I traced the publisher's file, in the usual way. A tracing program decides
that a pixel belongs to the letter if it is darker than mid-grey, follows the
edge of the pixels it kept, and smooths the line. This time the letters had the
right shape, but they were all slightly too thin.

To compare the methods I took eight whole pages, 594 words, laid each result
over the publisher's file, and measured how much of the ink was in the same
place:

| | Ink in the same place |
|---|---|
| Font of the King Fahd Complex | 87.8 % |
| Tracing at mid-grey | 95.2 % |
| The method described below | 98.3 % |

I didn't understand why the traced letters were too thin, so I looked more
closely at the pixels of the publisher's file.

## Where the grey pixels come from

If you enlarge the edge of a letter, you see black pixels inside, white pixels
outside, and a row of grey pixels between the two. In an image file, each grey
is a number from 0 for black to 255 for white. I listed the greys found on the
edges of the letters. They gather around 17 values, and these are the same from
page 3 to page 604.

There is a common way of drawing that gives exactly 17 results. When a program
turns an outline into pixels, some pixels are only partly covered by the
letter, and it has to decide how dark to make them. To do so, it can test 16
points in each pixel, in 4 rows of 4, and count how many are inside the letter.
The answer is a whole number from 0 to 16, which makes 17 possible answers. The
program then turns that number into a grey.

![An edge over pixels tested at 4 by 4 points, the counts, and the greys they give](docs/images/how-a-pixel-gets-its-grey.png)

This means that the publisher's file was itself made from outlines, the ones I
was looking for, and that its grey pixels tell how they ran. If I can read, for
example, that 11 of the 16 points of a pixel were inside the letter, I know
quite precisely where the edge passed through that pixel.

I still had to find which grey stands for which count. The greys are not evenly
spaced: in the image above, a count of 7 gives 184 and a count of 15 gives 53.
Image files do this on purpose, because the eye tells dark greys apart better
than light ones, and there is a usual formula for it, with one number that
varies from one file to another. I looked for the number that makes the 17
greys of these pages fall evenly from 0 to 16. It is 1.775:

```
count = 16 × (1 - (grey / 255) ^ 1.775)       ^ means "to the power of"
```

The result is rounded to the nearest whole number.

This explained the thin letters. Grey 128 is in the middle of the scale, but
the formula gives it a count of 11, which is about 70 % ink. A pixel that is
half ink is much lighter, around 173. By following the edge at mid-grey, the
tracing program had been drawing a line that ran a little inside the letters.

Here are real pixels, from the two small strokes under the last letter of
انتقام on page 50 (the whole word is shown [further down](#the-colours)). The
numbers are the counts read from the greys, and the green line is the outline
found in the end.

<p align="center"><img src="docs/images/grey-to-count.png" alt="Pixels of two strokes with their counts, and the outline that gives them" width="440"></p>

## From the counts back to the curve

What I need is an outline which, if you draw it the way the publisher's program
did and count the points, gives the publisher's number in every pixel.

The program starts from a rough outline that follows the edge of the letter and
keeps its corners. It draws it, counts the points in each pixel and compares.
Where a pixel has too few points, it pushes the outline outwards. Where it has
too many, it pushes it inwards. The push grows for as long as the pixel is
wrong and fades once it is right. Then it draws and counts again, until nothing
improves.

This is the و of page 50. The pixels in red are those where the count is wrong,
on the left with the usual tracing, on the right after the fit.

![The same letter traced at mid-grey, with 150 wrong pixels, and fitted to the counts, with 13](docs/images/fit.png)

Many outlines give the same counts, since the line can move a little between
two test points without crossing either. The program keeps the most regular
one. It holds the line back from bending when no pixel asks for it, except at
sharp corners, which have to stay sharp. If it holds back too little, the line
trembles, and if it holds back too much, it rounds off the calligraphy. I did
not want to choose that setting by taste. So I hid some of the pixels from the
program while it was fitting letters, and kept the setting with which it best
predicted the hidden ones.

Some cases needed more:

- When two signs are so close that they share a pixel, they also share its
  count, so they are fitted together.
- When a group of pixels stays wrong, the program starts again from other rough
  outlines and keeps the best result.
- Pushing a line can't create a new one. If a tiny sign is missing from the
  rough outline, or a small ring is filled in, it stays that way. So the program
  looks for ink that has not come back, and traces that piece of writing again
  from the beginning.
- The fit can leave horns or folds smaller than a pixel. They are removed,
  unless the counts require them.

## The colours

A letter's colour depends on the rule that applies to it, so the colour can
change in the middle of a stroke. In the word below, the four letters نتقا are
joined and have four colours: green, black, blue and orange. The colours
themselves are easy to read, since the inside of a stroke has the pure colour
of its ink. What takes care is the exact place where one colour ends and the
next begins.

![The same word in the enlarged PDF, in the publisher's file, and redrawn](docs/images/three-states.png)

The publisher had coloured the letters by cutting them with straight lines. I
measured 589 of these cuts, and 580 are vertical to within a sixteenth of a
pixel. So the limit between two colours is not traced like the edge of a
letter. The program reads how much of each colour there is in the pixels on the
limit, and works out the straight line that gives those amounts.

The cuts sometimes left a white slit, less than half a pixel wide, between two
colours. I closed them.

## The parts that needed their own solution

Where the reader may stop, this edition puts a small square around the last
vowel. The square is printed over the letters, so it hides part of them and
spoils the counts. It is taken out first, the letters are fitted without it,
and it is drawn again on top.

The letters that are not pronounced are printed in grey. Their darkest pixel is
grey too, so their counts are read on a scale of their own.

Pages 1 and 2, the two decorated pages that open the book, were damaged in the
file. Their picture had been reduced, then enlarged again by copying one row
and one column out of seven. Once I had recognised that pattern, I could remove
the copies and trace the letters on what was left.

Under the verses of those two pages, the publisher printed small notes of its
own. Their letters are only a few pixels high, too small to be traced without
turning hamzas into blobs. They are set in a known typeface, Traditional
Arabic, so I typed the same words again with it, in the same place. These notes
and the colour key below them are the only writing in the book that comes from
a font. Where a note quotes a word of the page, that word is the calligraphy of
the page, made smaller.

Surah titles, running headers and page numbers are fitted like the text and go
through the same checks.

## The frame

The frame around each page is one small motif repeated 230 times. The copies
don't fall in the same way on the grid of pixels, so in the publisher's file
each one looks slightly different and shows details that the others miss. By
putting them all together I recovered a motif more precise than any single
copy. It is drawn once and laid down 230 times, each time where the print has
it, to a quarter of a pixel. The banners, the corners and the legend at the
foot of the page were made in the same way.

## Getting through 604 pages

Each letter is drawn and compared again and again, and there are more than
77,000 words in the Quran. My first version was written in Python, a language
that is easy to change but slow. It was enough to work on one page, but not on
a book. I rewrote the part that computes in Rust, a much faster language, then
for the graphics card, which can try thousands of outlines at the same time.
The programs that draw the pages send it their letters and wait for the answer.

Every outline found is kept along with the pixels it came from. If I change the
frame, or the way the PDF is written, no letter has to be computed again.

## Putting the book together

A PDF can carry its own fonts. For each page I make a small font that contains
the letters of that page, exactly as they were found. Stored like this, the
same curves take about three times less room than as drawing instructions.

The first complete book was light, but turning its pages was slow: 1.35 seconds
for each one. Nine tenths of that time went into the frame, because the viewer
drew the motif again 230 times. A viewer works differently with fonts: once it
has drawn a letter, it keeps the picture and reuses it. So I put the motif in a
font too, as if it were a letter, and the time fell to 0.13 seconds.

The final file weighs 137 MB, where the first PDF weighed 1.2 GB.

## How I know that no letter changed

I could not rely on reading the 604 pages again. In a text you know well, it is
easy not to notice that a dot is gone. So each page has to pass four checks,
and each one is there to catch what the others could miss.

The first check lays the page over the original. The finished PDF is read back,
turned into pixels the way the publisher did it, and compared with the
publisher's page pixel by pixel. Any difference large enough to be seen is
reported. This is part of a line of page 50. In the lower part, green means
that the count is the same, yellow that it differs by one point out of 16,
orange by two, red by three or more. The small orange line is a white slit
between two colours, one of those I closed on purpose.

<p align="center"><img src="docs/images/overlay.png" alt="A line of the original, the same line of the PDF, and their difference" width="620"></p>

The second check uses a program that has nothing to do with this project. If my
own drawing code were wrong, the first check might be wrong in the same way. So
Ghostscript, a well-known PDF program, displays the page, and the shapes and
colours are compared again.

The third is an inventory. The font of the King Fahd Complex was not good
enough to draw this mushaf, but it holds the same text with the same words on
each page, so it can say which signs must be there. Every letter, dot and vowel
it lists must have its ink on the page, and all the ink of the text must belong
to a sign. The pause signs are the exception: this edition sometimes prints a
different one, and those are listed apart.

The fourth is done by eye. Whatever the programs report is looked at enlarged,
with the original beside it. Either the drawing is corrected, or the reason for
the difference is written down. There are 1,502 of these notes, on 219 pages,
and they are in the repository
([examens.json](reconstruction/modeles/examens.json), in French). A note only
counts for the exact drawing it was written about. If the page is drawn again
differently, the question comes back.

The checks themselves have to be reliable. So there are tests that erase a dot,
add one or change the colour of a letter, and make sure that this is reported.

When the 604 pages had been joined into one book, I laid the whole book over
the publisher's file once more, in case joining them had changed something. No
page gave a different result from its own check. These are the figures for
pages 3 to 604. The last column counts the pixels that are four points apart or
more, which is where a difference could begin to show.

| | Same count | Same, or one point apart | Four points apart or more |
|---|---|---|---|
| Letters (301 million pixels) | 96.8 % | 99.7 % | 0.03 % |
| Running headers, page numbers | 98.5 % | 99.8 % | 0.03 % |
| Frame and ornaments | 79.1 % | 90.4 % | 1.5 % |

The frame scores lower for a reason explained [further
down](#what-is-not-perfect).

## The text you can copy

To a computer, outlines are only shapes, and a page made of shapes has no text
in it. So the PDF also contains the text itself, invisible, laid exactly over
the drawing, each letter in the place of the one you see. That is what you
select with the mouse.

![A verse selected in Chrome](docs/images/selection.png)

The words and vowels come from [Tanzil](https://tanzil.net), a project that
publishes a carefully checked text of the Quran for computers. I did not change
them, and I compared them letter by letter with the text of the King Fahd
Complex. Only the signs that mark the pauses are left out, because this edition
prints its own.

The program also has to know where each printed letter begins and ends. It
writes the same words with a font whose letter positions are known, and
compares the two images column by column. The comparison is allowed to stretch,
because the calligrapher lengthens the joins between letters to fill the line.

Getting a clean copy took longer than I expected. A PDF doesn't say in which
order Arabic should be read, and each program works it out in its own way. With
the same file, one stuck the words together, another copied them backwards, and
a third swapped the vowels. I found one way of writing the text that suits all
the viewers I had: Chrome, Firefox, and two others called Qt and Xpdf.

To check it, the whole book was copied out with the part of Chrome that reads
PDFs, and with Xpdf, then compared with Tanzil's text. That is 6,348 passages:
the 6,236 verses, and the 112 times the opening formula "In the name of Allah"
stands above a surah. There was no difference.

The PDF also has a file attached to it, `versets.json`, with the position of
every verse and every word on the pages. It is there for anyone who wants to
build something on this book. I made
[Mushaf](https://github.com/Mikadolebg/Mushaf-ps4), a Quran reader for the PS4,
with these pages.

## What I repaired, and what I left as printed

I reproduced the text as it is printed, and repaired only what is plainly an
accident. The clearest case is page 543, where a white scratch runs through
several words:

<p align="center"><img src="docs/images/scratch.png" alt="The scratch in the publisher's file, and the same words redrawn" width="620"></p>

I first filled it with an average of the rows above and below, but that damaged
the small tooth of a ن. Then I noticed that the scratch isn't white where it
crosses a letter, but grey, and that this grey still depends on how much ink
the pixel had. So each pixel was put back from its own grey.

The other repairs are:

- a snag in the title on page 312, and specks of dust beside 21 verse numbers
- colours that had shifted in the lower part of page 2
- black or grey rims along some coloured letters
- a very pale vertical line running through pages 268 to 299

The repairs made by hand are listed with their reasons in
[retouches.json](reconstruction/modeles/retouches.json), in French.

These are peculiar, but they are part of the print, so I kept them:

- the frame of page 57, which leans by one pixel over its height
- the headers of pages 591 and 598 to 604, half a pixel higher than the frame
- two verse numbers with a thicker ring, on pages 31 and 296
- the pause signs, where this edition differs from the one of Madinah

## What is not perfect

Pages 1 and 2 are less certain than the others, because of the damage described
above. On those two pages, 86 % of the pixels of the text are within one point
of the original.

The frame is one clean motif, while its 230 copies in the publisher's file all
have slightly different pixels. I preferred a clean frame to an exact one,
since it carries no text, and this is why it scores lower in the table.

The outlines are the most regular ones that give the publisher's pixels. I have
never had the publisher's own curves, so I can't say how far mine are from them
between two test points. The pixels don't tell.

I tried selecting and copying the text in Chrome, Firefox, Qt and Xpdf. I have
not tried Acrobat, phones or Apple's Preview.

## The code, and doing it again

The code is in `reconstruction/`. Its names and comments are in French, and so
is its manual, [LISEZMOI.md](reconstruction/LISEZMOI.md). This is where each
step is:

| Step | File in `reconstruction/` |
|---|---|
| Reading the counts, and counting like the publisher | `outils/comptes.py` |
| The first rough outline | `outils/trace.py` |
| Pushing it until the counts are right | `outils/precision.py`, then `rapide/` in Rust and `rapide_gpu/` in CUDA |
| Tracing a missing sign again | `outils/ecritures.py` |
| Removing horns and folds | `outils/nettoyage.py` |
| Limits between colours | `outils/coupes.py` |
| Pages 1 and 2 | `outils/dedouble.py`, `reconstruire_ouverture.py` |
| The motif of the frame | `essais_methode/tuile_cadre.py`, `outils/cadre.py` |
| Fonts of the pages, and the shared motif | `outils/police_page.py`, `outils/allegement.py` |
| The four checks | `superposer.py`, `verifier.py`, `controler.py`, `modeles/examens.json` |
| The invisible text | `outils/calage_lettres.py`, `outils/couche_texte.py` |

The files the book was made from are not in the repository. To do the work
again you need your own copies of the two PDFs, of the fonts of the King Fahd
Complex and of Tanzil's text. The shapes measured on the print, such as the
frame and the banners, are not there either, but the `construire_*.py` scripts
measure them again.

With everything in place, from `reconstruction/`:

```
pip install -r requirements.txt     Python 3.9
cargo build --release               in rapide/ and in rapide_gpu/
python prechauffer.py 9 3-604       finds the outlines, on the graphics card
python produire.py 8 1-604          draws every page and checks it
python construire_texte.py 8        finds the place of each letter of the text
python assembler.py                 puts the book together
python superposer_livre.py 6        lays the whole book over the originals
python controler_texte.py 6         copies the text out and compares it
python -m unittest discover -s tests
```

It also needs Ghostscript (10.05) and Xpdf's `pdftotext`. CUDA (12.6) is
optional: without it, the processor computes the same curves.

`docs/figures.py` makes the images of this page from the real files.

## License

[GPLNC-1.0](LICENSE): the GPL-3.0 plus the [No-Claude
Clause](https://github.com/CodeOfMe/GPLNC). It covers the code and the writing,
not the pages, in the PDF or shown here.

## Credits

- The pages and their colours: Tajweed Quran, Dar Al-Maarifah, Damascus
- The text: [Tanzil](https://tanzil.net)
- The fonts used for the checks and for placing the text: King Fahd Complex,
  Madinah
