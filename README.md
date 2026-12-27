# mushaf-tajweed-vector

How the 604 pages of a printed tajweed mushaf were redrawn as outlines, letter
by letter, without changing one of them.

![The same word in the upscaled PDF, in the publisher's file, and redrawn](docs/images/three-states.png)

I had a 1.2 GB PDF of the Tajweed Quran of Dar Al-Maarifah, Damascus. It had
been enlarged by an AI: heavy, slow, and its letters were only guessed. I
wanted the same pages light, sharp at any size, and exact.

What came out is one 137 MB PDF, drawn from the publisher's own pixels.

**[Download the PDF](https://github.com/Mikadolebg/mushaf-tajweed-vector/releases/latest/download/Mushaf-Tajwid-vectoriel.pdf)**

- 604 pages in outlines, with the publisher's colours
- Rendered the way the publisher rendered them, 96.8 % of the text's pixels are
  identical to the print, and 99.7 % within one shade out of 16
- The text can be selected and copied down to a single vowel mark
- Every verse has an address (`file.pdf#nameddest=2:255`) and its place on the
  page
- 114 bookmarks, and pages that open in about a tenth of a second

It is what [Mushaf](https://github.com/Mikadolebg/Mushaf-ps4), my Quran reader
for the PS4, is drawn from.

## The idea

The publisher's file is an image, but not any image. Each grey pixel on the
edge of a letter turned out to be a count: how many of its 4 × 4 points fall
inside the letter. Once the scale of the greys was found, every pixel became a
measurement, and a curve could be moved until it gave back the same counts.

<img src="docs/images/grey-to-count.png" alt="Pixels with their counts, and the curve that gives them back" width="440">

Nothing is embellished. Where the pixels say nothing, the simplest curve is
taken. Then the finished page is laid over the original and every pixel is
compared.

**[The whole method](docs/method.md)**: what failed first, the law of the
greys, how a curve is found, the colours, the frame, the four independent
checks, the text layer, the defects of the print, and what is still not
perfect.

![A verse selected in Chrome](docs/images/selection.png)

## What is here, and what is not

The finished PDF is in the
[releases](https://github.com/Mikadolebg/mushaf-tajweed-vector/releases). The
repository holds the method: the code, the measurements, the decisions taken by
eye. The files the book was made from are not here.

The pages and their colours are the work of Dar Al-Maarifah. The redrawing is
mine.

```
docs/method.md      the method, from the first attempt to the last check
docs/figures.py     makes the figures from the real files
reconstruction/     the workshop: Python, Rust for the fitting, CUDA for the GPU
```

The code and its notes are in French; [LISEZMOI.md](reconstruction/LISEZMOI.md)
is the workshop's own manual.

## License

[GPLNC-1.0](LICENSE): the GPL-3.0 plus the
[No-Claude Clause](https://github.com/CodeOfMe/GPLNC). It covers the code and
the writing, not the pages, in the PDF or shown here.

## Credits

- The pages: Tajweed Quran, Dar Al-Maarifah, Damascus
- The text: [Tanzil](https://tanzil.net), unmodified
- The control font and the word shapes: King Fahd Complex, Madinah
