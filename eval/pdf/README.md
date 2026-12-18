# Searchable PDF text comparison

Compare two exports against the same OCR. This isolates text extraction from recognition errors. Use pages from one scanned PDF with one OCR record per exported page and keep their order unchanged. Visible native text or skipped images can invalidate the comparison.

## Reproduce issue 5

The source was Waqfeya book 00552, *Riyadh al-Salihin*, al-Fahl edition, from [ieasybooks-org/waqfeya-library](https://huggingface.co/datasets/ieasybooks-org/waqfeya-library/tree/6baff87f74cd3c53a6f3495d25c55b706cb55af8). The SHA-256 of the PDF was `82f17e0c21b5a37d118de23236133fff06a881ed76543ced7facbddc34c1ef05`. Use a local copy. The original sample used one-based pages 16, 26, 41, 61 and 101. The second sample used 36, 49, 84, 106, 205, 278, 378, 486, 514 and 537. Omit the `pages` argument for the full 552-page comparison.

In the baseline environment (commit `71d8b29`), run this once with the source PDF and the Waraqa v1 models. Use absolute paths for the source and the output so both environments can read the cache.

```python
from waraqa.book import convert, load_models

convert("/path/to/book.pdf", "/path/to/cache", pages=[16, 26, 41, 61, 101], models=load_models(version="v1", threads=2))
```

In the candidate checkout install the development dependencies and re-export the cached lines to a new path. Keep the source PDF available. The evaluation used Python 3.12, PyMuPDF 2.2, pypdfium2 5.15.2, Poppler 26.01.0 (`pdftotext` on PATH), Node 25 and PDF.js 6.5.438.

```sh
python -m pip install -e '.[dev]' pymupdf==2.2 pypdfium2==5.15.2
python - <<'PY'
from waraqa.book import load_pages
from waraqa.book.searchable_pdf import write_searchable_pdf

cache = "/path/to/cache"
write_searchable_pdf(load_pages(cache), cache, "candidate.pdf")
PY
npm install --prefix eval/pdf --no-save --no-package-lock pdfjs-dist@6.5.438
python eval/pdf/compare.py /path/to/cache /path/to/cache/searchable.pdf candidate.pdf
```

## Reading the results

Each PDF page is compared with the same OCR page. Words and consecutive six-word passages use NFC, ignore Unicode format characters and collapse whitespace. The counts include repeats. A loss means a previously matched occurrence disappeared, even if other occurrences were gained. Marked words require exact Arabic diacritics. The separate score without marks removes Waraqa’s Arabic diacritics before counting words, so a standalone mark can disappear from the denominator. The reporter’s 25 queries were unavailable, so the passage counts cover every six-word window on each page. These counts measure extraction. Check literal Find results and selection rectangles separately.

The number scores use runs of Arabic-Indic digits (`٠` through `٩`) in the raw text. The original count ignores the order of whole runs. The ordered count is the length of the longest common subsequence. Reversing four distinct numbers scores four unordered matches and one ordered match. Exact order requires the entire list to match on each numbered reference page. Extra numbers include repeats beyond the reference count and numbers on unnumbered pages.

For readers that copy a whole book without page breaks, save both clipboard results as UTF-8 text. The following command treats each book as one document, so passages can cross page boundaries and exact number order is scored once.

```sh
python eval/pdf/compare.py --copied /path/to/cache before.txt after.txt
```

A UTF-8 reference file can replace the cache for a single-page fixture or copied text. Compare like-for-like selections in the same reader and retain the original whitespace.

## Limits

MuPDF can reverse Arabic-Indic numbers, mirror brackets or move a final mark to the start of the first line in a text object. PDFium can place a final mark after punctuation. PDF.js can move a mark to the other side of a double space. Poppler can split a wide line around an isolated mark or repeated spaces before several marks. Use default `pdftotext` extraction for comparison. The full book was checked with both Poppler 24.02 and 26.01.

Rotated pages and lines containing Latin letters, ASCII or Persian digits, or explicit formatting characters such as ZWNJ and RLM retain the fixed-width layout. The same fallback applies to three or more spaces, repeated spaces against a hyphen, stacks longer than seven marks and excessive overlaps within words. At a word boundary the writer can shorten the marks’ advances and return the difference to the space to stay below half a font size of overlap. The font size depends on the median line height on the page.

A line ending in a mark can gain one trailing space in any reader. Only the physical line edge can share that space with a mark. In Foxit this may still put the space before the final mark. A heading hyphen or a hyphen after a marked word may also attach to its neighbor. Acrobat’s reported mark displacement remains unconfirmed on the revised layout. Both Windows readers need native checks.

## Portable reader check

Generate the same synthetic page with each writer. Choose a new directory name for each run. The script creates that directory and refuses to overwrite an existing one. This uses Pillow with libraqm and an Arabic font. No scan or OCR model is needed. From the repository root, install the pinned PDF.js dependency above and run the following with Node, Poppler and the Python development dependencies available.

```sh
python -m eval.pdf.fixture /tmp/reader-check /path/to/Amiri-Regular.ttf --check
```

The check requires all four readers to keep the marked words together and preserve a word break across two spaces when marks are removed. It also checks the literal page 41 quotation in MuPDF and PDF.js and two PDF.js boundaries around ordinary spaces and an isolated mark. Omit `--check` to generate the files without running the readers. To compare versions, run this checkout’s `fixture.py` by absolute path under each installed Waraqa environment, with no other Waraqa checkout on `PYTHONPATH`. Use the same font in both runs.

On macOS, compare the two generated pages with PDFKit. The check allows one additional space after a line-final mark. It prints the baseline and candidate Find counts for each query and fails if a match is lost.

```sh
swift eval/pdf/pdfkit.swift /tmp/reader-before/searchable.pdf /tmp/reader-check/searchable.pdf
```

On Windows, open each generated `searchable.pdf` in the same version of Foxit or Acrobat. Use Select Text, Ctrl+A and Ctrl+C, then save each unedited result as UTF-8. Record the reader version. Run the following command with the two captured files.

```sh
python eval/pdf/compare.py --copied /tmp/reader-check/expected.txt before.txt after.txt
```

Check the last mark on each line, the heading hyphen, both number lists and the two quoted lines in the raw copy. Separately try Find for `قَالَ عَبْدُ` and `قال عبد` and record the search options and whether the highlight covers the intended words. Try dragging over `كِتَابٌ` without the following hyphen. Clipboard scores cannot establish native Find behavior.
