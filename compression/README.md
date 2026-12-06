# PDF Compression Benchmark

How much smaller does a PDF get when it is rewritten with each library's
best lossless settings? All tools write unencrypted output. Ghostscript
re-renders the document and is included as a lossy reference only.

Run it with [uv](https://docs.astral.sh/uv/) from the repository root:

```bash
uv run compression/benchmark.py
# Single documents / compressors, e.g. after a pypdf change:
uv run compression/benchmark.py --documents GeoTopo-book --compressors pypdf
# Benchmark a local pypdf checkout instead of the locked release:
uv run --with-editable ../pypdf compression/benchmark.py --compressors pypdf
```

The script declares its dependencies inline; `benchmark.py.lock` pins them.
Documents are downloaded to `pdfs/` (shared with the main benchmark) and
verified by SHA-256; outputs are written to `compression/output/`.

## Environment

* Date: 2026-12-06
* Processor: Intel(R) Core(TM) i7-6700HQ CPU @ 2.60GHz (8 cores)
* System: Linux 6.8.0-151-generic, Python 3.14.10

## Compressors

| Name          | Version | Lossless | Settings                                                                                      |
| :------------ | :------ | :------- | :-------------------------------------------------------------------------------------------- |
| pypdf         | 6.21.2  | yes      | `PdfWriter(clone_from=reader)` + `write()`                                                    |
| pypdf-streams | 6.21.2  | yes      | + `page.compress_content_streams(level=9)` for every page                                     |
| pypdf-dedupe  | 6.21.2  | yes      | + `compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)`              |
| pypdf-all     | 6.21.2  | yes      | both of the above                                                                             |
| pikepdf       | 10.17.0 | yes      | `save(compress_streams=True, recompress_flate=True, object_stream_mode=generate)`             |
| pymupdf       | 1.28.2  | yes      | `save(garbage=4, deflate=True, deflate_images=True, deflate_fonts=True, use_objstms=1)`       |
| ghostscript   | 10.02.1 | no       | `gs -sDEVICE=pdfwrite -dPDFSETTINGS=/default` (re-renders the document, may re-encode images) |

## Summary

Total size of all documents: 115.3 MiB. *Median* is the median of the per-document
output size relative to the input. Failed runs and runs whose text
differs from the input are counted with the input size.

| Compressor    |     Total | Total vs. input |  Median | Smallest |    Time | Problems |
| :------------ | --------: | --------------: | ------: | -------: | ------: | -------: |
| pypdf         | 119.1 MiB |         103.3 % | 100.2 % |        0 |  48.8 s |        0 |
| pypdf-streams | 118.8 MiB |         103.1 % | 100.0 % |        0 |  54.9 s |        0 |
| pypdf-dedupe  | 114.2 MiB |          99.1 % | 100.0 % |        0 |  62.3 s |        1 |
| pypdf-all     | 113.9 MiB |          98.8 % | 100.0 % |        0 |  73.2 s |        1 |
| pikepdf       |  98.3 MiB |          85.3 % |  95.6 % |        5 |  16.7 s |        0 |
| pymupdf       |  95.4 MiB |          82.7 % |  93.6 % |        9 | 856.1 s |        0 |
| ghostscript   | 112.9 MiB |          97.9 % | 100.0 % |        5 |  44.5 s |       10 |

## Documents

| Document                                                                                                                                                                      | Producer                                  | Pages |      Size | Object streams |
| :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------- | ----: | --------: | :------------- |
| [2201.00214](https://arxiv.org/pdf/2201.00214v1)                                                                                                                              | pdfTeX                                    |    22 |   2.4 MiB | no             |
| [1707.09725](https://arxiv.org/pdf/1707.09725v1)                                                                                                                              | pdfTeX                                    |   134 |   7.0 MiB | yes            |
| [2201.00069](https://arxiv.org/pdf/2201.00069v1)                                                                                                                              | pdfTeX (image-heavy)                      |    15 |  14.7 MiB | yes            |
| [GeoTopo-book](https://github.com/py-pdf/sample-files/raw/80d67b91f3e28909756ca7807bbe8f43b599d12f/009-pdflatex-geotopo/GeoTopo.pdf)                                          | pdfTeX                                    |   117 |   5.1 MiB | yes            |
| [PDF32000_2008](https://github.com/py-pdf/pypdf/files/11714214/PDF32000_2008.pdf)                                                                                             | Acrobat Distiller 8.1 (tagged, encrypted) |   756 |  21.4 MiB | no             |
| [tika-972174](https://github.com/user-attachments/files/18381744/tika-972174.pdf)                                                                                             | Acrobat Distiller 8.0                     |   163 |   3.7 MiB | yes            |
| [Ballinasloe_WS](https://github.com/py-pdf/pypdf/files/10983477/Ballinasloe_WS.pdf)                                                                                           | Adobe Acrobat Pro DC                      |    35 |  11.1 MiB | yes            |
| [2021_book_security](https://github.com/user-attachments/files/15605648/2021_book_security.pdf)                                                                               | Adobe PDF Library 15                      |   268 |   3.7 MiB | no             |
| [USC-EMBA](https://github.com/py-pdf/pypdf/files/11578953/USC.EMBA.-.Pre-Season.and.Theme.I.pdf)                                                                              | PDFium                                    |   225 |  15.4 MiB | no             |
| [crystallography](https://github.com/py-pdf/pypdf/files/8884470/fdocuments.in_sweet-fundamentals-of-crystallography.pdf)                                                      | OpenOffice.org 2.3                        |   154 |   9.1 MiB | no             |
| [irbookonlinereading](https://github.com/py-pdf/pypdf/files/15234776/irbookonlinereading.pdf)                                                                                 | dvips + Ghostscript 8.51                  |   581 |   6.6 MiB | no             |
| [FTX-claim](https://github.com/py-pdf/pypdf/files/13127197/FTX.Claim.SC30.01072023101624File595287144.pdf)                                                                    | iTextSharp 5.5                            |    10 |   4.8 MiB | no             |
| [WBT-whitepaper](https://github.com/py-pdf/pypdf/files/12543290/whitepaper.WBT.token.blockchain.whitepaper.pdf)                                                               | iLovePDF                                  |    39 |   9.7 MiB | yes            |
| [libreoffice-writer](https://github.com/py-pdf/sample-files/raw/80d67b91f3e28909756ca7807bbe8f43b599d12f/002-trivial-libre-office-writer/002-trivial-libre-office-writer.pdf) | LibreOffice                               |     1 |  12.3 KiB | no             |
| [google-doc](https://github.com/py-pdf/sample-files/raw/80d67b91f3e28909756ca7807bbe8f43b599d12f/011-google-doc-document/google-doc-document.pdf)                             | Google Docs (Skia)                        |     1 |  78.2 KiB | no             |
| [reportlab-overlay](https://github.com/py-pdf/sample-files/raw/80d67b91f3e28909756ca7807bbe8f43b599d12f/013-reportlab-overlay/reportlab-overlay.pdf)                          | ReportLab                                 |     1 |  13.5 KiB | no             |
| [pdfkit](https://github.com/py-pdf/sample-files/raw/80d67b91f3e28909756ca7807bbe8f43b599d12f/022-pdfkit/pdfkit.pdf)                                                           | pdfkit (JavaScript)                       |     1 |  14.1 KiB | no             |
| [imagemagick-images](https://github.com/py-pdf/sample-files/raw/80d67b91f3e28909756ca7807bbe8f43b599d12f/007-imagemagick-images/imagemagick-images.pdf)                       | ImageMagick                               |     6 |  15.6 KiB | no             |
| [cmyk-image](https://github.com/py-pdf/sample-files/raw/80d67b91f3e28909756ca7807bbe8f43b599d12f/023-cmyk-image/cmyk-image.pdf)                                               | unknown (CMYK image)                      |     1 | 433.5 KiB | no             |

## Output size relative to the input

| Document            |   pypdf | pypdf-streams | pypdf-dedupe | pypdf-all | pikepdf | pymupdf |  ghostscript |
| :------------------ | ------: | ------------: | -----------: | --------: | ------: | ------: | -----------: |
| 2201.00214          | 100.2 % |        99.9 % |      100.1 % |    99.9 % |  97.7 % |  97.7 % |       99.3 % |
| 1707.09725          |  99.0 % |        99.0 % |       99.0 % |    99.0 % | 115.4 % |  93.6 % | text differs |
| 2201.00069          |  99.9 % |        99.9 % |       99.9 % |    99.9 % | 101.9 % |  99.1 % | text differs |
| GeoTopo-book        | 107.6 % |       107.6 % |      107.5 % |   107.5 % | 101.1 % |  99.3 % | text differs |
| PDF32000_2008       | 104.6 % |       104.0 % |       96.5 % |    95.9 % |  34.5 % |  37.2 % | text differs |
| tika-972174         | 146.4 % |       145.8 % |      124.6 % |   124.0 % |  85.9 % |  85.5 % | text differs |
| Ballinasloe_WS      | 103.8 % |       103.4 % |      103.4 % |   103.1 % |  98.6 % |  99.6 % | text differs |
| 2021_book_security  | 102.7 % |       102.6 % |      101.2 % |   101.0 % |  79.2 % |  79.5 % |       95.8 % |
| USC-EMBA            | 100.3 % |       100.0 % |       86.0 % |    85.7 % |  94.3 % |  83.0 % | text differs |
| crystallography     |  99.9 % |        99.9 % |       99.8 % |    99.8 % |  99.5 % |  99.4 % |       93.1 % |
| irbookonlinereading | 101.8 % |       101.5 % |      101.4 % |   101.0 % |  72.7 % |  74.0 % | text differs |
| FTX-claim           | 100.0 % |       100.0 % |      100.0 % |   100.0 % |  98.4 % | 100.0 % |       75.9 % |
| WBT-whitepaper      | 101.6 % |       101.0 % |      101.5 % |   100.9 % |  99.7 % |  99.6 % | text differs |
| libreoffice-writer  |  99.7 % |        99.6 % |       99.7 % |    99.6 % |  95.6 % |  95.9 % |      111.7 % |
| google-doc          | 100.2 % |       100.1 % |      100.2 % |   100.0 % |  92.6 % |  92.4 % | text differs |
| reportlab-overlay   | 100.6 % |       100.1 % |        error |     error |  91.8 % |  92.4 % |       58.2 % |
| pdfkit              |  99.8 % |        99.8 % |       99.8 % |    99.8 % |  88.3 % |  88.7 % |       47.6 % |
| imagemagick-images  |  87.8 % |        88.5 % |       60.2 % |    60.9 % |  57.6 % |  42.5 % |       75.8 % |
| cmyk-image          | 100.0 % |       100.0 % |      100.0 % |   100.0 % | 100.0 % | 100.0 % |        0.5 % |

## Time

| Document            |   pypdf | pypdf-streams | pypdf-dedupe | pypdf-all | pikepdf |  pymupdf |  ghostscript |
| :------------------ | ------: | ------------: | -----------: | --------: | ------: | -------: | -----------: |
| 2201.00214          |  0.13 s |        1.50 s |       0.24 s |    1.56 s |  0.71 s |   0.10 s |       2.81 s |
| 1707.09725          |  0.53 s |        0.52 s |       5.82 s |    6.35 s |  1.83 s |   0.33 s | text differs |
| 2201.00069          |  0.21 s |        0.21 s |       0.95 s |    0.96 s |  2.92 s |   0.14 s | text differs |
| GeoTopo-book        |  0.61 s |        0.84 s |       0.85 s |    1.18 s |  0.85 s |   2.02 s | text differs |
| PDF32000_2008       | 40.34 s |       39.19 s |      40.91 s |   44.28 s |  2.14 s | 827.91 s | text differs |
| tika-972174         |  1.91 s |        2.12 s |       1.94 s |    2.06 s |  0.40 s |  10.34 s | text differs |
| Ballinasloe_WS      |  0.45 s |        0.52 s |       0.52 s |    0.60 s |  0.18 s |   1.08 s | text differs |
| 2021_book_security  |  1.01 s |        1.39 s |       1.12 s |    1.49 s |  0.44 s |   1.37 s |       2.80 s |
| USC-EMBA            |  0.66 s |        0.79 s |       1.61 s |    1.78 s |  2.67 s |   0.41 s | text differs |
| crystallography     |  0.16 s |        0.27 s |       0.26 s |    0.37 s |  0.51 s |   0.13 s |       1.95 s |
| irbookonlinereading |  2.05 s |        3.03 s |       7.08 s |    7.90 s |  1.28 s |  11.39 s | text differs |
| FTX-claim           |  0.08 s |        0.08 s |       0.16 s |    0.16 s |  0.36 s |   0.09 s |       0.35 s |
| WBT-whitepaper      |  0.31 s |        4.04 s |       0.54 s |    4.12 s |  2.17 s |   0.30 s | text differs |
| libreoffice-writer  |  0.06 s |        0.07 s |       0.06 s |    0.07 s |  0.03 s |   0.08 s |       0.07 s |
| google-doc          |  0.07 s |        0.08 s |       0.08 s |    0.08 s |  0.04 s |   0.08 s | text differs |
| reportlab-overlay   |  0.06 s |        0.07 s |        error |     error |  0.03 s |   0.08 s |       0.07 s |
| pdfkit              |  0.07 s |        0.07 s |       0.07 s |    0.10 s |  0.03 s |   0.08 s |       0.07 s |
| imagemagick-images  |  0.07 s |        0.07 s |       0.07 s |    0.07 s |  0.03 s |   0.09 s |       0.14 s |
| cmyk-image          |  0.06 s |        0.06 s |       0.07 s |    0.08 s |  0.08 s |   0.08 s |       0.06 s |

## Peak memory (whole process)

| Document            |     pypdf | pypdf-streams | pypdf-dedupe | pypdf-all |   pikepdf |   pymupdf |  ghostscript |
| :------------------ | --------: | ------------: | -----------: | --------: | --------: | --------: | -----------: |
| 2201.00214          |  42.8 MiB |      60.1 MiB |     73.3 MiB |  79.3 MiB |  42.5 MiB |  63.3 MiB |     34.0 MiB |
| 1707.09725          |  67.0 MiB |      67.6 MiB |    240.5 MiB | 241.1 MiB |  47.6 MiB |  65.7 MiB | text differs |
| 2201.00069          |  69.7 MiB |      70.0 MiB |    244.4 MiB | 244.5 MiB |  50.0 MiB |  66.2 MiB | text differs |
| GeoTopo-book        |  68.8 MiB |      70.6 MiB |    125.5 MiB | 126.2 MiB |  46.9 MiB |  66.3 MiB | text differs |
| PDF32000_2008       | 570.9 MiB |     573.3 MiB |    615.8 MiB | 619.3 MiB | 233.0 MiB | 138.0 MiB | text differs |
| tika-972174         | 130.5 MiB |     130.9 MiB |    137.1 MiB | 137.5 MiB |  75.1 MiB |  75.7 MiB | text differs |
| Ballinasloe_WS      |  76.0 MiB |      76.6 MiB |     85.1 MiB |  85.2 MiB |  54.5 MiB |  67.5 MiB | text differs |
| 2021_book_security  |  76.2 MiB |      78.3 MiB |     85.4 MiB |  87.0 MiB |  57.4 MiB |  67.4 MiB |     55.5 MiB |
| USC-EMBA            |  88.0 MiB |      89.2 MiB |    306.3 MiB | 306.0 MiB |  50.3 MiB |  66.5 MiB | text differs |
| crystallography     |  56.3 MiB |      57.2 MiB |     75.0 MiB |  75.5 MiB |  36.2 MiB |  63.2 MiB |     52.6 MiB |
| irbookonlinereading | 128.9 MiB |     132.8 MiB |    203.0 MiB | 206.2 MiB |  77.7 MiB |  78.6 MiB | text differs |
| FTX-claim           |  45.3 MiB |      45.3 MiB |     77.6 MiB |  77.4 MiB |  37.5 MiB |  64.0 MiB |     28.9 MiB |
| WBT-whitepaper      |  66.1 MiB |      82.1 MiB |    101.1 MiB | 110.4 MiB |  46.6 MiB |  64.3 MiB | text differs |
| libreoffice-writer  |  35.6 MiB |      35.8 MiB |     35.8 MiB |  35.9 MiB |  33.6 MiB |  62.5 MiB |     25.3 MiB |
| google-doc          |  36.0 MiB |      36.4 MiB |     36.8 MiB |  36.6 MiB |  34.0 MiB |  62.6 MiB | text differs |
| reportlab-overlay   |  35.5 MiB |      35.8 MiB |        error |     error |  33.6 MiB |  62.7 MiB |     26.0 MiB |
| pdfkit              |  35.5 MiB |      35.7 MiB |     35.8 MiB |  35.9 MiB |  33.6 MiB |  62.7 MiB |     26.0 MiB |
| imagemagick-images  |  35.7 MiB |      35.8 MiB |     35.9 MiB |  36.1 MiB |  33.8 MiB |  62.6 MiB |     28.4 MiB |
| cmyk-image          |  36.4 MiB |      36.5 MiB |     38.6 MiB |  38.6 MiB |  35.0 MiB |  62.6 MiB |     24.2 MiB |

## Problems

Ghostscript re-renders the document, so changed text extraction is
expected for it; for the lossless compressors it indicates a bug.

* pypdf-dedupe / reportlab-overlay: pypdf.errors.PdfReadError: Object IndirectObject(12, 0, 133011189884176) not found!
* pypdf-all / reportlab-overlay: pypdf.errors.PdfReadError: Object IndirectObject(12, 0, 137909623792912) not found!
* ghostscript / 1707.09725: text differs
* ghostscript / 2201.00069: text differs
* ghostscript / GeoTopo-book: text differs
* ghostscript / PDF32000_2008: text differs
* ghostscript / tika-972174: text differs
* ghostscript / Ballinasloe_WS: text differs
* ghostscript / USC-EMBA: text differs
* ghostscript / irbookonlinereading: text differs
* ghostscript / WBT-whitepaper: text differs
* ghostscript / google-doc: text differs
