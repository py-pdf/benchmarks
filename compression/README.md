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
| pypdf         | 7.3.0   | yes      | `PdfWriter(clone_from=reader)` + `write()`                                                    |
| pypdf-streams | 7.3.0   | yes      | + `page.compress_content_streams(level=9)` for every page                                     |
| pypdf-dedupe  | 7.3.0   | yes      | + `compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)`              |
| pypdf-all     | 7.3.0   | yes      | both of the above                                                                             |
| pikepdf       | 10.18.4 | yes      | `save(compress_streams=True, recompress_flate=True, object_stream_mode=generate)`             |
| pymupdf       | 1.28.2  | yes      | `save(garbage=4, deflate=True, deflate_images=True, deflate_fonts=True, use_objstms=1)`       |
| ghostscript   | 10.02.1 | no       | `gs -sDEVICE=pdfwrite -dPDFSETTINGS=/default` (re-renders the document, may re-encode images) |

## Summary

Total size of all documents: 115.3 MiB. *Median* is the median of the per-document
output size relative to the input. Failed runs and runs whose text
differs from the input are counted with the input size.

| Compressor    |     Total | Total vs. input |  Median | Smallest |    Time | Problems |
| :------------ | --------: | --------------: | ------: | -------: | ------: | -------: |
| pypdf         | 119.1 MiB |         103.3 % | 100.2 % |        0 |  32.5 s |        0 |
| pypdf-streams | 118.8 MiB |         103.1 % | 100.0 % |        0 |  40.1 s |        0 |
| pypdf-dedupe  | 114.2 MiB |          99.1 % | 100.0 % |        0 |  35.2 s |        0 |
| pypdf-all     | 113.9 MiB |          98.8 % |  99.9 % |        0 |  42.4 s |        0 |
| pikepdf       |  98.3 MiB |          85.3 % |  95.6 % |        5 |  16.3 s |        0 |
| pymupdf       |  95.4 MiB |          82.7 % |  93.6 % |        9 | 858.0 s |        0 |
| ghostscript   | 112.9 MiB |          97.9 % | 100.0 % |        5 |  44.8 s |       10 |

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
| 1707.09725          |  99.0 % |        99.0 % |       98.9 % |    98.9 % | 115.4 % |  93.6 % | text differs |
| 2201.00069          |  99.9 % |        99.9 % |       99.9 % |    99.9 % | 101.9 % |  99.1 % | text differs |
| GeoTopo-book        | 107.6 % |       107.6 % |      107.4 % |   107.4 % | 101.1 % |  99.3 % | text differs |
| PDF32000_2008       | 104.6 % |       104.0 % |       96.5 % |    95.9 % |  34.5 % |  37.2 % | text differs |
| tika-972174         | 146.4 % |       145.8 % |      124.6 % |   123.9 % |  85.9 % |  85.5 % | text differs |
| Ballinasloe_WS      | 103.8 % |       103.4 % |      103.4 % |   103.1 % |  98.6 % |  99.6 % | text differs |
| 2021_book_security  | 102.7 % |       102.6 % |      101.0 % |   100.9 % |  79.2 % |  79.5 % |       95.8 % |
| USC-EMBA            | 100.3 % |       100.0 % |       86.0 % |    85.7 % |  94.3 % |  83.0 % | text differs |
| crystallography     |  99.9 % |        99.9 % |       99.8 % |    99.8 % |  99.5 % |  99.4 % |       93.1 % |
| irbookonlinereading | 101.8 % |       101.5 % |      101.4 % |   101.0 % |  72.7 % |  74.0 % | text differs |
| FTX-claim           | 100.0 % |       100.0 % |      100.0 % |   100.0 % |  98.4 % | 100.0 % |       75.9 % |
| WBT-whitepaper      | 101.6 % |       101.0 % |      101.5 % |   100.9 % |  99.7 % |  99.6 % | text differs |
| libreoffice-writer  |  99.7 % |        99.6 % |       99.7 % |    99.6 % |  95.6 % |  95.9 % |      111.7 % |
| google-doc          | 100.2 % |       100.1 % |      100.2 % |   100.0 % |  92.6 % |  92.4 % | text differs |
| reportlab-overlay   | 100.0 % |        99.5 % |      100.0 % |    99.5 % |  91.8 % |  92.4 % |       58.2 % |
| pdfkit              |  99.8 % |        99.8 % |       99.8 % |    99.8 % |  88.3 % |  88.7 % |       47.6 % |
| imagemagick-images  |  87.8 % |        88.5 % |       60.2 % |    60.9 % |  57.6 % |  42.5 % |       75.8 % |
| cmyk-image          | 100.0 % |       100.0 % |      100.0 % |   100.0 % | 100.0 % | 100.0 % |        0.5 % |

## Time

| Document            |   pypdf | pypdf-streams | pypdf-dedupe | pypdf-all | pikepdf |  pymupdf |  ghostscript |
| :------------------ | ------: | ------------: | -----------: | --------: | ------: | -------: | -----------: |
| 2201.00214          |  0.50 s |        1.45 s |       0.15 s |    1.50 s |  0.75 s |   0.10 s |       2.87 s |
| 1707.09725          |  0.51 s |        0.53 s |       0.55 s |    0.62 s |  1.75 s |   0.35 s | text differs |
| 2201.00069          |  0.21 s |        0.21 s |       0.26 s |    0.27 s |  2.70 s |   0.15 s | text differs |
| GeoTopo-book        |  0.59 s |        0.83 s |       0.67 s |    0.94 s |  0.88 s |   2.04 s | text differs |
| PDF32000_2008       | 23.65 s |       24.57 s |      25.90 s |   25.57 s |  2.19 s | 829.65 s | text differs |
| tika-972174         |  1.90 s |        1.98 s |       2.00 s |    2.10 s |  0.38 s |  10.19 s | text differs |
| Ballinasloe_WS      |  0.43 s |        0.49 s |       0.52 s |    0.60 s |  0.18 s |   1.07 s | text differs |
| 2021_book_security  |  1.00 s |        1.31 s |       1.12 s |    1.48 s |  0.45 s |   1.49 s |       2.83 s |
| USC-EMBA            |  0.68 s |        0.82 s |       0.70 s |    0.90 s |  2.69 s |   0.45 s | text differs |
| crystallography     |  0.15 s |        0.27 s |       0.18 s |    0.31 s |  0.47 s |   0.13 s |       1.87 s |
| irbookonlinereading |  2.05 s |        3.04 s |       2.23 s |    3.38 s |  1.18 s |  11.49 s | text differs |
| FTX-claim           |  0.08 s |        0.08 s |       0.09 s |    0.09 s |  0.27 s |   0.09 s |       0.35 s |
| WBT-whitepaper      |  0.32 s |        4.06 s |       0.38 s |    4.15 s |  2.13 s |   0.30 s | text differs |
| libreoffice-writer  |  0.07 s |        0.07 s |       0.07 s |    0.07 s |  0.03 s |   0.08 s |       0.07 s |
| google-doc          |  0.07 s |        0.09 s |       0.08 s |    0.08 s |  0.05 s |   0.08 s | text differs |
| reportlab-overlay   |  0.07 s |        0.07 s |       0.07 s |    0.07 s |  0.03 s |   0.09 s |       0.07 s |
| pdfkit              |  0.07 s |        0.07 s |       0.07 s |    0.07 s |  0.03 s |   0.08 s |       0.07 s |
| imagemagick-images  |  0.07 s |        0.07 s |       0.08 s |    0.07 s |  0.03 s |   0.09 s |       0.15 s |
| cmyk-image          |  0.07 s |        0.07 s |       0.07 s |    0.07 s |  0.08 s |   0.08 s |       0.06 s |

## Peak memory (whole process)

| Document            |     pypdf | pypdf-streams | pypdf-dedupe | pypdf-all |   pikepdf |   pymupdf |  ghostscript |
| :------------------ | --------: | ------------: | -----------: | --------: | --------: | --------: | -----------: |
| 2201.00214          |  74.7 MiB |      60.5 MiB |     44.1 MiB |  60.5 MiB |  43.7 MiB |  63.3 MiB |     34.0 MiB |
| 1707.09725          |  67.7 MiB |      68.4 MiB |     69.5 MiB |  70.0 MiB |  47.9 MiB |  65.8 MiB | text differs |
| 2201.00069          |  70.3 MiB |      70.6 MiB |     74.2 MiB |  74.7 MiB |  50.5 MiB |  66.3 MiB | text differs |
| GeoTopo-book        |  69.5 MiB |      71.3 MiB |     70.9 MiB |  72.3 MiB |  47.2 MiB |  66.2 MiB | text differs |
| PDF32000_2008       | 578.9 MiB |     581.7 MiB |    611.2 MiB | 614.9 MiB | 233.3 MiB | 138.1 MiB | text differs |
| tika-972174         | 132.3 MiB |     132.8 MiB |    135.6 MiB | 136.0 MiB |  75.4 MiB |  75.7 MiB | text differs |
| Ballinasloe_WS      |  77.0 MiB |      77.6 MiB |     80.0 MiB |  80.3 MiB |  54.9 MiB |  67.7 MiB | text differs |
| 2021_book_security  |  77.2 MiB |      79.1 MiB |     79.5 MiB |  81.5 MiB |  57.7 MiB |  67.4 MiB |     55.7 MiB |
| USC-EMBA            |  88.8 MiB |      90.1 MiB |     89.9 MiB |  91.0 MiB |  50.6 MiB |  66.5 MiB | text differs |
| crystallography     |  56.9 MiB |      57.7 MiB |     57.6 MiB |  58.4 MiB |  36.5 MiB |  63.2 MiB |     52.7 MiB |
| irbookonlinereading | 130.2 MiB |     134.0 MiB |    134.2 MiB | 137.7 MiB |  78.2 MiB |  78.5 MiB | text differs |
| FTX-claim           |  45.7 MiB |      45.9 MiB |     47.8 MiB |  48.1 MiB |  38.0 MiB |  64.0 MiB |     28.9 MiB |
| WBT-whitepaper      |  66.8 MiB |      82.6 MiB |     67.8 MiB |  82.9 MiB |  46.9 MiB |  64.3 MiB | text differs |
| libreoffice-writer  |  36.1 MiB |      36.3 MiB |     36.3 MiB |  36.5 MiB |  33.9 MiB |  62.6 MiB |     25.7 MiB |
| google-doc          |  36.5 MiB |      36.9 MiB |     36.7 MiB |  37.1 MiB |  34.3 MiB |  62.7 MiB | text differs |
| reportlab-overlay   |  36.0 MiB |      36.3 MiB |     36.2 MiB |  36.5 MiB |  33.9 MiB |  62.8 MiB |     25.9 MiB |
| pdfkit              |  36.1 MiB |      36.2 MiB |     36.2 MiB |  36.4 MiB |  34.1 MiB |  62.6 MiB |     25.8 MiB |
| imagemagick-images  |  36.2 MiB |      36.3 MiB |     36.3 MiB |  36.4 MiB |  34.0 MiB |  62.5 MiB |     28.4 MiB |
| cmyk-image          |  36.9 MiB |      37.1 MiB |     37.5 MiB |  37.5 MiB |  35.2 MiB |  62.7 MiB |     24.3 MiB |

## Problems

Ghostscript re-renders the document, so changed text extraction is
expected for it; for the lossless compressors it indicates a bug.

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
