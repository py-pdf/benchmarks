"""
Extract the text of one PDF with one library and print it as JSON.

The benchmark starts this script once per document, so that a crash or a hang
of a library only costs that document. It is started with ``python -I``: the
directory of this script is added to the path explicitly, and the current
directory (which may hold untrusted PDFs) is not.

    python -I worker.py <library> <mode> <pdf> <max_pages>
    python -I worker.py <library> --version
"""

import json
import logging
import resource
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from libraries import EXTRACTORS, VERSIONS  # noqa: E402

# A PDF that makes a library use more memory than this fails with a
# MemoryError instead of exhausting the memory of the machine.
MEMORY_LIMIT_BYTES = 3 * 1024**3
# Some libraries print warnings to stdout: the result follows this line.
RESULT_MARKER = "@@@ RESULT @@@"


def main() -> None:
    """Run one extraction, or print the version of a library."""
    library = sys.argv[1]
    if sys.argv[2] == "--version":
        print(RESULT_MARKER)
        print(json.dumps({"version": VERSIONS[library]()}))
        return
    mode, path, max_pages = sys.argv[2], sys.argv[3], int(sys.argv[4])
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    start = time.perf_counter()
    try:
        pages = EXTRACTORS[library][mode](path, max_pages)
        result = {"pages": pages}
    except Exception as exception:  # noqa: BLE001
        result = {"error": f"{type(exception).__name__}: {exception}"[:300]}
    result["seconds"] = time.perf_counter() - start
    sys.stdout.write(f"\n{RESULT_MARKER}\n{json.dumps(result)}")


if __name__ == "__main__":
    main()
