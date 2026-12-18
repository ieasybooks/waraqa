"""In-process libtesseract.so.5 timing check (loads ara.traineddata ONCE, zero process-spawn overhead).

Measures Tesseract 5.3.4 true in-process OCR latency (model loaded once, OMP_THREAD_LIMIT=4) on:
  - kitab_hindawi[:50] (both psm 3 and psm 6, native and 2.4 MP enlarged)
  - misraj_dococr[:50] (psm 3)
  - kitab_patsocr[:100], kitab_synthesizear[:100], kitab_isippt[:100] (both psm 6 and psm 7)

Run inside a container that has libtesseract.so.5 + python3 + pillow + pyarrow
(or invoke via a small helper script mounted into waraqa-tesseract-py:5).
"""

from __future__ import annotations

import ctypes
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image


class LibTesseract:
    """Minimal ctypes wrapper around libtesseract.so.5 C API (TessBaseAPIInit2 once)."""

    def __init__(self, tessdata_dir: str, lang: str = "ara", oem: int = 1) -> None:
        self.lib = ctypes.CDLL("libtesseract.so.5")
        self.lib.TessBaseAPICreate.restype = ctypes.c_void_p
        self.lib.TessBaseAPIDelete.argtypes = [ctypes.c_void_p]
        self.lib.TessBaseAPIInit2.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.TessBaseAPIInit2.restype = ctypes.c_int
        self.lib.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.TessBaseAPISetImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.TessBaseAPIGetUTF8Text.argtypes = [ctypes.c_void_p]
        self.lib.TessBaseAPIGetUTF8Text.restype = ctypes.c_void_p
        self.lib.TessDeleteText.argtypes = [ctypes.c_void_p]
        self.lib.TessVersion.restype = ctypes.c_char_p

        self.api = self.lib.TessBaseAPICreate()
        rc = self.lib.TessBaseAPIInit2(self.api, tessdata_dir.encode("utf-8"), lang.encode("utf-8"), int(oem))
        if rc != 0:
            raise RuntimeError(f"TessBaseAPIInit2 failed with rc={rc}")
        self.version = self.lib.TessVersion().decode("utf-8", errors="replace")

    def close(self) -> None:
        if getattr(self, "api", None):
            self.lib.TessBaseAPIDelete(self.api)
            self.api = None

    def ocr_rgb(self, im: Image.Image, psm: int) -> tuple[str, float]:
        if im.mode != "RGB":
            im = im.convert("RGB")
        w, h = im.size
        buf = im.tobytes()
        t0 = time.perf_counter()
        self.lib.TessBaseAPISetPageSegMode(self.api, int(psm))
        self.lib.TessBaseAPISetImage(self.api, buf, w, h, 3, w * 3)
        ptr = self.lib.TessBaseAPIGetUTF8Text(self.api)
        dt = time.perf_counter() - t0
        if not ptr:
            return "", dt
        try:
            text = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace").strip()
        finally:
            self.lib.TessDeleteText(ptr)
        return text, dt


def main() -> None:
    manifest_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    tessdata_dir = sys.argv[3]
    manifest: dict[str, list[dict[str, Any]]] = json.loads(manifest_path.read_text(encoding="utf-8"))

    t_init0 = time.perf_counter()
    tess = LibTesseract(tessdata_dir, lang="ara", oem=1)
    init_s = time.perf_counter() - t_init0

    # Warmup 1 blank image
    _ = tess.ocr_rgb(Image.new("RGB", (128, 32), (255, 255, 255)), 6)

    results: dict[str, Any] = {
        "tesseract_version": tess.version,
        "omp_thread_limit": os.environ.get("OMP_THREAD_LIMIT"),
        "init_once_s": round(init_s, 4),
        "suites": {},
    }
    try:
        for suite_name, items in manifest.items():
            lats: list[float] = []
            non_empty = 0
            for it in items:
                im = Image.open(it["path"]).convert("RGB")
                txt, dt = tess.ocr_rgb(im, int(it["psm"]))
                lats.append(dt)
                if txt:
                    non_empty += 1
            s_lats = sorted(lats)
            results["suites"][suite_name] = {
                "items": len(lats),
                "non_empty": non_empty,
                "mean_s": round(statistics.mean(lats), 5),
                "median_s": round(statistics.median(lats), 5),
                "p90_s": round(s_lats[int(0.90 * (len(s_lats) - 1))], 5),
                "p95_s": round(s_lats[int(0.95 * (len(s_lats) - 1))], 5),
                "min_s": round(min(lats), 5),
                "max_s": round(max(lats), 5),
            }
            print(
                f"  [libtesseract] {suite_name:<30} n={len(lats):3d} "
                f"med={results['suites'][suite_name]['median_s']*1000:6.1f}ms "
                f"mean={results['suites'][suite_name]['mean_s']*1000:6.1f}ms",
                flush=True,
            )
    finally:
        tess.close()

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
