"""Reproducible, SHA-256-verified fetcher for the 5 published-score acceptance test fixtures.

Downloads Salah's 4 published Misraj-DocOCR JSONLs from ``SalahALHaismawi/nuqta-ocr@9274f2a9``
and ``waraqa-v1/`` from ``SalahALHaismawi/Arabic-OCR-benchmark-predictions@85f60922``, verifying
EVERY acceptance fixture file (4 Misraj JSONLs + all 44 ``waraqa-v1`` score/prediction files)
against pinned SHA-256 digests before tests run.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

NUQTA_COMMIT = "9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6"
NUQTA_MISRAJ_BASE = (
    f"https://raw.githubusercontent.com/SalahALHaismawi/nuqta-ocr/{NUQTA_COMMIT}/benchmarks/predictions/misraj_dococr"
)
MISRAJ_CACHE_DIR = Path.home() / ".cache/review-nuqta/misraj_dococr"
HF_PRED_REPO = "SalahALHaismawi/Arabic-OCR-benchmark-predictions"
HF_PRED_COMMIT = "85f609220fdbd4e843b509730622f153d4d63a59"

PINNED_MISRAJ_SHA256: dict[str, str] = {
    "nuqta-ocr-4b_recommended.jsonl": "0f4c5fb1222c6b2c32d4b4389ee85d3a5c3b89cf7dea1a8d0519a669c43a89a8",
    "nuqta-ocr-4b_as-given.jsonl": "6485908aaa7e00b3fede113937555babc13bdaf15653ebd44737b8b7741253be",
    "nuqta-ocr-0.8b_recommended.jsonl": "92007afdd3b9cbf051eb384e518aec6701e6cec435625ccdfb6d7f5379853104",
    "nuqta-ocr-0.8b_as-given.jsonl": "5bf72fdd86391d3e26f3a5838c2714bd88c0d168e9fb79694e7b5d1fe7061f46",
}

PINNED_WARAQA_V1_SHA256: dict[str, str] = {
    "scores_page.misraj.json": "bc42bf2e6a8fbe52c46ee1badd89d2b87f8919fd57e57cabfebc41680fbcb090",
    "scores_page.kitab.json": "a9b278b04130e7ff091265640fe3e2395ad1f8783f9dbd0f28db8ab7510a25b2",
    "scores_line.kitab.json": "23a4daf16dda9c7863ce7c830f805cdeb82a12066a1a590cf43d28f55acb3590",
    "scores_line-nosplit.kitab.json": "92b9d46070b8520ae2d9903d1601e0f5edd72ee27a8244b244b258508f4d20ad",
    "page/misraj_dococr.jsonl": "e00b262c1e7dc2b2523b20449548a812dad22f790533fb8c4c09f318a49c7057",
    "page/kitab_adab.jsonl": "71f2bad3cdd31c5fa6379561745cf2e8624d0863705259e3a01d868cc6664229",
    "page/kitab_arabicocr.jsonl": "65b842c885b3f753b1cd380ea4073d27a45bca34f849dc0a2da1e9e0675b3010",
    "page/kitab_evarest.jsonl": "c043560917d11115f87fae169aa8199839ca5ae99c2f7937d2df7584fff2ecec",
    "page/kitab_hindawi.jsonl": "ed06d28fecbf0c7f85b617304ac0e34bb9177726a634481ae316dc13b719902e",
    "page/kitab_historicalbooks.jsonl": "5fc67bc734e6a0942b17df2689862b10fe8c0ec0ceb6d8146064add485fe4f0d",
    "page/kitab_historyar.jsonl": "173f912fc603b76d16390dd5e12a4f6f37dbbb990480d771049d5502d39f96a4",
    "page/kitab_isippt.jsonl": "fd4fddd5d6e1651d0c62b4838436fe87b33ef0b429e66850e2312ae391444e47",
    "page/kitab_khatt.jsonl": "2b2d1f46c20587e731750bffed6e3404917f3273e9df8eb4939bac1d2c30b80d",
    "page/kitab_khattparagraph.jsonl": "bcee880f5765ef281100e119c964bcbe4751055363b6edd2fd88cc264b70d3cf",
    "page/kitab_muharaf.jsonl": "2a0722cd54cafe9b606153e84016708ed17f1187e820014d914146b31d0889cd",
    "page/kitab_onlinekhatt.jsonl": "eff50f6bd83f7ad09dc2016666d704295b7460f0ba5c4074d1f5b49e6b6341ba",
    "page/kitab_patsocr.jsonl": "2622657f42358e326c16ef69fda55283caa3209c2ce7f994671a54611e10e233",
    "page/kitab_synthesizear.jsonl": "c4924dc8440a13d9b1fe9b562d467328dc8531abf010a0981f0e90af1c3636e0",
    "line/kitab_adab.jsonl": "d09abf806ea3b872f02b02b48e7c782ea5bdd8cd25736003d1d1c00956d13bcc",
    "line/kitab_arabicocr.jsonl": "35de3b22d50e1c840374b933b594d70bcbdff4e73f12d96f0cce8ee307846517",
    "line/kitab_evarest.jsonl": "286b6e891e1a6374fdfd8b4048fa9b64c16a1e0a8c6181ac5d8235addcfe033a",
    "line/kitab_hindawi.jsonl": "5ad9205716d613609187193cac698069ff5b8f823d525fe659472d5805e66c1b",
    "line/kitab_historicalbooks.jsonl": "e04de5f908efe7a1d32d89698d31b048fafbfb1fd9060e1266e52354a64baf89",
    "line/kitab_historyar.jsonl": "7e1a02aa76c2bd012b63e9668ed5a08c6cb3e78d27269e9e1614797ea5fcd06d",
    "line/kitab_isippt.jsonl": "a4b7302eb115503f551b2b80b50ae67b7d3c62213b49b27a8f9fb69bac248505",
    "line/kitab_khatt.jsonl": "c4236c6b99136133b8e22136bef84dae1b991dadf8c03f68013d13f0f61de673",
    "line/kitab_khattparagraph.jsonl": "9457d0faf995414bb3ac3f5f2487953410e438f9103be24aa08ba954be50a73a",
    "line/kitab_muharaf.jsonl": "209aab6a61996384f1a68bcf39b0464bb1b349bb56909fce04c08375a68a6f62",
    "line/kitab_onlinekhatt.jsonl": "df1b3ff8a260bf39219bf3bc5132e60c396963e5d17264f2f1015ae75bcf805e",
    "line/kitab_patsocr.jsonl": "e7add0f294bb079bc9dc0d647eb07079052e70e05e668e81c4ea23090a084769",
    "line/kitab_synthesizear.jsonl": "34f27c07f62b43c2952822828c6627b944f6bb808eb956b4f9cc0a31f20913d8",
    "line-nosplit/kitab_adab.jsonl": "b90f0dfabf266c5383dbf43048c8ea945753afe9f702f47c5b9adf8495a0e11b",
    "line-nosplit/kitab_arabicocr.jsonl": "b994ab41ef864831f04b86996bc2753a142f0def901ac595385f83e558b77a57",
    "line-nosplit/kitab_evarest.jsonl": "6208db9c5ed5321f59337b6a8a529e12c45afa216d2f68d93c9a2b57bd843391",
    "line-nosplit/kitab_hindawi.jsonl": "8e5bc1d4ec8fd4bef0708d811e7276eb5d8d067232da063a939ecaf3a2e82ee8",
    "line-nosplit/kitab_historicalbooks.jsonl": "55d1a2d936a10285f671f6dbdd6d199eeb8263546e60172e3e80755932778121",
    "line-nosplit/kitab_historyar.jsonl": "7e1a02aa76c2bd012b63e9668ed5a08c6cb3e78d27269e9e1614797ea5fcd06d",
    "line-nosplit/kitab_isippt.jsonl": "464d901d5fc3ad8931c6fe6a9ed8f73dbaddb5cc4723bf5387b24a57a3827684",
    "line-nosplit/kitab_khatt.jsonl": "c4236c6b99136133b8e22136bef84dae1b991dadf8c03f68013d13f0f61de673",
    "line-nosplit/kitab_khattparagraph.jsonl": "e424805b898505fefcf76b6b1ee6fcc77a381b5db3840cb166c0fda962d2246a",
    "line-nosplit/kitab_muharaf.jsonl": "c49a02607a7f48e33775886b5dad2fe7684eef42c8ee08f018a00b0ecb3d2a88",
    "line-nosplit/kitab_onlinekhatt.jsonl": "c47e055a0fab1fda8aa341e050322e462388ae9fcb19ac39dff78101d07bc52d",
    "line-nosplit/kitab_patsocr.jsonl": "e7add0f294bb079bc9dc0d647eb07079052e70e05e668e81c4ea23090a084769",
    "line-nosplit/kitab_synthesizear.jsonl": "34f27c07f62b43c2952822828c6627b944f6bb808eb956b4f9cc0a31f20913d8",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {label}: expected {expected}, got {actual}")
    return actual


def fetch_all() -> dict[str, str]:
    MISRAJ_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for fname, expected in PINNED_MISRAJ_SHA256.items():
        dest = MISRAJ_CACHE_DIR / fname
        if not dest.is_file():
            urllib.request.urlretrieve(f"{NUQTA_MISRAJ_BASE}/{fname}", dest)
        digests[fname] = _verify(dest, expected, fname)

    snap = Path(
        snapshot_download(
            HF_PRED_REPO,
            repo_type="dataset",
            revision=HF_PRED_COMMIT,
            allow_patterns=["waraqa-v1/*"],
        )
    )
    w_dir = snap / "waraqa-v1"
    for rel, expected in PINNED_WARAQA_V1_SHA256.items():
        digests[f"waraqa-v1/{rel}"] = _verify(w_dir / rel, expected, f"waraqa-v1/{rel}")
    return digests


if __name__ == "__main__":
    all_digests = fetch_all()
    print(f"Verified {len(all_digests)} pinned acceptance fixture files cleanly.")
