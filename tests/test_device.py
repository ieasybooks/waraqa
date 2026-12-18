from pathlib import Path
from types import SimpleNamespace

import onnxruntime as ort
import pytest
from PIL import Image

from waraqa import Waraqa, cli
from waraqa.book import ModelPaths, convert, load_models
from waraqa.book.convert import load_models_from_paths

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


@pytest.fixture
def runtime(monkeypatch):
    opened = {}

    class Session:
        def __init__(self, path, options, providers, **kwargs):
            self.provider_options = dict(p for p in providers if isinstance(p, tuple))
            self.providers = [p if isinstance(p, str) else p[0] for p in providers]
            self.fallback = True
            self.threads = options.intra_op_num_threads
            opened[Path(path).stem] = self

        def get_providers(self):
            return self.providers

        def disable_fallback(self):
            self.fallback = False

        def get_inputs(self):
            return [SimpleNamespace(name="image")]

        def get_modelmeta(self):
            return SimpleNamespace(
                custom_metadata_map={"alphabet": "[]", "labels": "[]", "characters": "[]", "character": ""}
            )

    monkeypatch.setattr(ort, "get_available_providers", lambda: [CUDA, CPU])
    monkeypatch.setattr(ort, "preload_dlls", lambda **kwargs: None, raising=False)
    monkeypatch.setattr(ort, "InferenceSession", Session)
    return opened


def test_book_cpu_is_default_even_on_gpu_machine(runtime):
    models = load_models_from_paths(ModelPaths("r", "l", "layout", "c", tables="table"), threads=3)
    assert models.english is None
    assert set(runtime) == {"r", "l", "layout", "c", "table"}
    assert all(s.providers == [CPU] and s.threads == 3 for s in runtime.values())
    assert all(not s.provider_options for s in runtime.values())


def test_hub_line_reader_uses_cuda_for_its_finder(runtime, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo_id, filename: filename)
    Waraqa.from_hub("v1", device="cuda")
    assert set(runtime) == {"v1", "lines"}
    assert all(s.providers[0] == CUDA and not s.fallback for s in runtime.values())


def test_line_cli_propagates_device(runtime, monkeypatch, tmp_path):
    (tmp_path / "lines.onnx").touch()
    monkeypatch.setattr(Waraqa, "read_many", lambda self, images, **kwargs: ["نتيجة"])
    cli.main(["line.png", "--device", "cuda", "--model", "reader.onnx", "--model-dir", str(tmp_path)])
    assert set(runtime) == {"reader", "lines"}
    assert all(s.providers[0] == CUDA for s in runtime.values())


@pytest.fixture
def model_dir(tmp_path):
    from waraqa.book.convert import BOOK_MODELS

    for name in ["models/v1.onnx", *BOOK_MODELS.values()]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    return tmp_path


def test_all_book_models_use_cuda(runtime, model_dir):
    load_models(version="v1", model_dir=model_dir, device="cuda", threads=2)
    assert set(runtime) == {"v1", "lines", "layout", "couplets", "english", "tables"}
    for model in runtime.values():
        assert model.providers[0] == CUDA
        assert model.provider_options[CUDA] == {
            "use_tf32": 0,
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
        }
        assert not model.fallback
        assert model.threads == 2


def test_no_silent_cpu_session_on_cuda_failure(runtime, monkeypatch):
    monkeypatch.setattr(ort.InferenceSession, "get_providers", lambda self: [CPU])
    with pytest.raises(RuntimeError, match="CUDA.*reader.onnx"):
        Waraqa("reader.onnx", device="cuda")


def test_cuda_requires_gpu_runtime_before_download(runtime, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: pytest.fail("unexpected download"))
    monkeypatch.setattr(ort, "get_available_providers", lambda: [CPU])
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        Waraqa.from_hub(device="cuda")
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        load_models(device="cuda")
    with pytest.raises(SystemExit, match="2"):
        cli.main(["book.pdf", "--device", "cuda"])
    assert not runtime


def test_table_session_failure_is_explicit_for_cuda(runtime, monkeypatch):
    def fail_for_table(self):
        return [CPU] if runtime.get("table") is self else self.providers

    monkeypatch.setattr(ort.InferenceSession, "get_providers", fail_for_table)
    with pytest.raises(RuntimeError, match="CUDA.*table"):
        load_models_from_paths(ModelPaths("r", "l", "layout", "c", tables="table"), device="cuda")
    assert load_models_from_paths(ModelPaths("r", "l", "layout", "c"), device="cuda").tables is None


@pytest.mark.parametrize("workers", ["0", "1"])
def test_book_cli_does_not_fall_back_to_cpu(runtime, monkeypatch, tmp_path, model_dir, workers):
    image = tmp_path / "page.png"
    Image.new("L", (180, 250), 255).save(image)
    monkeypatch.setattr(ort.InferenceSession, "get_providers", lambda self: [CPU])
    with pytest.raises(RuntimeError, match="CUDA.*v1.onnx"):
        cli.main(
            [
                str(image),
                "--workers",
                workers,
                "--version",
                "v1",
                "--page",
                "--model-dir",
                str(model_dir),
                "--device",
                "cuda",
            ]
        )
    assert not (tmp_path / "page").exists()


def test_convert_rejects_ambiguous_device_and_invalid_workers(tmp_path, runtime):
    models = load_models_from_paths(ModelPaths("r", "l", "layout", "c"))
    with pytest.raises(ValueError, match="Preloaded"):
        convert("page.png", tmp_path, models=models, device="cuda")
    with pytest.raises(ValueError, match="workers"):
        convert("page.png", tmp_path, workers=2, device="cuda")
    with pytest.raises(ValueError, match="device"):
        convert("page.png", tmp_path, workers=2, device="other")
    with pytest.raises(SystemExit, match="2"):
        cli.main(["book.pdf", "--device", "cuda", "--workers", "2"])


def test_failed_table_load_keeps_cpu_book_usable(runtime, monkeypatch):
    def broken_table(self):
        if self is runtime.get("table"):
            raise RuntimeError("invalid table model")
        return SimpleNamespace(custom_metadata_map={"alphabet": "[]", "labels": "[]"})

    monkeypatch.setattr(ort.InferenceSession, "get_modelmeta", broken_table)
    paths = ModelPaths("r", "l", "layout", "c", tables="table")
    assert load_models_from_paths(paths).tables is None
    with pytest.raises(RuntimeError, match="invalid table model"):
        load_models_from_paths(paths, device="cuda")
