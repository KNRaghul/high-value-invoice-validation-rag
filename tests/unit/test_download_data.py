"""scripts/download_data.py without the network.

Only ``hf_hub_download`` is replaced: the fake writes a tiny parquet file (with an image column,
like the real dataset) into the folder the script asks for, and returns its path. Everything the
script itself does (reading parquet, dropping images, writing JSONL, hashing, cleaning up the
temporary folder) runs for real.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from invoice_rag import store
from invoice_rag.config import Settings

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "download_data.py"

ROWS = {
    "train": [
        (
            "X51000000001",
            "KEDAI ÉCLAIR SDN BHD",
            "25/12/2018",
            "RM 1,007.50",
            ["KEDAI", "TOTAL 1,007.50"],
        ),
        ("X51000000002", "SYARIKAT TWO", "2018-01-02", "9.00", ["TWO", "9.00"]),
    ],
    "test": [("X51000000003", "THIRD SHOP", "03/03/2019", "45.10", ["THIRD", "45.10"])],
}


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_parquet(path: Path, rows: list[tuple[str, str, str, str, list[str]]]) -> None:
    table = pa.table(
        {
            "key": [r[0] for r in rows],
            "entities": [
                {"company": r[1], "date": r[2], "address": "1 JALAN SATU", "total": r[3]}
                for r in rows
            ],
            "words": [r[4] for r in rows],
            "image": [{"bytes": b"\x89PNG fake image", "path": f"{r[0]}.jpg"} for r in rows],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


@pytest.fixture
def run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[Path, list[dict[str, Any]], str]:
    module = load_script()
    calls: list[dict[str, Any]] = []
    split_of = {v: k for k, v in module.SPLITS.items()}

    def fake_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        calls.append({"repo_id": repo_id, "filename": filename, **kwargs})
        path = Path(kwargs["local_dir"]) / filename
        write_parquet(path, ROWS[split_of[filename]])
        return str(path)

    monkeypatch.setattr(module, "hf_hub_download", fake_download)
    monkeypatch.chdir(tmp_path)  # no stray .env is read
    out = tmp_path / "raw" / "sroie.jsonl"
    monkeypatch.setattr(sys, "argv", ["download_data.py", "--out", str(out)])
    module.main()
    return out, calls, capsys.readouterr().out


def test_writes_one_jsonl_line_per_receipt_without_images(
    run: tuple[Path, list[dict[str, Any]], str],
) -> None:
    out, _, _ = run
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["split"], r["key"]) for r in lines] == [
        ("train", "X51000000001"),
        ("train", "X51000000002"),
        ("test", "X51000000003"),
    ]
    assert all(set(r) == {"split", "key", "entities", "words"} for r in lines)  # image dropped
    assert lines[0]["entities"]["company"] == "KEDAI ÉCLAIR SDN BHD"
    assert "ÉCLAIR" in out.read_text(encoding="utf-8")  # ensure_ascii=False: text kept as is
    assert lines[0]["words"] == ["KEDAI", "TOTAL 1,007.50"]


def test_downloads_the_pinned_revision_into_a_temporary_folder(
    run: tuple[Path, list[dict[str, Any]], str],
) -> None:
    out, calls, printed = run
    s = Settings(_env_file=None)
    assert [c["filename"] for c in calls] == [
        "data/train-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    ]
    for c in calls:
        assert (c["repo_id"], c["repo_type"], c["revision"]) == (
            s.dataset_repo,
            "dataset",
            s.dataset_revision,
        )
        assert c["local_dir"] == c["cache_dir"]
        assert Path(c["local_dir"]).parent == out.parent  # temp folder next to the output
        assert not Path(c["local_dir"]).exists()  # ...and removed afterwards
    assert sorted(p.name for p in out.parent.iterdir()) == ["sroie.jsonl"]  # no parquet left
    assert "temporary parquet folder removed: True" in printed


def test_prints_the_sha256_of_the_written_file(
    run: tuple[Path, list[dict[str, Any]], str],
) -> None:
    out, _, printed = run
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    assert f"wrote 3 records to {out}" in printed
    assert f"sha256={digest}" in printed


def test_output_loads_into_records(run: tuple[Path, list[dict[str, Any]], str]) -> None:
    out, _, _ = run
    records = store.load_jsonl(out)
    assert [(r.id, r.date, r.total, r.split) for r in records] == [
        ("X51000000001", "2018-12-25", 1007.5, "train"),
        ("X51000000002", "2018-01-02", 9.0, "train"),
        ("X51000000003", "2019-03-03", 45.1, "test"),
    ]


# --- Re-runs, the default output path and a failed download --------------------------------


def fake_hub(module: ModuleType, calls: list[dict[str, Any]], fail_on: str | None = None) -> Any:
    """A stand-in for ``hf_hub_download`` that raises for the ``fail_on`` split."""
    split_of = {v: k for k, v in module.SPLITS.items()}

    def fake_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        calls.append({"repo_id": repo_id, "filename": filename, **kwargs})
        if split_of[filename] == fail_on:
            raise OSError("connection reset")
        path = Path(kwargs["local_dir"]) / filename
        write_parquet(path, ROWS[split_of[filename]])
        return str(path)

    return fake_download


def test_rerun_overwrites_instead_of_appending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC-8: a second run leaves the same bytes and prints the same sha256."""
    module = load_script()
    monkeypatch.setattr(module, "hf_hub_download", fake_hub(module, []))
    monkeypatch.chdir(tmp_path)  # no stray .env is read
    out = tmp_path / "sroie.jsonl"
    monkeypatch.setattr(sys, "argv", ["download_data.py", "--out", str(out)])
    module.main()
    first = out.read_bytes()
    module.main()
    assert out.read_bytes() == first
    assert len(first.splitlines()) == 3
    assert capsys.readouterr().out.count(f"sha256={hashlib.sha256(first).hexdigest()}") == 2


def test_default_out_is_settings_raw_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC-8: with no --out, the output goes to Settings().raw_jsonl (RAG_RAW_JSONL honoured,
    nested parents created). chdir and the env var both keep the run away from the real data/."""
    module = load_script()
    monkeypatch.setattr(module, "hf_hub_download", fake_hub(module, []))
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "elsewhere" / "deep" / "raw.jsonl"
    monkeypatch.setenv("RAG_RAW_JSONL", str(target))
    monkeypatch.setattr(sys, "argv", ["download_data.py"])  # no --out
    module.main()
    assert len(target.read_text(encoding="utf-8").splitlines()) == 3
    assert f"wrote 3 records to {target}" in capsys.readouterr().out


def test_failed_download_raises_and_removes_the_temp_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-3: a failed download raises (not swallowed) and leaves no parquet behind."""
    module = load_script()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(module, "hf_hub_download", fake_hub(module, calls, fail_on="test"))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "sroie.jsonl"
    monkeypatch.setattr(sys, "argv", ["download_data.py", "--out", str(out)])
    with pytest.raises(OSError, match="connection reset"):
        module.main()
    assert [c["filename"] for c in calls] == list(module.SPLITS.values())  # failed on the 2nd
    assert not Path(calls[0]["local_dir"]).exists()  # temporary parquet folder removed
    assert not list(tmp_path.rglob("*.parquet"))


def test_failed_download_keeps_the_previous_file_and_removes_the_temp_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-3: the output is opened with "w" before any download, so a failure on the second
    (test) split leaves only the train rows, which `invoice-rag load` would load silently."""
    module = load_script()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(module, "hf_hub_download", fake_hub(module, calls, fail_on="test"))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "sroie.jsonl"
    out.write_text('{"previous": "good file"}\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["download_data.py", "--out", str(out)])
    with pytest.raises(OSError, match="connection reset"):
        module.main()
    assert [c["filename"] for c in calls] == list(module.SPLITS.values())  # failed on the 2nd
    assert not Path(calls[0]["local_dir"]).exists()  # temporary parquet folder removed
    assert out.read_text(encoding="utf-8") == '{"previous": "good file"}\n'
