"""Thin PyTorch compatibility wrapper for `combu-corpus`.

`combu-corpus` itself is a zero-dependency Pure-Rust binary (`train.jsonl` / `val.jsonl`).
This optional adapter bridges the Rust CLI with `torch.utils.data.DataLoader` without
embedding any Python libraries inside `combu-corpus`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

try:
    import torch
    from torch.utils.data import IterableDataset, get_worker_info
except ImportError:  # pragma: no cover - allows importing CLI wrapper without torch installed
    torch = None  # type: ignore[assignment]
    IterableDataset = object  # type: ignore[assignment,misc]

    def get_worker_info() -> Any:
        return None


def find_combu_corpus_bin(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Locate the `combu-corpus` executable via explicit path, env var, PATH, or local build."""
    if explicit is not None:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"combu-corpus binary not found at {p}")

    env_bin = os.environ.get("COMBU_CORPUS_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)

    which = shutil.which("combu-corpus")
    if which:
        return Path(which)

    exe = "combu-corpus.exe" if os.name == "nt" else "combu-corpus"
    repo_candidate = Path(__file__).resolve().parents[2] / "target" / "release" / exe
    if repo_candidate.exists():
        return repo_candidate

    raise FileNotFoundError(
        "Could not find `combu-corpus` binary. Build with `cargo build --release` "
        "or pass `binary=...` / set `COMBU_CORPUS_BIN`."
    )


def run_clean(
    inputs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    out_dir: str | os.PathLike[str],
    *,
    profile: str = "auto",
    norm: str = "safe",
    decontam: Sequence[str | os.PathLike[str]] = (),
    decontam_ngram: int = 13,
    val_ratio: float = 0.01,
    threads: int | None = None,
    extra_args: Sequence[str] = (),
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run `combu-corpus clean` and return the parsed `dataset_manifest.json`."""
    bin_path = find_combu_corpus_bin(binary)
    if isinstance(inputs, (str, os.PathLike)):
        in_spec = str(inputs)
    else:
        in_spec = ",".join(str(p) for p in inputs)

    out_path = Path(out_dir)
    cmd = [
        str(bin_path),
        "clean",
        "--input",
        in_spec,
        "--out-dir",
        str(out_path),
        "--profile",
        profile,
        "--norm",
        norm,
        "--decontam-ngram",
        str(decontam_ngram),
        "--val-ratio",
        str(val_ratio),
    ]
    if decontam:
        cmd.extend(["--decontam", ",".join(str(p) for p in decontam)])
    if threads is not None:
        cmd.extend(["--threads", str(threads)])
    cmd.extend(extra_args)

    subprocess.run(cmd, check=True)
    return json.loads((out_path / "dataset_manifest.json").read_text(encoding="utf-8"))


class CombuJsonlIterableDataset(IterableDataset):
    """Streaming PyTorch `IterableDataset` over JSONL splits emitted by `combu-corpus`.

    Supports multi-worker `DataLoader` sharding, DDP rank sharding, custom tokenizers
    (Hugging Face `tokenizers`, `tiktoken`, SentencePiece, etc.), and fixed-length token packing.
    """

    def __init__(
        self,
        paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        *,
        text_field: str = "text",
        tokenizer: Callable[[str], Sequence[int]] | None = None,
        seq_len: int | None = None,
        eos_token_id: int | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__()
        if isinstance(paths, (str, os.PathLike)):
            self.paths = [Path(paths)]
        else:
            self.paths = [Path(p) for p in paths]
        self.text_field = text_field
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.eos_token_id = eos_token_id
        self.rank = max(0, rank)
        self.world_size = max(1, world_size)

    def _iter_texts(self) -> Iterator[str]:
        worker = get_worker_info()
        if worker is None:
            num_shards = self.world_size
            shard_id = self.rank
        else:
            num_shards = self.world_size * worker.num_workers
            shard_id = self.rank * worker.num_workers + worker.id

        line_idx = 0
        for path in self.paths:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for raw in f:
                    if not raw.strip():
                        continue
                    if (line_idx % num_shards) == shard_id:
                        yield json.loads(raw)[self.text_field]
                    line_idx += 1

    def __iter__(self) -> Iterator[Any]:
        if self.tokenizer is None:
            yield from self._iter_texts()
            return

        if self.seq_len is None:
            for text in self._iter_texts():
                ids = list(self.tokenizer(text))
                if self.eos_token_id is not None:
                    ids.append(self.eos_token_id)
                yield torch.tensor(ids, dtype=torch.long) if torch is not None else ids
            return

        buf: list[int] = []
        for text in self._iter_texts():
            buf.extend(self.tokenizer(text))
            if self.eos_token_id is not None:
                buf.append(self.eos_token_id)
            while len(buf) >= self.seq_len:
                chunk = buf[: self.seq_len]
                buf = buf[self.seq_len :]
                yield torch.tensor(chunk, dtype=torch.long) if torch is not None else chunk
