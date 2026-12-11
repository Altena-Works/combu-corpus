# PyTorch Compatibility Wrapper

`combu-corpus` is a standalone, zero-dependency Pure-Rust binary. This directory provides a thin, optional adapter (`combu_corpus_torch.py`) to run `combu-corpus` and stream its emitted `train.jsonl` / `val.jsonl` directly into a PyTorch `DataLoader`.

## Usage

```python
from torch.utils.data import DataLoader
from combu_corpus_torch import CombuJsonlIterableDataset, run_clean

# 1. Preprocess raw corpora via the Pure-Rust binary
manifest = run_clean(
    inputs="raw_corpus/",
    out_dir="clean_out",
    profile="auto",
    decontam=["eval/bench.json"],
    threads=16,
)
print(manifest["train_docs"], manifest["val_docs"])

# 2. Stream into PyTorch DataLoader with any tokenizer and optional sequence packing
ds = CombuJsonlIterableDataset(
    "clean_out/train.jsonl",
    tokenizer=lambda text: my_tokenizer.encode(text),
    seq_len=2048,
    eos_token_id=2,
)
loader = DataLoader(ds, batch_size=8, num_workers=4)
for batch in loader:
    ...
```

No native Python extension build or extra package installation is required—only `cargo build --release` and your existing PyTorch environment.
