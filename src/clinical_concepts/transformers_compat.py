"""Compatibility helpers for loading frozen local Transformers tokenizers."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any


_TOKENIZER_FILE_NAMES = frozenset(
    {
        "added_tokens.json",
        "config.json",
        "merges.txt",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "spiece.model",
        "tokenizer.model",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "vocab.txt",
    }
)


def _is_tokenizer_file(path: Path) -> bool:
    return (
        path.name in _TOKENIZER_FILE_NAMES
        or path.name.startswith("tokenizer.")
        or path.suffix == ".jinja"
    )


def load_local_fast_tokenizer(model_dir: str | Path) -> Any:
    """Load local tokenizer metadata safely under Transformers 5.1.

    Transformers 5.1 passes ``fix_mistral_regex`` both explicitly and through
    ``**kwargs`` when a large-vocabulary tokenizer has that saved key. The
    frozen BERT checkpoints predate that behavior, so an ephemeral sanitized
    metadata copy is used without changing the checksummed artifact.
    """

    from transformers import AutoTokenizer

    root = Path(model_dir)
    config_path = root / "tokenizer_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"tokenizer config not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "fix_mistral_regex" not in config:
        return AutoTokenizer.from_pretrained(
            root,
            use_fast=True,
            local_files_only=True,
        )

    with tempfile.TemporaryDirectory(prefix="clinical-tokenizer-") as temp_dir:
        temporary_root = Path(temp_dir)
        for source in root.iterdir():
            if source.is_file() and _is_tokenizer_file(source):
                shutil.copy2(source, temporary_root / source.name)
        sanitized = dict(config)
        sanitized.pop("fix_mistral_regex", None)
        (temporary_root / "tokenizer_config.json").write_text(
            json.dumps(sanitized, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tokenizer = AutoTokenizer.from_pretrained(
            temporary_root,
            use_fast=True,
            local_files_only=True,
        )

    tokenizer.name_or_path = str(root)
    if isinstance(getattr(tokenizer, "init_kwargs", None), dict):
        tokenizer.init_kwargs["name_or_path"] = str(root)
    return tokenizer
