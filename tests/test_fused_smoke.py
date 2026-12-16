"""Streaming cache materialisation preserves the original document text convention."""
import importlib.util
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

spec = importlib.util.spec_from_file_location("prepare_fused_smoke", Path(__file__).resolve().parents[1] / "scripts/prepare_fused_smoke.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_streamed_document_text(tmp_path):
    path = tmp_path / "corpus.parquet"
    pq.write_table(pa.table({"_id": ["a", "b", "c"], "title": [" Title ", None, "skip"],
                             "text": ["Body", "text", None]}), path, row_group_size=1)
    assert module.selected_documents(path, {"a", "b"}) == {"a": "Title  Body", "b": "text"}
    with pytest.raises(ValueError, match="missing 1"):
        module.selected_documents(path, {"missing"})
