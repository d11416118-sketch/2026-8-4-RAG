import json

from ingest import ingest_sources


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_rebuild_is_stable_and_append_skips_existing_source(tmp_path):
    source = tmp_path / "manual.txt"
    source.write_text("產品名稱：測試商品\n\n保存方式：請置於陰涼處。", encoding="utf-8")
    output_dir = tmp_path / "output"

    first_report = ingest_sources([source], [], output_dir=output_dir)
    first_units = _read_jsonl(output_dir / "extracted_units.jsonl")
    first_chunks = _read_jsonl(output_dir / "chunks.jsonl")

    second_report = ingest_sources([source], [], output_dir=output_dir)
    second_units = _read_jsonl(output_dir / "extracted_units.jsonl")
    second_chunks = _read_jsonl(output_dir / "chunks.jsonl")

    assert first_report["document_unit_count"] == second_report["document_unit_count"]
    assert first_report["chunk_count"] == second_report["chunk_count"]
    assert [unit["unit_id"] for unit in first_units] == [unit["unit_id"] for unit in second_units]
    assert [chunk["chunk_id"] for chunk in first_chunks] == [
        chunk["chunk_id"] for chunk in second_chunks
    ]

    append_report = ingest_sources([source], [], append=True, output_dir=output_dir)
    appended_chunks = _read_jsonl(output_dir / "chunks.jsonl")

    assert append_report["chunk_count"] == len(first_chunks)
    assert len(appended_chunks) == len({chunk["chunk_id"] for chunk in appended_chunks})
    assert any("已存在相同來源" in warning for warning in append_report["warnings"])


def test_multiple_sources_produce_distinct_chunk_ids(tmp_path):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("相同的產品內容。", encoding="utf-8")
    second.write_text("相同的產品內容。", encoding="utf-8")
    output_dir = tmp_path / "output"

    report = ingest_sources([first, second], [], output_dir=output_dir)
    chunks = _read_jsonl(output_dir / "chunks.jsonl")

    assert report["document_unit_count"] == 2
    assert len(chunks) == 2
    assert len({chunk["chunk_id"] for chunk in chunks}) == 2

