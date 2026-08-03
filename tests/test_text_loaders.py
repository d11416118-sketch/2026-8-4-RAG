from __future__ import annotations

from loaders.text_loader import MarkdownLoader, TextLoader


def test_txt_utf8_chinese_and_blank_paragraphs(tmp_path) -> None:
    path = tmp_path / "manual.txt"
    path.write_text("第一段產品說明。\n\n\n第二段保存資訊。\n\n   \n第三段。", encoding="utf-8")

    units = TextLoader(path).load()

    assert units
    assert all(unit.text.strip() for unit in units)
    assert all(unit.source_type == "txt" for unit in units)
    assert "第一段產品說明" in units[0].text
    assert "第二段保存資訊" in "\n".join(unit.text for unit in units)


def test_markdown_preserves_heading_table_and_code(tmp_path) -> None:
    path = tmp_path / "faq.md"
    path.write_text(
        "# 保存方式\n\n冷藏三天。\n\n| 型號 | 天數 |\n|---|---|\n| A | 3 |\n\n"
        "## 指令範例\n\n```text\n# 這不是標題\n```\n",
        encoding="utf-8",
    )

    units = MarkdownLoader(path).load()

    assert [unit.title for unit in units] == ["保存方式", "指令範例"]
    assert "| 型號 | 天數 |" in units[0].text
    assert "# 這不是標題" in units[1].text
    assert units[0].metadata["heading_level"] == 1
