from __future__ import annotations

import json

import pytest
from docx import Document

from loaders.csv_loader import CsvLoader
from loaders.docx_loader import DocxLoader
from loaders.json_loader import JsonLoader


def test_docx_heading_paragraph_and_table_order(tmp_path) -> None:
    path = tmp_path / "manual.docx"
    document = Document()
    document.add_heading("保存方式", level=1)
    document.add_paragraph("未拆封冷藏三天。")
    table = document.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "產品名稱"
    table.rows[0].cells[1].text = "價格"
    table.rows[1].cells[0].text = "雲朵漢堡"
    table.rows[1].cells[1].text = "120"
    document.save(path)

    units = DocxLoader(path).load()

    assert units[0].locator_type == "paragraph"
    assert units[0].title == "保存方式"
    assert units[1].locator_type == "table"
    assert "產品名稱: 雲朵漢堡" in units[1].text
    assert "價格: 120" in units[1].text


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp950"])
def test_csv_encodings_rows_and_blank_fields(tmp_path, encoding) -> None:
    path = tmp_path / f"products-{encoding}.csv"
    path.write_bytes(
        "商品編號,商品名稱,價格,備註\r\nA001,雲朵漢堡,120,\r\n\r\n".encode(encoding)
    )

    with pytest.warns(UserWarning, match="空白資料列"):
        units = CsvLoader(path).load()

    assert len(units) == 1
    assert units[0].locator == "row-2"
    assert units[0].metadata["row"] == 2
    assert "商品名稱: 雲朵漢堡" in units[0].text
    assert "備註" not in units[0].text


def test_csv_missing_and_duplicate_headers_get_safe_names(tmp_path) -> None:
    path = tmp_path / "headers.csv"
    path.write_text(",價格,價格\nA001,120,130\n", encoding="utf-8-sig")

    with pytest.warns(UserWarning, match="替代名稱"):
        units = CsvLoader(path).load()

    assert "欄位1: A001" in units[0].text
    assert "價格_2: 130" in units[0].text


def test_json_root_list_and_nested_paths(tmp_path) -> None:
    path = tmp_path / "products.json"
    path.write_text(
        json.dumps(
            [
                {"product": {"name": "雲朵漢堡", "allergens": ["牛奶", "蛋"]}},
                {"product": {"name": "海洋漢堡"}},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    units = JsonLoader(path).load()

    assert len(units) == 2
    assert units[0].locator == "$[0]"
    assert "$[0].product.name: 雲朵漢堡" in units[0].text
    assert "$[0].product.allergens[1]: 蛋" in units[0].text


def test_json_root_dict_with_product_array(tmp_path) -> None:
    path = tmp_path / "catalog.json"
    path.write_text(
        '{"version":"2026","products":[{"name":"A"},{"name":"B"}]}',
        encoding="utf-8",
    )

    units = JsonLoader(path).load()
    locators = [unit.locator for unit in units]

    assert "$" in locators
    assert "$.products[0]" in locators
    assert "$.products[1]" in locators
    assert any(unit.metadata["json_path"] == "$.products[1]" for unit in units)
