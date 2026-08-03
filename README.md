# 本機多格式產品知識 RAG

這是一個在 Windows 本機執行的 RAG（Retrieval-Augmented Generation，檢索增強生成）MVP。它可以把多種產品文件統一轉成 `DocumentUnit`，再沿用同一套切塊、Embedding、Chroma 檢索、Context 組裝與回答生成流程。

目前核心元件：

- Ollama API：`http://localhost:11434`
- Embedding 模型：`batiai/qwen3-embedding:4b`，程式預期 2560 維
- 生成模型：`qwen3:4b`
- 向量資料庫：Chroma PersistentClient
- API：FastAPI
- OCR：PyMuPDF 呼叫 Tesseract；只有文字不足、品質異常的 PDF 頁面與圖片會使用

本專案沒有使用 LangChain 或 LlamaIndex，也沒有內建 n8n workflow。

## 1. 完整 RAG 架構

```text
本機文件或明確指定的靜態網頁
    ↓
格式專用 Loader
    ↓
統一 DocumentUnit
    ↓
統一切塊（chunk_size / chunk_overlap）
    ↓
output/chunks.jsonl
    ↓
Ollama Embedding
    ↓
Chroma product_knowledge collection
    ↓
使用者問題 Embedding
    ↓
Top-K 召回
    ↓
Context 重組與來源編號
    ↓
qwen3:4b 生成
    ↓
回答、來源位置與耗時
```

`retrieve.py` 和 `POST /retrieve` 只執行到 Top-K 召回，不會呼叫生成模型。`chat.py` 和 `POST /chat` 才會組裝 Context 並呼叫 `qwen3:4b`。

## 2. 支援格式

| 來源 | 副檔名或入口 | `source_type` | 單位與位置 | 備註 |
|---|---|---|---|---|
| 一般文字 PDF | `.pdf` | `pdf` | 每頁；`locator_type=page` | 先用 `pypdf` 抽取文字 |
| 掃描或舊字型 PDF | `.pdf` | `pdf` | 每頁；`locator_type=page` | 文字少於 50 字元或品質檢查判定為亂碼時才嘗試 OCR |
| 圖片 | `.png`、`.jpg`、`.jpeg`、`.bmp`、`.tif`、`.tiff`、`.webp` | `image` | 圖片頁序；`locator_type=image` | 需要 Tesseract；多頁 TIFF 保留順序 |
| TXT | `.txt` | `txt` | 段落；`locator_type=paragraph` | 支援多種中文文字編碼 |
| Markdown | `.md`、`.markdown` | `markdown` | 標題區段；`locator_type=section` | 保留標題、表格、清單與程式碼區塊 |
| Word | `.docx` | `docx` | 段落或表格列 | 保留段落與表格順序；不處理內嵌圖片 OCR |
| CSV | `.csv` | `csv` | 每一資料列；`locator_type=row` | 第一列作欄名，保留實際 CSV 行號 |
| JSON | `.json` | `json` | 物件或陣列項目；`locator_type=item` | 保留 JSON path，避免單一超長單位 |
| 公開靜態網頁 | `ingest.py --url` | `web` | 標題／段落區段；`locator_type=url` | 只抓明確 URL，不追蹤連結，不執行 JavaScript |

除此表外的檔案格式目前不支援。網頁匯入只存在於命令列，FastAPI 沒有提供遠端 URL 匯入端點。

## 3. 統一 DocumentUnit

每個 Loader 都只負責解析來源並回傳 `list[DocumentUnit]`，不會建立 Embedding 或呼叫生成模型。主要欄位如下：

| 欄位 | 用途 |
|---|---|
| `unit_id` | 根據來源、位置與文字產生的穩定 SHA-256 ID |
| `source` | 檔名或完整網址 |
| `source_type` | `pdf`、`image`、`txt`、`markdown`、`docx`、`csv`、`json` 或 `web` |
| `locator_type` | `page`、`paragraph`、`table`、`row`、`item`、`section`、`image` 或 `url` |
| `locator` | 頁碼、`row-3`、JSON path、章節編號、圖片序號或網址 |
| `title` | 文件標題、目前章節標題或空字串 |
| `text` | 後續切塊及索引使用的原文 |
| `metadata` | 頁碼、行號、JSON path、OCR 狀態等可選資料 |

寫入 Chroma 前會移除 `None`，且 metadata 只保留 `str`、`int`、`float`、`bool`。PDF 的 `page`、CSV 的 `row`、JSON 的 `item_index`／`json_path`、網頁的 `url` 與圖片的 `image_index` 仍會以可選欄位保留。

## 4. 各格式如何轉換

### TXT 與 Markdown

文字編碼會依序嘗試 `utf-8-sig`、`utf-8`、`cp950`、`big5`。

- TXT 依空白行切成段落；很短的相鄰段落可能合理合併。
- Markdown 依 `#` 到 `######` 標題建立區段，標題行本身會保留在文字中。
- Markdown 表格、清單及 fenced code block 不會被移除或改寫。

### DOCX

使用 `python-docx`，在支援時採用 `Document.iter_inner_content()` 依原始順序讀取段落與表格。`Heading 1`、`Heading 2` 等樣式會更新目前章節標題；標題本身用於 `title`，一般段落各自成為單位。

表格若第一列看起來像欄名，後續每列會轉為：

```text
產品名稱: 雲朵漢堡
價格: 120
保存期限: 3 天
```

合併儲存格會保留可讀文字並產生警告，但複雜版面不保證能完美還原。DOCX 內嵌圖片目前不做 OCR。

### CSV

CSV 使用 Python 標準函式庫 `csv`，不需要 pandas。第一列是欄名，每個非空資料列建立一個 `DocumentUnit`。例如 CSV 第 8 行會保留 `row=8`、`locator=row-8`，並轉成容易檢索的「欄位: 值」文字。空值省略，整列空白會略過並警告；空白或重複欄名會改成安全且可辨識的名稱。分隔符無法判斷時改用逗號並警告。

### JSON

- 根節點是 list：每個元素各自建立單位，如 `$[0]`。
- 根節點是單一 dict 且沒有 top-level list：整個物件建立單位。
- dict 的 top-level key 若是陣列：陣列元素分別建立單位，如 `$.products[2]`。
- 巢狀值攤平成可讀的 JSON path，例如 `$.product.allergens[0]: 牛奶`。
- 單一 JSON 單位超過 8000 字元時會分段，之後仍會經過統一切塊。

### 靜態網頁

網頁 Loader 使用 `requests` 與 Beautiful Soup，只抓取使用者透過 `--url` 明確指定的單一網址。它會設定 User-Agent、connect/read timeout、檢查 HTTP 狀態與 HTML content type，且最大下載 5 MB。

解析時移除 `script`、`style`、`noscript`、`svg`、`form`、`nav`、`footer`、`header`，優先讀取 `main` 或 `article`，找不到才使用 `body`。擷取標題、段落、清單及表格，不會遞迴爬站，也不會執行 JavaScript。若主要內容是前端 JavaScript 動態載入，可能只能取得很少內容並顯示警告。

## 5. 專案目錄

```text
RAGtest/
├─ data/                         待匯入的本機來源
├─ output/                       DocumentUnit、Chunk 與報告
├─ storage/chroma/               Chroma 持久化資料
├─ loaders/
│  ├─ __init__.py                副檔名與 Loader 註冊
│  ├─ base.py                    共用檔案檢查、編碼與警告
│  ├─ ocr.py                     Tesseract 檢查與 PyMuPDF OCR
│  ├─ pdf_loader.py              一般 PDF 與逐頁 OCR fallback
│  ├─ image_loader.py            圖片及多頁 TIFF OCR
│  ├─ text_loader.py             TXT 與 Markdown
│  ├─ docx_loader.py             DOCX 段落與表格
│  ├─ csv_loader.py              CSV 每列匯入
│  ├─ json_loader.py             JSON 攤平與項目切分
│  └─ web_loader.py              明確 URL 的靜態 HTML 匯入
├─ tests/                        pytest 單元與整合測試
├─ document_models.py            DocumentUnit、穩定 ID、Chroma metadata 清理
├─ document_chunker.py           對 DocumentUnit 執行統一切塊
├─ ingest.py                     多格式主要匯入入口
├─ extract_and_chunk.py          舊版單一 PDF 相容入口
├─ preview_chunks.py             預覽統一 Chunk
├─ embedding_client.py           Ollama /api/embed client
├─ build_index.py                建立 product_knowledge Chroma collection
├─ retriever.py                  CLI 與 API 共用的檢索邏輯
├─ retrieve.py                   純召回命令列
├─ source_display.py             通用來源位置格式化
├─ context_builder.py            Context 與來源編號組裝
├─ prompts.py                    通用產品客服規則與拒答句
├─ ollama_chat_client.py         Ollama /api/chat client
├─ rag_service.py                檢索、生成、引用驗證的共用服務
├─ chat.py                       完整 RAG 命令列
├─ api.py                        FastAPI 應用程式
├─ check_environment.py          Python、Ollama、OCR、Chroma 環境檢查
├─ config.py                     集中設定
├─ requirements.txt              Python 依賴
├─ pytest.ini                    pytest marker 設定
└─ README.md                     本文件
```

`__pycache__/`、`.pytest_cache/` 是執行時快取。`.venv/` 是專案虛擬環境，不是資料來源。

## 6. 環境需求

目前實際測試環境：

- Windows
- Python 3.14.4
- Ollama，API 預設為 `http://localhost:11434`
- `batiai/qwen3-embedding:4b`
- `qwen3:4b`
- 掃描 PDF／圖片 OCR 才需要 Tesseract、`chi_tra` 與 `eng`

確認模型：

```powershell
ollama list
```

清單中應包含：

```text
batiai/qwen3-embedding:4b
qwen3:4b
```

缺少時可執行：

```powershell
ollama pull batiai/qwen3-embedding:4b
ollama pull qwen3:4b
```

## 7. 第一次安裝

以下指令都在專案根目錄執行。

### 7.1 建立與啟動虛擬環境

先確認目前 `python` 是 3.14：

```powershell
python --version
python -m venv .venv
```

啟動：

```powershell
.\.venv\Scripts\Activate.ps1
```

若目前 PowerShell 執行原則阻擋腳本，可只對目前視窗暫時放行：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

也可完全不啟用，將後續 `python` 改成 `.\.venv\Scripts\python.exe`。

### 7.2 安裝依賴

```powershell
python -m pip install -r requirements.txt
```

直接依賴包括 `pypdf`、`requests`、`chromadb`、`fastapi[standard]`、`PyMuPDF`、`python-docx`、`beautifulsoup4` 與 `pytest`。Tesseract 是獨立的 Windows 程式，不會由 pip 安裝。

### 7.3 確認環境

先啟動 Ollama，再執行：

```powershell
Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -Method Get
python check_environment.py
```

`check_environment.py` 會列出 Python 版本、Ollama、兩個模型、Tesseract、OCR 語言、Chroma collection 與支援格式。缺少 OCR 不會讓非 OCR 格式失敗。

## 8. 安裝與設定 Tesseract OCR

只有掃描 PDF 及圖片需要 Tesseract。一般文字 PDF、TXT、Markdown、DOCX 文字、CSV、JSON 與靜態 HTML 不依賴它。

1. 在 Windows 安裝可用的 Tesseract OCR。
2. 確認 `tesseract.exe` 已加入 PATH，或在 `config.py` 把 `TESSERACT_COMMAND` 設為完整執行檔路徑。
3. 在 Tesseract 的 `tessdata` 目錄安裝 `chi_tra.traineddata` 與 `eng.traineddata`。
4. 若程式無法推斷資料目錄，在 `config.py` 設定 `TESSDATA_PREFIX`，或設定同名環境變數。
5. 驗證：

```powershell
tesseract --version
tesseract --list-langs
python check_environment.py
```

`--list-langs` 必須看到 `chi_tra` 和 `eng`。目前 OCR 設定為：

```python
OCR_ENABLED = True
OCR_LANGUAGES = "chi_tra+eng"
OCR_DPI = 300
OCR_MIN_TEXT_CHARS = 50
OCR_MIN_PRINTABLE_RATIO = 0.85
OCR_MAX_CONTROL_RATIO = 0.02
OCR_MAX_SUSPICIOUS_RATIO = 0.08
OCR_MIN_NATURAL_LANGUAGE_RATIO = 0.55
OCR_MIN_TEXT_QUALITY_SCORE = 0.75
```

PDF 每頁會先用 `pypdf` 抽字，再評估有效字數、可列印字元、控制字元、可疑 Latin-1／特殊符號、自然語言比例、replacement character、單字元噪音與綜合分數。中文比例只是觀測值，不會因中文很少就判定失敗，因此正常英文手冊仍能通過。

低字數或文字品質異常時才執行 PyMuPDF OCR。OCR 成功後只使用 OCR 結果，不會和原始亂碼拼接；OCR 失敗時保留原文字並在報告警告。`output/ingestion_report.json` 和 `.txt` 會記錄每頁 OCR 原因、成功／失敗、前後字數及品質分數。圖片 OCR 完全無文字時不會產生空白 Chunk。

OCR 品質會受解析度、文字大小、旋轉、模糊、壓縮、表格版面與背景干擾影響。可參考 [PyMuPDF OCR 官方說明](https://pymupdf.readthedocs.io/en/latest/recipes-ocr.html)。

## 9. 從新文件建立知識庫

### 步驟一：放入 `data/`

例如：

```text
data/manual.pdf
data/faq.md
data/products.csv
data/products.json
data/label.jpg
```

多個來源可以同時成為同一個 Chroma collection。

### 步驟二：執行統一匯入

遞迴匯入 `data/` 中所有支援檔案：

```powershell
python ingest.py data --recursive
```

單一檔案：

```powershell
python ingest.py data\manual.pdf
```

手動強制整份 PDF 使用 OCR：

```powershell
python ingest.py data\manual.pdf --force-ocr
```

只手動指定部分頁面（頁碼從 1 開始）：

```powershell
python ingest.py data\manual.pdf --ocr-pages 1,2,20,84
```

未指定的頁面仍會接受自動品質檢查；若品質本身過差，仍會自動 OCR。

多個檔案：

```powershell
python ingest.py data\manual.pdf data\faq.md data\products.csv
```

加入一個明確指定的靜態網頁：

```powershell
python ingest.py data --recursive --url "https://example.com/product"
```

只匯入網頁也可以：

```powershell
python ingest.py --url "https://example.com/product"
```

預設是重建模式，會覆寫統一匯入輸出，避免舊資料殘留。不支援的檔案會警告後略過。

若確定要保留既有來源，可使用：

```powershell
python ingest.py data\new-faq.md --append
```

`--append` 會略過已存在的相同來源，並用穩定 `unit_id`／`chunk_id` 去除重複。一般更新或替換文件時仍建議使用預設重建模式。

程式也實際支援：

```powershell
python ingest.py data --recursive --chunk-size 700 --chunk-overlap 120
```

### 步驟三：檢查輸出

統一匯入會建立或覆寫：

- `output/extracted_units.jsonl`：每行一個完整 `DocumentUnit`。
- `output/chunks.jsonl`：每行一個供 Embedding 使用的通用 Chunk。
- `output/ingestion_report.json`：機器可讀的來源、格式、Unit、Chunk、警告與 OCR 失敗統計。
- `output/ingestion_report.txt`：方便人工閱讀的同類摘要。

所有 JSON 使用 UTF-8 且 `ensure_ascii=False`。

預覽 Chunk：

```powershell
python preview_chunks.py --limit 10
```

也可用 `--input` 查看其他 JSONL：

```powershell
python preview_chunks.py --input output\chunks.jsonl --limit 5
```

### 步驟四：建立向量索引

```powershell
python build_index.py
```

程式會讀取 `output/chunks.jsonl`，每批最多 8 筆呼叫 `batiai/qwen3-embedding:4b`，驗證每個向量為 2560 維，然後重建 `product_knowledge` collection。它只刪除同名 collection，不會刪除其他 collection。報告寫到 `output/index_report.txt`。

每次新增、刪除、替換來源，或修改切塊結果後，都必須重新執行：

```powershell
python ingest.py data --recursive
python build_index.py
```

否則 Chroma 仍會查到舊索引。更換 Embedding 模型或維度時也必須重建索引。

### 步驟五：純召回

互動模式：

```powershell
python retrieve.py
```

單次問題與 Top-K：

```powershell
python retrieve.py "這項產品可以微波嗎？"
python retrieve.py "這項產品可以微波嗎？" --top-k 3
```

輸入 `exit` 或 `quit` 可離開互動模式。cosine distance 是距離，不是百分比，通常越低表示向量越接近。純召回即使沒有正確答案，也仍會回傳最近的 Chunk。

### 步驟六：命令列完整 RAG

互動模式：

```powershell
python chat.py
```

單次問題：

```powershell
python chat.py "這項產品可以微波嗎？"
```

`chat.py` 使用 `CHAT_TOP_K = 5`，目前沒有 `--top-k` 參數。輸入 `exit` 或 `quit` 可離開。`SHOW_RETRIEVED_CONTEXT = True` 時，回答後會顯示完整檢索 Context。

生成模型只能依據實際來源回答；資料不足時指定拒答句為：

```text
目前匯入的產品資料中沒有足夠資訊可以確認。
```

### 步驟七：啟動 FastAPI

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

開啟 Swagger UI：

```text
http://127.0.0.1:8000/docs
```

## 10. 舊版單一 PDF 相容入口

原本的 PDF 指令仍保留：

```powershell
python extract_and_chunk.py data\manual.pdf
python extract_and_chunk.py data\manual.pdf --chunk-size 700 --chunk-overlap 120
```

它仍會輸出：

- `output/extracted_pages.jsonl`
- `output/chunks.jsonl`
- `output/report.txt`

之後可直接執行 `python build_index.py`。但新專案流程應優先使用 `ingest.py`，因為它會產生完整 `DocumentUnit` 與多格式匯入報告。

## 11. 切塊規則

統一匯入與舊 PDF 入口都重用同一個已測試的切塊函式：

- 預設 `chunk_size = 700` 個 Python 字元。
- 預設 `chunk_overlap = 120` 個 Python 字元。
- 切點依序找兩個換行、單一換行、中文 `。？！；`、中文逗號 `，`、空格，最後才硬切。
- 空白 Chunk 會過濾。
- overlap 不會生成完全相同的 Chunk，也有防止無限迴圈的保護。
- `chunk_id` 至少根據來源、位置及文字建立穩定 hash，不使用跨文件會衝突的流水號。

Overlap 讓相鄰 Chunk 保留少量共同文字，降低一句話剛好跨切點而失去上下文的風險，因此相鄰 Chunk 有部分重複不一定是錯誤。

每個 `DocumentUnit` 各自切塊。PDF 不跨頁合併，以保留準確頁碼；CSV 短資料列通常保持一塊；Markdown 標題會和同區段內容留在一起；不同網頁章節也不會無條件混合。PDF 頁首、頁尾、水印或跨頁重複標題仍可能成為檢索噪音，應人工預覽。

## 12. 來源引用顯示

不同格式共用相同 RAG，但位置會依來源類型顯示：

```text
PDF       manual.pdf，第 2 頁
CSV       products.csv，第 8 列
JSON      products.json，$.products[3]
DOCX      manual.docx，章節「保存方式」
Markdown  faq.md，章節「退貨規則」
網頁      產品官網，https://example.com/product
圖片      label.jpg，圖片 1
```

Context 中的 `[來源1]`、`[來源2]` 從實際召回資料依序建立，完全重複的 Chunk 不會加入兩次。模型不得引用不存在的來源編號。

## 13. API

API 名稱是 `Local Product RAG API`，包含四個端點。

### `GET /`

確認 FastAPI 程式正在執行：

```json
{
  "name": "Local Product RAG API",
  "status": "running",
  "docs": "/docs"
}
```

### `GET /health`

回傳 Ollama、目前 collection、索引 Chunk 數量及模型名稱。`ok` 只有在 Ollama／模型可用且 collection 非空時才是 `true`。

### `POST /retrieve`

只做 Top-K 召回。Request Body：

```json
{
  "question": "這項產品可以微波嗎？",
  "top_k": 3
}
```

回傳 `question`、`results` 與 `retrieval_seconds`。每個 result 包含完整 `text`、`char_count`、distance，以及通用來源欄位。

### `POST /chat`

執行檢索、Context 組裝與回答生成。Request Body：

```json
{
  "question": "這項產品可以微波嗎？",
  "top_k": 3,
  "include_context": false
}
```

`top_k` 預設為 3，API 允許 1 到 8。回傳主要欄位：

- `answer`：最終回答。
- `status`：`answered` 或 `insufficient_context`。
- `sources`：實際交給模型的來源清單。
- `timings`：檢索、生成及總耗時。
- `context`：`include_context=true` 時是完整 Context，否則是 `null`。

每個 API source 至少包含：

- `rank`
- `source`
- `source_type`
- `locator_type`
- `locator`
- `title`
- `chunk_id`
- `distance`
- `preview`

依格式還可能包含 `page`、`row`、`item_index`、`url`、`json_path`、`image_index`、`ocr_used`、`ocr_language`。API 不要求每個來源都具有 `page`。

`status=insufficient_context` 表示回答精確等於指定拒答句。向量搜尋仍可能在 `sources` 回傳最近鄰，不能把它誤解為文件含有答案。

## 14. PowerShell API 測試

健康檢查：

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get
```

純召回：

```powershell
$retrieveBody = @{
    question = "冷藏可以保存幾天？"
    top_k = 3
} | ConvertTo-Json

$retrieveResponse = Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/retrieve" `
    -Method Post `
    -ContentType "application/json; charset=utf-8" `
    -Body $retrieveBody

$retrieveResponse.results
```

完整 RAG：

```powershell
$chatBody = @{
    question = "這項產品可以微波嗎？"
    top_k = 3
    include_context = $false
} | ConvertTo-Json

$chatResponse = Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/chat" `
    -Method Post `
    -ContentType "application/json; charset=utf-8" `
    -Body $chatBody

$chatResponse.answer
$chatResponse.sources
```

## 15. 提供給 n8n 呼叫

本專案沒有建立 n8n workflow；可自行用 HTTP Request 節點呼叫既有 API。

若 n8n 直接執行在同一台 Windows：

```text
Method: POST
URL: http://127.0.0.1:8000/chat
Body Content Type: JSON
```

```json
{
  "question": "這項產品可以微波嗎？",
  "top_k": 3,
  "include_context": false
}
```

下游節點可用 `{{ $json.answer }}` 取得回答。

不同電腦不能用 `127.0.0.1` 指向 RAG 主機。請在 RAG 主機啟動：

```powershell
python -m uvicorn api:app --host 0.0.0.0 --port 8000
ipconfig
```

找到 RAG 主機的 IPv4，例如 `192.168.1.50`，n8n 使用 `http://192.168.1.50:8000/chat`。`0.0.0.0` 是綁定位址，不是客戶端 URL。還需確認 Windows 防火牆允許該網路設定檔的 TCP 8000 入站連線。

n8n 若在 Docker Desktop 容器中，容器內的 `127.0.0.1` 是容器自己；通常應使用：

```text
http://host.docker.internal:8000/chat
```

API 目前沒有 API Key，不應直接開放到不受信任網路或公網。

## 16. 測試資料與人工驗證

每次更新資料至少準備三類問題：

1. 文件中有直接答案，例如規格、保存天數或操作方式。
2. 需要整合多段／多來源資料，例如同時詢問保存與加熱注意事項。
3. 文件中沒有答案，例如文件未記載的價格、庫存、付款或門市。

每題應人工檢查：

- Top-K 是否找到正確內容。
- 回答是否忠於來源，沒有用模型常識補充。
- PDF 頁碼、CSV 行號、JSON path、章節或 URL 是否正確。
- 每個 `[來源N]` 是否支持前面的結論。
- 文件無答案時是否使用指定拒答句。
- 是否意外輸出 Thinking 過程。

不要只用單一固定 distance 門檻判斷有無答案；不同問題與資料的距離分布不同。System prompt、低 temperature 與引用檢查都不能百分之百消除幻覺，正式資料仍需測試題集及人工查核。

## 17. 執行 pytest

全部離線測試：

```powershell
python -m pytest -q
```

顯示測試名稱：

```powershell
python -m pytest tests -v
```

一般測試會 mock Ollama、網頁及 OCR，不會下載模型或真的連外。可選的 Tesseract 本機整合測試標記為 `integration`；環境沒有 Tesseract 或必要 OCR 語言時會跳過：

```powershell
python -m pytest -m integration -v
```

離線測試通過不代表模型、索引及 API 整合一定可用。資料或模型更新後仍應實際執行 `check_environment.py`、`ingest.py`、`build_index.py`、`retrieve.py`、`chat.py` 與 API 測試。

## 18. 常見問題排除

### 找不到來源或沒有 Chunk

確認路徑、資料夾遞迴參數與副檔名：

```powershell
Test-Path data
python ingest.py data --recursive
```

資料夾輸入沒有 `--recursive` 時會警告並略過。完全空白或解析不到文字的來源不會產生空白 Chunk。

### Ollama 無法連線或模型不存在

```powershell
Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -Method Get
ollama list
python check_environment.py
```

模型名稱必須和 `config.py` 完全一致。

### Chroma collection 不存在或仍是舊資料

```powershell
python build_index.py
```

目前 collection 是 `product_knowledge`。`ingest.py` 只更新 JSONL，不會自動更新 Chroma。

### Embedding 維度錯誤

目前程式強制驗證 2560 維。更換 Embedding 模型時要確認新維度，同步修改 `EMBEDDING_MODEL` 與 `EXPECTED_EMBEDDING_DIMENSION`，再重建索引。舊模型建立的文件向量不能和新模型的問題向量混用。

### 掃描 PDF 或圖片沒有文字

執行：

```powershell
tesseract --version
tesseract --list-langs
python check_environment.py
```

確認 Tesseract、`chi_tra`、`eng` 與 tessdata 路徑。即使 OCR 可用，低解析度、旋轉、模糊或複雜表格仍可能辨識不佳。一般文字 PDF 不需要 OCR。

### 網頁內容太少

目前只解析伺服器直接回傳的靜態 HTML。若內容由 JavaScript 在瀏覽器載入，Loader 不會使用 Playwright、Selenium 或自動爬其他 API；請改用可直接下載的文件或靜態頁面。

### CSV 欄位或分隔符不正確

檢查來源編碼與第一列欄名。程式只自動判斷逗號、分號、Tab 或 `|`；無法判斷時會用逗號並在匯入報告警告。

### DOCX 表格看起來不同

合併儲存格及複雜版面只能盡量保留可讀文字，無法保證視覺結構完全一致。DOCX 內嵌圖片目前不 OCR。

### Port 8000 被占用

```powershell
Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

改用 8001 後，Swagger 與 API URL 也要改為 8001。

### 其他電腦無法連線 API

確認 API 用 `--host 0.0.0.0` 啟動、客戶端使用 RAG 主機的 IPv4，並檢查 Windows 防火牆。不要把無驗證 API 直接暴露到公網。

## 19. 目前限制

- 支援格式限於本 README 表格；不支援 DOC、XLSX、PPTX、RTF 或任意二進位檔。
- 掃描 PDF 與圖片 OCR 需要使用者另行安裝 Tesseract、`chi_tra`、`eng`。
- OCR 品質受影像與版面影響，沒有旋轉校正、版面分析或表格專用 OCR。
- DOCX 內嵌圖片目前不 OCR。
- 網頁只支援明確指定的靜態 HTML，不執行 JavaScript、不爬站、不追蹤連結。
- 沒有 Reranker、Hybrid Search、查詢改寫或校準過的拒答距離門檻。
- 多來源可能屬於不同品牌、型號、日期或版本；模型提示會要求辨別，但仍需人工測試。
- System prompt 與引用驗證不能百分之百消除幻覺。
- API 沒有文件上傳、URL 匯入、API Key、權限控制、限流、TLS、佇列或正式部署設定。
- 沒有前端，也沒有內建 n8n workflow。
- 每次資料更新後必須手動重新匯入並重建索引。

## 20. 建議的完整日常流程

```powershell
.\.venv\Scripts\Activate.ps1
python check_environment.py
python ingest.py data --recursive
python preview_chunks.py --limit 10
python build_index.py
python retrieve.py "你的召回測試問題" --top-k 5
python chat.py "你的完整 RAG 測試問題"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

更換資料後不要只重啟 API；先重新執行 `ingest.py` 和 `build_index.py`，再用人工題集檢查召回、來源位置、回答與拒答。
