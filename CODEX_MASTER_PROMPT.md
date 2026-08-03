我們要在今天現場，從目前開啟的空白資料夾開始，
建立一套「通用產品知識庫 RAG API」。

請依照下面的階段順序完成，但不需要每個階段等待我回覆。
每完成一個階段，就執行測試；發現錯誤要先修復，再繼續下一階段。

不要假裝執行成功。
不要捏造測試結果。
遇到需要我人工提供文件、帳密或外部程式時，清楚告訴我。

==================================================
一、目標與目前環境
==================================================

目標流程：

多格式產品資料
→ 統一文件解析
→ 清理文字
→ 自動切塊
→ Ollama Embedding
→ Chroma 向量索引
→ 問題向量化
→ Top-K 召回
→ 去除重複來源
→ Context 重組
→ qwen3:4b 生成
→ 回傳回答與來源
→ FastAPI 提供給 n8n 呼叫

目前環境：

- Windows
- Python 3.14.4
- Ollama：http://localhost:11434
- Embedding 模型：batiai/qwen3-embedding:4b
- Embedding 維度：2560
- 生成模型：qwen3:4b
- 使用 Chroma 作為本機向量資料庫
- 使用 FastAPI 提供 API

支援來源：

1. 一般文字 PDF
2. 掃描 PDF
3. PNG
4. JPG / JPEG
5. BMP
6. TIFF / TIF
7. WEBP
8. TXT
9. Markdown：.md、.markdown
10. DOCX
11. CSV
12. JSON
13. 公開網頁 URL

限制：

- 不使用 LangChain
- 不使用 LlamaIndex
- 不使用 RAGFlow
- 不建立複雜 Agent
- 不建立登入系統
- 不建立完整前端
- 不自動爬整個網站
- 不追蹤網頁中的其他連結
- 不使用 subprocess 呼叫其他 Python 腳本來完成核心流程
- 所有模組必須共享同一套 RAG 邏輯
- 不得硬編碼「蟹寶王」或任何特定品牌

==================================================
二、建立專案環境
==================================================

建立：

- .venv
- data/
- output/
- storage/
- tests/
- loaders/

建立 requirements.txt，依實際使用需求加入：

- requests
- chromadb
- fastapi[standard]
- pypdf
- pymupdf
- python-docx
- beautifulsoup4
- python-multipart
- pytest
- httpx

TXT、Markdown、CSV、JSON 優先使用 Python 標準函式庫。

建立 .gitignore，至少忽略：

- .venv/
- __pycache__/
- .pytest_cache/
- storage/chroma/
- output/
- *.pyc
- .env

安裝 requirements.txt。

若 Python 3.14 與某套件不相容：
- 保留完整錯誤。
- 優先尋找相容版本。
- 不要自行刪除 Python。
- 不要在未告知我的情況下更換整套技術。

==================================================
三、統一資料模型
==================================================

建立 document_models.py。

建立 DocumentUnit 資料結構，至少包含：

- unit_id
- source
- source_type
- locator_type
- locator
- title
- text
- metadata

欄位意義：

source：
- 檔名或完整網址。

source_type：
- pdf
- image
- txt
- markdown
- docx
- csv
- json
- web

locator_type：
- page
- image
- paragraph
- section
- table
- row
- item
- url

locator 範例：
- "2"
- "image-1"
- "section-退貨規則"
- "row-8"
- "$.products[3]"
- 網頁 URL

title：
- 文件標題或目前章節標題。
- 沒有時使用空字串。

text：
- 實際要切塊和建立索引的內容。

metadata：
- 其他資訊。

要求：

- 不輸出空白文字。
- unit_id 使用穩定 hash。
- hash 至少依據 source、locator、text。
- 相同內容重新匯入時 ID 應保持穩定。
- 寫入 Chroma 的 metadata 不可包含 None、dict 或 list。
- 寫入 Chroma 前只保留 str、int、float、bool。

==================================================
四、多格式 Loader
==================================================

建立：

loaders/
├─ __init__.py
├─ base.py
├─ pdf_loader.py
├─ image_loader.py
├─ text_loader.py
├─ docx_loader.py
├─ csv_loader.py
├─ json_loader.py
└─ web_loader.py

所有 Loader 都回傳：

list[DocumentUnit]

Loader 不可呼叫 Embedding、Chroma 或生成模型。

------------------------------
4.1 TXT
------------------------------

支援：

- .txt

編碼依序嘗試：

1. utf-8-sig
2. utf-8
3. cp950
4. big5

需求：

- 依段落建立 DocumentUnit。
- 過短且連續的段落可以合理合併。
- 保留原文。
- 不使用 LLM 改寫。
- 空白段落忽略。

------------------------------
4.2 Markdown
------------------------------

支援：

- .md
- .markdown

需求：

- 使用 #、##、### 等標題區分章節。
- 標題保存到 title。
- 每個章節建立 DocumentUnit。
- 保留清單。
- 保留表格。
- 保留程式碼區塊。
- 標題要盡量和其內文留在一起。

------------------------------
4.3 DOCX
------------------------------

使用 python-docx。

需求：

- 讀取標題、段落和表格。
- 保持段落與表格的原始順序。
- 優先使用 Document.iter_inner_content()。
- Heading 1、Heading 2 等作為章節 title。
- 空白段落忽略。
- 若表格第一列可作為欄位名稱，將每列轉為：

  商品名稱: XXX
  價格: XXX
  保存期限: XXX

- 不規則表格仍要保留可讀文字並顯示警告。
- DOCX 內嵌圖片本階段不執行 OCR。
- README 必須明確說明此限制。

------------------------------
4.4 CSV
------------------------------

優先使用 Python csv 模組。

需求：

- 第一列作為欄位名稱。
- 每一筆資料列建立一個 DocumentUnit。
- locator_type = "row"。
- locator 使用真實 CSV 行號。
- 每列轉換為：

  商品編號: A001
  商品名稱: XXX
  價格: XXX
  保存期限: XXX

- 空白欄位可省略。
- 空白資料列忽略。
- 支援 utf-8-sig、utf-8、cp950、big5。
- 欄位名稱缺失或重複時建立安全替代名稱。
- 分隔符無法判斷時使用逗號並提出警告。

------------------------------
4.5 JSON
------------------------------

使用 Python json 模組。

支援：

- 根節點為 list：每個元素一個 DocumentUnit。
- 根節點為單一產品 dict：整個物件一個 DocumentUnit。
- top-level key 包含產品陣列：每個元素一個 DocumentUnit。

將巢狀欄位攤平成：

product.name: XXX
product.price: 120
product.allergens[0]: 牛奶
product.allergens[1]: 蛋

需求：

- 保存 JSON path。
- locator_type = "item"。
- locator 例如 $.products[2]。
- ensure_ascii=False。
- 不要把巨大 JSON 全部變成單一超長文字。

------------------------------
4.6 公開網頁
------------------------------

使用 requests 與 BeautifulSoup。

命令列範例：

python ingest.py --url "https://example.com/product"

需求：

- 只讀取使用者明確輸入的 URL。
- 不遞迴爬站。
- 不自動追蹤其他頁面。
- 設定 User-Agent。
- 設定 connect timeout 和 read timeout。
- 使用 raise_for_status()。
- 最大回應內容 5 MB。
- 只接受 HTML content-type。
- 移除 script、style、noscript、svg、form、nav、footer、header。
- 優先解析 main。
- 找不到 main 時解析 article。
- 最後才使用 body。
- 解析 title、h1-h6、p、li、table。
- 依章節建立 DocumentUnit。
- source 保存完整 URL。
- 網頁若依賴 JavaScript 且抓不到主要內容，清楚提示目前只支援靜態 HTML。
- 不加入 Playwright 或 Selenium。
- 網頁匯入只允許命令列操作，不建立無限制公開 URL 匯入 API。

------------------------------
4.7 一般 PDF
------------------------------

優先使用 pypdf 逐頁抽取文字。

需求：

- 保留頁碼。
- source_type = "pdf"。
- locator_type = "page"。
- 每一頁建立 DocumentUnit。
- 統計：
  - 總頁數
  - 有效頁數
  - 空白頁數
  - 總字數
- 一般文字 PDF 不要強制 OCR。
- 每頁重複頁首和頁尾可嘗試偵測，但不得誤刪正文。
- 無法可靠偵測時保留並提出警告。

------------------------------
4.8 掃描 PDF
------------------------------

掃描 PDF 策略：

1. 先使用一般 PDF 文字抽取。
2. 若某頁有效文字少於 50 字，才對該頁 OCR。
3. 不可同時把原文字和 OCR 結果重複加入。
4. 保留頁碼和 OCR metadata。

設定：

OCR_ENABLED = True
OCR_LANGUAGES = "chi_tra+eng"
OCR_DPI = 300
OCR_MIN_TEXT_CHARS = 50
TESSERACT_COMMAND = ""
TESSDATA_PREFIX = ""

使用 PyMuPDF 和 Tesseract。

OCR 前檢查：

- tesseract --version
- tesseract --list-langs
- 是否存在 chi_tra
- 是否存在 eng

如果 Tesseract 不存在：

- 一般 PDF 仍可正常處理。
- 掃描頁顯示清楚警告。
- 不可讓整個匯入流程崩潰。
- 報告要列出 OCR 失敗頁面。

------------------------------
4.9 圖片 OCR
------------------------------

支援：

- png
- jpg
- jpeg
- bmp
- tif
- tiff
- webp

需求：

- 使用 PyMuPDF 和 Tesseract OCR。
- 每張圖片至少一個 DocumentUnit。
- 多頁 TIFF 保留頁序。
- OCR 沒有文字時不產生空白 Chunk。
- 保存檔名、圖片序號、OCR 語言。
- 不把圖片直接傳給 qwen3:4b。
- 暫存檔完成後安全刪除。

==================================================
五、統一匯入入口
==================================================

建立 ingest.py。

支援：

python ingest.py data/manual.pdf

python ingest.py data/manual.docx

python ingest.py data/products.csv

python ingest.py data/products.json

python ingest.py data/faq.md

python ingest.py data/label.jpg

python ingest.py data --recursive

python ingest.py data/manual.pdf data/faq.md data/products.csv

python ingest.py data --recursive --url "https://example.com/product"

需求：

- 自動依副檔名選 Loader。
- --url 可重複使用。
- 目錄可用 --recursive。
- 不支援格式只警告，不讓整個流程失敗。
- 預設清除舊的匯入輸出後重建。
- 支援 --append。
- --append 時要避免重複來源和重複 Chunk。
- 預設不 append，防止舊資料污染新知識庫。

輸出：

- output/extracted_units.jsonl
- output/chunks.jsonl
- output/ingestion_report.json
- output/ingestion_report.txt

全部使用 UTF-8 和 ensure_ascii=False。

報告至少包含：

- 每個來源是否成功
- 每個來源產生多少 DocumentUnit
- 每個來源產生多少 Chunk
- 無法處理的檔案
- OCR 使用頁面
- OCR 失敗頁面
- 空白內容
- 總字數
- 總 Chunk 數

==================================================
六、統一切塊
==================================================

建立 chunker.py。

預設：

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120

切割優先順序：

1. 兩個換行
2. 單一換行
3. 中文句號、問號、驚嘆號、分號
4. 中文逗號
5. 英文標點
6. 空格
7. 最後才硬切

需求：

- 防止無限迴圈。
- 不輸出空白 Chunk。
- overlap 不產生完全相同 Chunk。
- 使用穩定 hash 建立 chunk_id。
- 多檔案的 chunk_id 不可衝突。
- Chunk 保存：

  chunk_id
  unit_id
  source
  source_type
  locator_type
  locator
  title
  char_count
  text
  metadata

格式策略：

- PDF 不跨頁合併，以保留精確頁碼。
- CSV 每列通常保持一個 Chunk。
- JSON 小型物件通常保持一個 Chunk。
- Markdown 標題和內容盡量留在一起。
- DOCX 章節內容盡量留在一起。
- 網頁不同章節不要無條件混合。
- FAQ 若可明確辨識 Q/A，優先一組問答一個 Chunk。
- 表格列不要從中間隨意切斷。

建立 preview_chunks.py：

python preview_chunks.py --limit 10

顯示：

- chunk_id
- source
- source_type
- locator
- title
- char_count
- 完整文字

==================================================
七、Embedding 與 Chroma
==================================================

建立 config.py，集中設定：

OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "batiai/qwen3-embedding:4b"
EXPECTED_EMBEDDING_DIMENSION = 2560
CHAT_MODEL = "qwen3:4b"
CHROMA_PATH = "storage/chroma"
COLLECTION_NAME = "product_knowledge"
DEFAULT_TOP_K = 3
CANDIDATE_TOP_K = 6
EMBEDDING_BATCH_SIZE = 8
CHAT_TEMPERATURE = 0.1
OLLAMA_TIMEOUT = 180
SHOW_RETRIEVED_CONTEXT = False

建立 embedding_client.py。

呼叫：

POST http://localhost:11434/api/embed

支援：

- embed_texts(texts)
- embed_query(question)

檢查：

- Ollama 是否可連線
- HTTP 狀態碼
- embeddings 是否存在
- 輸入數量和輸出向量數量相同
- 向量維度為 2560
- 空字串拒絕
- timeout
- 清楚繁體中文錯誤訊息

建立 build_index.py。

功能：

- 讀取 output/chunks.jsonl。
- 分批產生 Embedding。
- 使用 Chroma PersistentClient。
- collection 使用 cosine distance。
- 預設只重建 product_knowledge collection。
- 不刪除其他 collection。
- 寫入：
  - ids
  - embeddings
  - documents
  - metadata
- metadata 不可包含 None、dict、list。
- 完成後確認 collection.count() 與有效 Chunk 數量一致。

輸出：

- output/index_report.txt

包含：

- Embedding 模型
- 向量維度
- Collection
- Chroma 路徑
- Chunk 數量
- 建立時間

==================================================
八、召回與 Context 重組
==================================================

建立 retriever.py。

功能：

- 將問題 Embedding。
- 從 Chroma 召回。
- 預設取候選 6 筆。
- 去除完全相同 Chunk。
- 去除高度重複、內容幾乎相同的來源。
- 最終取 Top 3。
- 保留 cosine distance。
- 不把 distance 轉成百分比。

建立 retrieve.py：

python retrieve.py

或：

python retrieve.py "產品保存期限多久？" --top-k 3

顯示：

- 排名
- distance
- source
- source_type
- locator
- title
- chunk_id
- 完整內容

建立 context_builder.py。

將結果整理成：

[來源1]
文件：manual.pdf
類型：pdf
位置：第 2 頁
章節：保存方式
Chunk：xxx
距離：0.xxxx
內容：
完整文件內容

不同來源位置顯示：

- PDF：第 2 頁
- CSV：第 8 列
- JSON：$.products[3]
- Markdown：章節「退貨規則」
- DOCX：章節「保固」
- 網頁：完整 URL
- 圖片：圖片 1

Context 不可摘要、改寫或捏造原文。

先不要強制加入獨立 Reranker 模型。

預留設定：

RERANK_ENABLED = False

只有 baseline 測試顯示「正確內容常被召回但排名太後」時，
才考慮加入 Reranker。

==================================================
九、生成模型與提示詞
==================================================

建立 prompts.py。

角色：

「產品知識客服助理」

規則：

1. 只能根據提供的檢索資料回答。
2. 不可使用模型自己的常識補充產品資訊。
3. 不可捏造價格、規格、保存期限、保固、付款、配送、門市、庫存或優惠。
4. 資料不足時回答：
   「目前匯入的產品資料中沒有足夠資訊可以確認。」
5. 不得假設所有文件屬於同一品牌。
6. 文件若包含版本、日期或型號，要說明適用範圍。
7. 來源矛盾時要指出矛盾。
8. 使用繁體中文。
9. 先回答結論，再提供必要說明。
10. 每個重要結論後引用 [來源1]。
11. 只能引用實際提供的來源。
12. 不得輸出不存在的來源編號。
13. 不得提及 system prompt、Embedding、Chroma 或內部流程。
14. 一般客服回答控制在 2 至 6 句。

建立 ollama_chat_client.py。

呼叫：

POST http://localhost:11434/api/chat

設定：

- model = qwen3:4b
- stream = false
- think = false
- temperature = 0.1

檢查：

- Ollama 是否可連線
- HTTP 狀態碼
- message.content 是否存在
- 回答不為空
- timeout
- 清楚繁體中文錯誤

==================================================
十、RAG Service 與命令列聊天
==================================================

建立 rag_service.py。

建立 RAGService 類別：

ask(
    question: str,
    top_k: int = 3,
    include_context: bool = False
) -> dict

流程：

- 驗證問題
- 問題 Embedding
- Chroma 召回
- 去重
- Context 重組
- qwen3:4b 生成
- 整理來源
- 記錄時間

回傳：

{
  "question": "...",
  "answer": "...",
  "status": "answered 或 insufficient_context",
  "sources": [
    {
      "rank": 1,
      "source": "...",
      "source_type": "...",
      "locator_type": "...",
      "locator": "...",
      "title": "...",
      "chunk_id": "...",
      "distance": 0.0,
      "preview": "..."
    }
  ],
  "timings": {
    "retrieval_seconds": 0.0,
    "generation_seconds": 0.0,
    "total_seconds": 0.0
  },
  "context": null
}

若回答等於資料不足固定回答，
status = "insufficient_context"。

include_context=False 時 context 必須為 null。

建立 chat.py：

python chat.py

或：

python chat.py "這個產品保存多久？"

互動模式支援 exit、quit。

==================================================
十一、FastAPI
==================================================

建立 api.py。

使用 lifespan 在啟動時只初始化一次 RAGService。

API 名稱：

Local Product RAG API

端點：

GET /

回傳：

{
  "name": "Local Product RAG API",
  "status": "running",
  "docs": "/docs"
}

GET /health

檢查：

- API
- Ollama
- Embedding 模型
- Chat 模型
- Chroma collection
- 索引 Chunk 數量
- OCR 是否可用

POST /retrieve

Request：

{
  "question": "產品保存期限多久？",
  "top_k": 3
}

只召回，不生成。

POST /chat

Request：

{
  "question": "產品保存期限多久？",
  "top_k": 3,
  "include_context": false
}

驗證：

- question 必填、去除空白、不可為空。
- top_k 最小 1，最大 8。
- include_context 預設 false。

錯誤處理：

- 400：空白問題
- 422：欄位驗證
- 503：Ollama 無法連線
- 503：索引不存在或為空
- 504：模型逾時
- 500：未預期錯誤

不要將 Python stack trace 回傳給 API 使用者。
終端保留錯誤紀錄。

目前不要開放：

allow_origins=["*"]

目前不要提供公開 URL 匯入 endpoint。

==================================================
十二、環境檢查工具
==================================================

建立 check_environment.py。

執行：

python check_environment.py

顯示：

- Python 版本
- Ollama 是否可用
- Embedding 模型是否存在
- Chat 模型是否存在
- Embedding 維度
- Tesseract 是否存在
- Tesseract 版本
- chi_tra 是否存在
- eng 是否存在
- Chroma collection 狀態
- 已索引 Chunk 數
- 支援格式清單

缺少 OCR 時，不影響其他格式顯示成功。

==================================================
十三、測試
==================================================

使用 pytest 和 tmp_path。

至少建立測試：

- TXT UTF-8、CP950
- Markdown 標題、清單、表格
- DOCX 標題、段落、表格
- CSV 每列一筆、UTF-8-SIG、CP950、空欄位
- JSON root list、root dict、巢狀欄位、JSON path
- Web mock request、移除 script/style/nav、擷取 main
- 一般 PDF
- OCR mock
- 空 Chunk
- overlap 不造成無限迴圈
- 多來源 chunk_id 不重複
- Chroma metadata 不包含 None、dict、list
- Context 來源從 1 開始
- 完全重複 Chunk 不重複加入
- Prompt 包含拒答和禁止捏造規則
- FastAPI GET /
- FastAPI GET /health
- POST /retrieve
- POST /chat
- 空白問題
- top_k 範圍
- insufficient_context
- include_context=False 時 context 為 null

自動測試不要每次真的呼叫 Ollama。
使用 mock 測試 API 和模型 client。

另做一次本機 integration test，實際呼叫 Ollama。

==================================================
十四、README
==================================================

建立完整繁體中文 README.md。

必須包含：

1. 專案介紹。
2. 完整 RAG 流程。
3. 專案目錄。
4. 支援格式表格。
5. 每種格式如何轉成 DocumentUnit。
6. 環境需求。
7. 建立 .venv。
8. 安裝 requirements。
9. 安裝 Ollama 模型。
10. Tesseract、chi_tra、eng 的需求。
11. 從全新文件開始的完整操作：

    將文件放進 data/

    python ingest.py data --recursive

    python preview_chunks.py --limit 10

    python build_index.py

    python retrieve.py

    python chat.py

    python -m uvicorn api:app --host 127.0.0.1 --port 8000

12. 多檔案同時建立知識庫。
13. 網頁 URL 匯入。
14. 每次更換資料後都要重新 ingest 和 build_index。
15. /health、/retrieve、/chat 說明。
16. Swagger：http://127.0.0.1:8000/docs
17. PowerShell Invoke-RestMethod 範例。
18. n8n HTTP Request 設定。
19. 同電腦使用 127.0.0.1。
20. 不同電腦使用 0.0.0.0 啟動並提供區網 IPv4。
21. n8n Docker 使用 host.docker.internal。
22. chunk_size、overlap 和切割順序。
23. 為何重疊內容不一定是錯誤。
24. OCR 限制。
25. DOCX 圖片限制。
26. 網頁只支援靜態 HTML。
27. 常見錯誤排除。
28. 測試指令。
29. 目前限制。
30. 正式公開部署前要加入 API Key、限流和安全設定。

不得寫入程式不存在的功能。

==================================================
十五、實際執行與驗收
==================================================

完成後依序實際執行：

1. python check_environment.py
2. python -m pytest
3. python ingest.py data --recursive
4. python preview_chunks.py --limit 10
5. python build_index.py
6. python retrieve.py "產品的主要規格是什麼？" --top-k 3
7. python chat.py "產品的主要規格是什麼？"
8. 啟動 FastAPI
9. 測試 GET /health
10. 測試 POST /retrieve
11. 測試 POST /chat
12. 測試一題資料庫不存在的問題

沒有資料文件時：

- 不要製造假的資料處理結果。
- 告訴我把文件放到 data/。
- 其餘不依賴真實文件的測試仍要執行。

驗收標準：

- 所有 Loader 共用同一套 DocumentUnit。
- 所有格式共用同一套 Chunk、Embedding、Chroma、召回和生成流程。
- PDF 頁碼正常。
- CSV 列號正常。
- JSON path 正常。
- Markdown / DOCX 章節名稱正常。
- 網頁保留 URL。
- OCR 不可用時其他格式仍可運行。
- 有答案時引用正確來源。
- 無答案時不捏造。
- API 可由 n8n 呼叫。
- README 指令可執行。

==================================================
十六、完成後回報
==================================================

最後回報：

1. 新增和修改哪些檔案。
2. 每種格式是否完成。
3. 安裝哪些套件。
4. pytest 通過幾項。
5. Ollama 是否正常。
6. OCR 是否正常。
7. chi_tra 與 eng 是否存在。
8. 每個來源產生多少 DocumentUnit。
9. 每個來源產生多少 Chunk。
10. Chroma 寫入多少 Chunk。
11. 純召回結果。
12. 完整 RAG 回答。
13. 無答案問題是否拒答。
14. FastAPI 是否啟動。
15. /docs 是否可開啟。
16. README 是否完成。
17. 尚有哪些限制。

完成後停止。
不要自行建立 n8n workflow。