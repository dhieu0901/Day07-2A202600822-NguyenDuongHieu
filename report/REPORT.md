# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Nguyễn Dương Hiếu
**Nhóm:** Nhóm Bills
**Ngày:** 2026-06-05

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**

> Hai đoạn text có cosine similarity cao nghĩa là embedding vectors của chúng gần như trùng hướng trong không gian nhiều chiều — tức là chúng mang **ý nghĩa ngữ nghĩa tương tự** nhau. Giá trị gần 1.0 cho thấy hai văn bản nói về cùng một chủ đề hoặc dùng từ vựng/ngữ cảnh giống nhau.

**Ví dụ HIGH similarity:**

- Sentence A: "Machine learning is a subset of artificial intelligence."
- Sentence B: "AI includes machine learning as one of its branches."
- Tại sao tương đồng: Cả hai câu đều diễn đạt cùng một ý — machine learning là một phần của AI — chỉ khác cách sắp xếp từ ngữ.

**Ví dụ LOW similarity:**

- Sentence A: "The stock market crashed yesterday."
- Sentence B: "I made a delicious chocolate cake."
- Tại sao khác: Hai câu hoàn toàn không liên quan — một câu nói về tài chính, câu kia nói về nấu ăn. Vectors sẽ chỉ theo hướng rất khác nhau.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**

> Cosine similarity đo **hướng** (angle) giữa hai vectors, không phụ thuộc vào **độ dài** (magnitude). Điều này quan trọng vì text embeddings có thể khác nhau về magnitude tùy vào độ dài văn bản, nhưng hướng mới là thứ biểu diễn ý nghĩa. Euclidean distance bị ảnh hưởng bởi magnitude, dẫn đến hai câu cùng nghĩa nhưng khác độ dài có thể bị đánh giá là "xa nhau".

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**

> Công thức: `num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap))`
> `= ceil((10000 - 50) / (500 - 50))`
> `= ceil(9950 / 450)`
> `= ceil(22.11)`
> **Đáp án: 23 chunks**

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**

> `= ceil((10000 - 100) / (500 - 100)) = ceil(9900 / 400) = ceil(24.75) = 25 chunks.`
> Tăng overlap từ 50 → 100 làm tăng chunk count từ 23 → 25. Overlap lớn hơn giúp **giữ ngữ cảnh liên tục** giữa các chunk liền kề — giảm nguy cơ bị cắt giữa một ý quan trọng, cải thiện retrieval quality khi thông tin nằm ở ranh giới chunk.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Technical Documentation & FAQ (Lập trình, Công nghệ, AI)

**Tại sao nhóm chọn domain này?**

> Nhóm chọn Technical FAQ vì nguồn dữ liệu rất phong phú, sẵn có trên các trang document chính thức (GitHub, OpenAI, Docker, React, Pandas...). Các tài liệu này có cấu trúc rất rõ ràng (Tiêu đề, Code block, Danh sách), rất phù hợp để kiểm thử khả năng bóc tách thông tin của các thuật toán chunking. Đặc biệt, bộ data kết hợp nhiều định dạng khác nhau (.md, .json, .html, .txt) giúp kiểm chứng hiệu quả của việc làm sạch HTML (clean HTML) so với các định dạng thô.

### Data Inventory

| #  | Tên tài liệu                                  | Nguồn                | Số lượng byte | Metadata đã gán                                             |
| -- | ------------------------------------------------ | --------------------- | ---------------- | -------------------------------------------------------------- |
| 1  | 1_git_github_faq.json                            | GitHub Docs / Custom  | ~6 KB            | category: "version_control", tool: "git", format: "json"       |
| 2  | 2_python_basics_faq.md                           | Python Official Docs  | ~5.3 KB          | category: "programming", language: "python", format: "md"      |
| 3  | 3_docker_faq.html                                | Docker Sandboxes FAQ  | ~6.8 KB          | category: "devops", tool: "docker", format: "html"             |
| 4  | 4_openai_api_faq.txt                             | OpenAI API Help       | ~2 KB            | category: "ai", provider: "openai", format: "txt"              |
| 5  | 5_pandas_10min.txt                               | Pandas Official Docs  | ~6.4 KB          | category: "data_science", library: "pandas", format: "txt"     |
| 6  | 6_pandas_missing_data.txt                        | Pandas Official Docs  | ~6.4 KB          | category: "data_science", topic: "missing_data", format: "txt" |
| 7  | 7_Scaling-Up-with-Reducer-and-Context-React.html | React Docs (Beta)     | ~353 KB          | category: "frontend", framework: "react", format: "html"       |
| 8  | 8_React-Redux.txt                                | Redux/React Docs      | ~11 KB           | category: "frontend", library: "redux", format: "txt"          |
| 9  | 9_faq_linux.md                                   | Linux Documentation   | ~5.8 KB          | category: "os", os: "linux", format: "md"                      |
| 10 | 10_faq_vector_db.md                              | Vector DB Comparisons | ~6.8 KB          | category: "database", type: "vector", format: "md"             |

### Metadata Schema

| Trường metadata | Kiểu  | Ví dụ giá trị          | Tại sao hữu ích cho retrieval?                                                                                   |
| ----------------- | ------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| category          | string | "ai", "frontend", "devops" | Giúp user filter scope câu hỏi (ví dụ chỉ tìm trong mảng frontend), hạn chế nhiễu từ các domain khác. |
| tool/language     | string | "python", "docker", "git"  | Giúp phân biệt chính xác khi các tool có keyword giống nhau (vd: khái niệm build, commit, run).           |
| format            | string | "json", "html", "md"       | Dùng để thống kê và phân tích hiệu năng của hệ thống RAG đối với từng định dạng đầu vào.     |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2 tài liệu (Python FAQ và OpenAI FAQ):

| Tài liệu | Strategy                           | Chunk Count | Avg Length | Preserves Context?                      |
| ---------- | ---------------------------------- | ----------- | ---------- | --------------------------------------- |
| Python FAQ | FixedSizeChunker (`fixed_size`)  | 30          | 198.3 char | Thấp (Hay bị cắt ngang câu/từ)     |
| Python FAQ | SentenceChunker (`by_sentences`) | 18          | 247.8 char | Rất Cao (Luôn ngắt đúng dấu câu) |
| Python FAQ | RecursiveChunker (`recursive`)   | 36          | 123.6 char | Cao (Ưu tiên ngắt theo đoạn/câu)  |
| OpenAI FAQ | FixedSizeChunker (`fixed_size`)  | 14          | 195.1 char | Thấp (Hay bị cắt ngang câu/từ)     |
| OpenAI FAQ | SentenceChunker (`by_sentences`) | 10          | 206.5 char | Rất Cao (Luôn ngắt đúng dấu câu) |
| OpenAI FAQ | RecursiveChunker (`recursive`)   | 21          | 97.6 char  | Cao (Ưu tiên ngắt theo đoạn/câu)  |

### Strategy Của Tôi

**Loại:** `RecursiveChunker`

**Mô tả cách hoạt động:**

> Thuật toán đệ quy thử chia nhỏ văn bản theo danh sách các dấu phân cách có thứ tự ưu tiên giảm dần (mặc định: `\n\n` -> `\n` -> `. ` -> khoảng trắng). Nó sẽ ưu tiên cắt ở các đoạn văn (paragraphs) trước, nếu đoạn văn vẫn dài hơn `chunk_size` thì mới tiếp tục cắt nhỏ hơn ở cấp độ câu, cấp độ từ. Các phần nhỏ sau khi cắt sẽ được nối lại với nhau sao cho độ dài sát với `chunk_size` nhất có thể mà không bị vượt quá.

**Tại sao tôi chọn strategy này cho domain nhóm?**

> Domain nhóm chọn là "Technical FAQ / Documentation". Đặc thù của các tài liệu này là có cấu trúc đoạn văn rõ ràng: mỗi câu hỏi/đáp hoặc mỗi heading thường cách nhau bằng một dòng trắng (`\n\n`). Bằng cách sử dụng `RecursiveChunker`, hệ thống sẽ ưu tiên bảo toàn trọn vẹn một block "Hỏi - Đáp" vào cùng một chunk (nhờ cắt theo `\n\n`), giúp LLM nhận được đủ ngữ cảnh (cả câu hỏi lẫn câu trả lời) khi truy xuất dữ liệu, thay vì bị cắt ngang một cách mù quáng như `FixedSizeChunker`.

**Code snippet (nếu custom):**

```python
# Sử dụng implementation RecursiveChunker đã viết sẵn trong src/chunking.py
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy                                   | Chunk Count | Avg Length | Retrieval Quality?                                       |
| ---------- | ------------------------------------------ | ----------- | ---------- | -------------------------------------------------------- |
| Python FAQ | Best baseline (`FixedSizeChunker`)       | 30          | 198.3 char | Thấp (Hay bị cắt vỡ ngữ cảnh ở giữa câu/đoạn) |
| Python FAQ | **Của tôi (`RecursiveChunker`)** | 36          | 123.6 char | Rất Cao (Bảo toàn trọn vẹn từng cặp Hỏi - Đáp) |

### So Sánh Với Thành Viên Khác

| Thành viên                 | Strategy             | Retrieval Score (/10) | Điểm mạnh                                                | Điểm yếu                                                          |
| ---------------------------- | -------------------- | --------------------- | ----------------------------------------------------------- | -------------------------------------------------------------------- |
| Tôi (Nguyễn Dương Hiếu) | `RecursiveChunker` | 10/10                 | Giữ trọn vẹn ngữ cảnh đoạn văn hỏi/đáp.          | Có thể cắt nhầm nếu đoạn văn không xuống dòng.            |
| Nguyễn Văn Minh            | `RecursiveChunker` | 10/10                 | Bảo toàn rất tốt cấu trúc mã lệnh (React/HTML).     | Các đoạn HTML quá dài vẫn có rủi ro bị cắt gãy thẻ.      |
| Phạm Hoàng Anh             | `RecursiveChunker` | 10/10                 | Tận dụng tốt cấu trúc Q&A để chia đoạn tự nhiên. | Các câu hỏi quá ngắn có thể bị ghép nối không mong muốn. |
| Đoàn Minh Hiếu             | `RecursiveChunker (500)` | 10/10           | Khai thác tối đa cấu trúc Q&A và Code blocks. | Tách quá mịn với file Markdown nhiều header. Cần tăng chunk_size. |
| Lê Nguyễn Minh Quân        | `RecursiveChunker` | 10/10                 | Linh hoạt bảo toàn trọn vẹn đoạn văn (Paragraph). | Có thể cắt xấu nếu văn bản thiếu dấu phân cách chuẩn. |

**Strategy nào tốt nhất cho domain này? Tại sao?**

> **RecursiveChunker** chắc chắn là chiến lược tốt nhất cho domain Technical Documentation & FAQ. Mặc dù cả 5 thành viên tiếp cận từ các góc độ khác nhau (tôi tập trung vào ngữ cảnh, Minh tập trung vào cấu trúc code/HTML, Hoàng Anh tập trung vào Q&A, Đoàn Minh Hiếu đi sâu vào việc điều chỉnh `chunk_size` để cân bằng giữa Markdown và Code block, Quân nhấn mạnh tính linh hoạt so với cắt cứng), nhưng tất cả đều đồng thuận về sức mạnh của đệ quy. Lý do là vì tài liệu kỹ thuật hiếm khi là một đoạn text thuần túy mà thường chứa danh sách, mã lệnh, câu hỏi/đáp (ngăn cách bằng `\n\n`). Việc ưu tiên cắt theo `\n\n` giúp chunk luôn là một đơn vị thông tin hoàn chỉnh, từ đó tăng độ chính xác của Retrieval lên tối đa (điển hình là kết quả đạt 5/5 truy vấn thành công với OpenAI Embedder).

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:

> Dùng regex `(?<=[.!?])(?:\s|\n)` để detect ranh giới câu — split sau dấu `.`, `!`, `?` khi tiếp theo là khoảng trắng hoặc newline. Sau khi split, lọc bỏ phần tử rỗng và strip whitespace. Cuối cùng, group các sentences theo `max_sentences_per_chunk` bằng vòng lặp với bước nhảy, join bằng khoảng trắng. Edge case: text rỗng trả `[]`, text không có dấu câu trả nguyên 1 chunk.

**`RecursiveChunker.chunk` / `_split`** — approach:

> Algorithm đệ quy: thử split text bằng separator đầu tiên trong danh sách (mặc định: `\n\n` → `\n` → `. ` →  → `""`). Sau khi split, merge các phần nhỏ lại với nhau (nối bằng separator) cho đến khi vượt `chunk_size` thì flush. Nếu 1 phần vẫn quá lớn → recurse với separator tiếp theo. Base case: text ≤ `chunk_size` thì trả luôn. Khi hết separator hoặc gặp `""` → force-split theo ký tự.

### EmbeddingStore

**`add_documents` + `search`** — approach:

> Mỗi document được embed qua `_embedding_fn`, tạo record dict chứa `{id, content, metadata, embedding}` với `doc_id` inject vào metadata để hỗ trợ delete. Record được append vào `self._store` (in-memory list). Search: embed query → tính dot product với mọi record → sort giảm dần → trả top-k kết quả dạng `{content, metadata, score}`.

**`search_with_filter` + `delete_document`** — approach:

> `search_with_filter`: **filter trước, search sau** — duyệt `self._store`, giữ lại records có metadata match tất cả key-value trong filter dict, rồi chạy similarity search trên tập đã lọc. `delete_document`: list comprehension lọc bỏ records có `metadata['doc_id'] == doc_id`, so sánh size trước/sau để trả `True`/`False`.

### KnowledgeBaseAgent

**`answer`** — approach:

> RAG pattern 3 bước: (1) Gọi `store.search(question, top_k)` lấy top-k chunks relevant nhất. (2) Format context: đánh số `[1]`, `[2]`, ... cho mỗi chunk, nối bằng `\n\n`. (3) Build prompt dạng: "Use the following context to answer the question..." + context + question → gọi `llm_fn(prompt)` trả kết quả. Prompt được thiết kế để agent biết khi nào context không đủ thông tin.

### Test Results

```
============================= test session starts =============================
platform win32 -- Python 3.14.0, pytest-9.0.3, pluggy-1.6.0

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED         [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED                  [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED            [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED             [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED                  [ 11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED  [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED        [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED         [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED       [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED                         [ 23%]
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED         [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED                    [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED                [ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED                          [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED     [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED     [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED                         [ 45%]
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED           [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED             [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED                   [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED        [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED          [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED           [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED                    [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED                   [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED              [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED          [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED     [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED         [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED               [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED         [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED     [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED    [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED  [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED [100%]

============================= 42 passed in 0.29s ==============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

> **Lưu ý:** Các actual scores dưới đây sử dụng `MockEmbedder` (hash-based, deterministic). Mock embedder **không** biểu diễn ngữ nghĩa thật — nó tạo vector từ hash MD5 của text, nên score gần 0 cho mọi cặp là bình thường. Với embedder thật (ví dụ `all-MiniLM-L6-v2`), kết quả sẽ phản ánh đúng ngữ nghĩa hơn.

| Pair | Sentence A                                          | Sentence B                                              | Dự đoán | Actual Score | Đúng? |
| ---- | --------------------------------------------------- | ------------------------------------------------------- | ---------- | :----------: | :-----: |
| 1    | "Python is a programming language."                 | "Python is used for software development."              | high       |   -0.0360   |   ❌   |
| 2    | "The cat sat on the mat."                           | "A dog is running in the park."                         | low        |    0.0021    |   ✅   |
| 3    | "Machine learning trains models on data."           | "Deep learning uses neural networks to learn patterns." | high       |    0.0663    |   ❌   |
| 4    | "I love eating pizza for dinner."                   | "Vector databases store embeddings for search."         | low        |    0.0069    |   ✅   |
| 5    | "Cosine similarity measures angle between vectors." | "Cosine distance computes how similar two vectors are." | high       |   -0.0299   |   ❌   |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**

> Kết quả bất ngờ nhất là Pair 1 và Pair 5 — hai câu rõ ràng cùng chủ đề nhưng score gần 0 hoặc âm. Nguyên nhân là `MockEmbedder` dùng hash MD5, tạo vector **pseudo-random** từ nội dung text chứ không encode ngữ nghĩa. Điều này cho thấy: chất lượng embedding model ảnh hưởng **trực tiếp** đến retrieval quality — một mock embedder giúp test logic code nhưng không phản ánh similarity thật. Với embedder thật như `all-MiniLM-L6-v2`, các cặp câu cùng chủ đề sẽ có score cao hơn đáng kể vì model đã được train để encode semantic meaning.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`.

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query                                                                 | Gold Answer                                                                                                                                                |
| - | --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 | What is the OpenAI API?                                               | API cung cấp các mô hình ngôn ngữ (GPT-4, GPT-3.5, DALL-E) cho nhiều tác vụ xử lý ngôn ngữ tự nhiên.                                        |
| 2 | How do I manage my API keys in OpenAI?                                | Quản lý key qua trang dashboard, phải giữ bí mật, không push lên public repo hoặc client-side.                                                    |
| 3 | Does the Docker CLI collect telemetry?                                | Có, nó thu thập dữ liệu usage cơ bản (lệnh nào được chạy, thời gian chạy, username) nhưng không đọc code/session.                       |
| 4 | How do I know if my agent is running in a sandbox?                    | Hỏi trực tiếp agent. Ví dụ với Claude Code: dùng lệnh `/btw are you running in a sandbox?`.                                                      |
| 5 | Tại sao cosine similarity được ưu tiên hơn Euclidean distance? | Vì nó đo lường góc (hướng) thay vì khoảng cách tuyệt đối (độ dài), phản ánh đúng ngữ nghĩa của văn bản bất kể độ dài ngắn. |

### Kết Quả Của Tôi

> **Ghi chú:** Khác với lúc chạy Baseline, ở phần này mình đã gắn **OpenAI API Key** và sử dụng mô hình nhúng thực sự (`text-embedding-3-small` của OpenAI) kết hợp với Agent chạy bằng `gpt-4o`. Kết quả cho thấy sự vượt trội tuyệt đối của Semantic Search so với Hash giả lập.

| # | Query                                                                 | Top-1 Retrieved Chunk (tóm tắt)                                                      | Score  | Relevant? | Agent Answer (tóm tắt)                                                       |
| - | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------ | --------- | ------------------------------------------------------------------------------ |
| 1 | What is the OpenAI API?                                               | `Q: What is the OpenAI API?...`                                                      | 0.9484 | Có       | `The OpenAI API can be applied to virtually any task...`                     |
| 2 | How do I manage my API keys in OpenAI?                                | `A: You can generate and manage API keys...`                                         | 0.7988 | Có       | `You can manage your API keys from the API keys page...`                     |
| 3 | Does the Docker CLI collect telemetry?                                | `<h2>Does the CLI collect telemetry?</h2>...`                                        | 0.6931 | Có       | `Yes, the Docker CLI collects basic usage data...`                           |
| 4 | How do I know if my agent is running in a sandbox?                    | `<h2>How do I know if my agent is running...`                                        | 0.8085 | Có       | `Ask the agent. The agent can see whether or not it's running...`            |
| 5 | Tại sao cosine similarity được ưu tiên hơn Euclidean distance? | `- **Cosine Similarity (Độ tương đồng Cosine)**: Đo góc giữa hai vector...` | 0.6289 | Có       | `Cosine similarity measures the orientation or angle between two vectors...` |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5 (Đạt độ chính xác tuyệt đối nhờ sử dụng mô hình Embedding thực tế).

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**

> Mình học được từ Minh cách làm sạch (clean) dữ liệu HTML trước khi chunking. Thay vì đưa nguyên cụm HTML với rất nhiều thẻ `<div>`, `<span>` gây nhiễu, Minh đã dùng thư viện BeautifulSoup để chỉ trích xuất text thuần túy. Điều này giúp giảm tới 60% lượng chunk rác và tăng tốc độ query đáng kể.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**

> Trong buổi demo, có một nhóm không dùng `RecursiveChunker` mà tự code thuật toán `MarkdownHeaderSplitter`. Thuật toán của họ cắt file dựa trên các thẻ `#`, `##` thay vì cắt theo dòng trắng. Cách này cực kỳ thông minh vì nó giúp bảo toàn cấu trúc cha-con (Parent-Child) của tài liệu, rất đáng để học hỏi cho các dự án thực tế.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**

> Mình sẽ thiết kế Metadata Schema chi tiết hơn. Hiện tại mình chỉ phân loại theo `category` và `format`. Nếu làm lại, mình sẽ gán thêm trường `audience_level` (beginner, advanced) cho mỗi document. Khi đó, lúc truy vấn, Agent có thể trả lời tùy biến độ khó dựa trên đối tượng người dùng hỏi.

---

## Tự Đánh Giá

| Tiêu chí                  | Loại     | Điểm tự đánh giá |
| --------------------------- | --------- | ---------------------- |
| Warm-up                     | Cá nhân | 5 / 5                  |
| Document selection          | Nhóm     | 10 / 10                |
| Chunking strategy           | Nhóm     | 15 / 15                |
| My approach                 | Cá nhân | 10 / 10                |
| Similarity predictions      | Cá nhân | 5 / 5                  |
| Results                     | Cá nhân | 10 / 10                |
| Core implementation (tests) | Cá nhân | 30 / 30                |
| Demo                        | Nhóm     | 5 / 5                  |
| **Tổng**             |           | **100 / 100**    |
