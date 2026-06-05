import os
from openai import OpenAI
from src.chunking import RecursiveChunker
from src.store import EmbeddingStore, Document
from src.agent import KnowledgeBaseAgent
from src.embeddings import OpenAIEmbedder

# 1. Setup OpenAI API Key
# BẠN NHỚ KHÔNG PUSH API KEY LÊN GITHUB ĐỂ TRÁNH BỊ LỘ NHÉ!
os.environ["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY_HERE"

# Initialize the OpenAI Embedder (mặc định dùng text-embedding-3-small)
print("Đang khởi tạo OpenAI Embedder...")
embedder = OpenAIEmbedder()
chunker = RecursiveChunker(chunk_size=250)
store = EmbeddingStore(embedding_fn=embedder)

# Khởi tạo OpenAI client cho LLM
client = OpenAI()

# Real LLM using GPT-4o
def gpt4o_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    return response.choices[0].message.content.strip()

agent = KnowledgeBaseAgent(store=store, llm_fn=gpt4o_llm)

# 2. Xử lý 10 file trong data/
data_dir = "data"
docs_to_add = []
print("Đang chunking và nhúng dữ liệu bằng OpenAI API (có thể mất 10-20 giây vì cần gọi API cho tất cả file)...")

for filename in os.listdir(data_dir):
    # Bỏ qua file HTML khổng lồ (350KB) để chạy cho nhanh (tránh gọi API quá lâu)
    if "Scaling-Up" in filename:
        continue
        
    if filename.endswith((".md", ".txt", ".html", ".json")):
        file_path = os.path.join(data_dir, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        chunks = chunker.chunk(content)
        for i, chunk_text in enumerate(chunks):
            doc = Document(
                id=f"{filename}_chunk_{i}",
                content=chunk_text,
                metadata={"source": filename}
            )
            docs_to_add.append(doc)

# Gọi hàm add_documents (nó sẽ gọi OpenAI API để lấy embedding cho toàn bộ chunk)
store.add_documents(docs_to_add)
print(f"Hoàn thành! Đã tạo và nhúng {len(docs_to_add)} chunks vào Vector Store.\n")

# 3. Chạy 5 câu hỏi Benchmark
queries = [
    "What is the OpenAI API?",
    "How do I manage my API keys in OpenAI?",
    "Does the Docker CLI collect telemetry?",
    "How do I know if my agent is running in a sandbox?",
    "Tại sao cosine similarity được ưu tiên hơn Euclidean distance?"
]

for i, query in enumerate(queries, 1):
    print(f"=== Câu hỏi {i}: {query} ===")
    
    # Search để xem chất lượng Retrieval
    results = store.search(query, top_k=1)
    if results:
        top_chunk = results[0]['content'].replace('\n', ' ')[:150] + "..."
        score = results[0]['score']
        print(f"Top-1 Chunk: '{top_chunk}'")
        print(f"Score: {score:.4f} (Gần 1.0 là cực kỳ chính xác)")
        print(f"Relevant?: {'Yes' if score > 0.5 else 'No'}")
    else:
        print("Không tìm thấy thông tin.")
        
    # Gọi RAG Pipeline (Agent)
    answer = agent.answer(query, top_k=3)
    print(f"Agent Trả Lời: {answer}\n")
