import glob, os, json
import pymupdf, faiss
from sentence_transformers import SentenceTransformer

CHUNK_WORDS = 250   # roughly 350 tokens
OVERLAP = 50
MIN_WORDS = 30      # skip near-empty pages (drawings, headers)

chunks = []
for path in sorted(glob.glob("data/*/*.pdf")):
    company = os.path.basename(os.path.dirname(path)).capitalize()
    fname = os.path.basename(path)
    doc = pymupdf.open(path)
    for page_num, page in enumerate(doc, start=1):
        words = page.get_text().split()
        if len(words) < MIN_WORDS:
            continue
        for start in range(0, len(words), CHUNK_WORDS - OVERLAP):
            piece = words[start:start + CHUNK_WORDS]
            if len(piece) < MIN_WORDS:
                break
            chunks.append({
                "company": company,
                "file": fname,
                "page": page_num,
                "text": " ".join(piece),
            })
    print(f"{fname}: {len(chunks)} chunks so far")

print("Embedding", len(chunks), "chunks...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
texts = [f"{c['company']} {c['file']} page {c['page']}: {c['text']}" for c in chunks]
emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)

index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

os.makedirs("index", exist_ok=True)
faiss.write_index(index, "index/faiss.index")
with open("index/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f)
print("Done. Saved index/faiss.index and index/chunks.json")