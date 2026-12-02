import os, json
import faiss
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()
EXTRA = {"extra_body": {"thinking": {"type": "disabled"}}} if "deepseek" in (os.getenv("LLM_BASE_URL") or "") else {}
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
index = faiss.read_index("index/faiss.index")
with open("index/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def retrieve(question, k=5):
    q = model.encode([QUERY_PREFIX + question], normalize_embeddings=True)
    _, ids = index.search(q, min(k, index.ntotal))
    return [chunks[i] for i in ids[0]]

def answer(question, k=5):
    client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL"))
    hits = retrieve(question, k)
    context = "\n\n".join(
        f"[{h['company']} | {h['file']} | page {h['page']}]\n{h['text']}" for h in hits
    )
    messages = [
        {"role": "system", "content": (
            "You answer questions about Airbus and Boeing aircraft manuals. "
            "Use ONLY the provided context. If the context does not contain the answer, "
            "say you could not find it. Mention which document and page you used."
        )},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    resp = client.chat.completions.create(
        model=os.getenv("LLM_MODEL"), messages=messages, temperature=0,
        **EXTRA
    )
    return resp.choices[0].message.content, hits

if __name__ == "__main__":
    while True:
        q = input("\nQuestion (press Enter to quit): ").strip()
        if not q:
            break
        ans, hits = answer(q)
        print("\n" + ans)
        print("\nRetrieved from:")
        for h in hits:
            print(f" - {h['company']} {h['file']} p.{h['page']}")