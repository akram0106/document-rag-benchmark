import os, sys, json, asyncio
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc
from lightrag.kg.shared_storage import initialize_pipeline_status

load_dotenv()
WORKDIR = "lightrag_store"
MODE = "hybrid"        # try: naive, local, global, hybrid
PER_TOPIC = 4          # chunks per topic per file; lower = faster
bge = SentenceTransformer("BAAI/bge-small-en-v1.5")

AIRCRAFT = {"A320": "Airbus A320", "A321": "Airbus A321", "737MAX": "Boeing 737 MAX"}
EXTRA = {"extra_body": {"thinking": {"type": "disabled"}}} if "deepseek" in (os.getenv("LLM_BASE_URL") or "") else {}

async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    return await openai_complete_if_cache(
        os.getenv("LLM_MODEL"), prompt,
        system_prompt=system_prompt, history_messages=history_messages,
        api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL"),
        **EXTRA,
        **kwargs,
    )


async def embed_func(texts, **kwargs):
    return np.array(bge.encode(texts, normalize_embeddings=True), dtype=np.float32)


async def get_rag():
    rag = LightRAG(
        working_dir=WORKDIR,
        llm_model_func=llm_func,
        llm_model_max_async=2,
        embedding_func=EmbeddingFunc(
            embedding_dim=384, max_token_size=512, func=embed_func
        ),
    )
    await rag.initialize_storages()
    await initialize_pipeline_status()
    return rag


def pick_slice():
    with open("index/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)
    docs = []
    for fname in sorted({c["file"] for c in chunks}):
        mine = [c for c in chunks if c["file"] == fname]
        tw = [c for c in mine if "taxi weight" in c["text"].lower()][:PER_TOPIC]
        eng = [c for c in mine if "engine" in c["text"].lower() and c not in tw][:PER_TOPIC]
        label = next(v for k, v in AIRCRAFT.items() if k in fname)
        for c in tw + eng:
            docs.append(f"[Source: {label} manual, page {c['page']}]\n{c['text']}")
    return docs


async def build():
    rag = await get_rag()
    docs = pick_slice()
    print(f"Inserting {len(docs)} chunks.")
    await rag.ainsert(docs)
    await rag.finalize_storages()
    print("Done. LightRAG index saved in", WORKDIR)


async def ask():
    rag = await get_rag()
    while True:
        q = input("\nQuestion (press Enter to quit): ").strip()
        if not q:
            break
        print("\n" + await rag.aquery(q, param=QueryParam(mode=MODE)))
    await rag.finalize_storages()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        asyncio.run(build())
    elif cmd == "ask":
        asyncio.run(ask())
    else:
        print("Usage: python lightrag_demo.py build   OR   python lightrag_demo.py ask")