# Aircraft-document retrieval and RAG comparison

Extract PDF pages, embed overlapping 250-word chunks and retrieve supporting passages with a FAISS inner-product index. The course project compared baseline retrieval and LightRAG qualitatively.

## Academic context and attribution

Akram’s individual implementation. Submitted coursework paperwork listed teammates, who did not contribute to the implementation, according to Akram. Place permitted PDFs under data/<collection>/ and build the index before running rag_query.py. Configure LLM_API_KEY, LLM_MODEL and LLM_BASE_URL locally. GraphRAG end-to-end evaluation is unconfirmed. Original manuals and derived artifacts excluded.

## Run

From this directory, install dependencies with `python -m pip install -r requirements.txt` in a virtual environment.

Entry point: `python build_index.py`.

## Course evidence and limitations



## Local preparation

Python sources parsed; application execution pending. Course measurements have not been reproduced here.

Selected files: `build_index.py`, `rag_query.py`, `lightrag_demo.py`.

Supply authorized PDFs under `data/<collection>/` and build the index locally.

Local smoke check: Passed.

## Data availability

The original dataset is excluded because redistribution rights have not been verified. Supply data you are authorized to use locally.
