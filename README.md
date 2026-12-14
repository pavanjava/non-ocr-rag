# Non-OCR RAG

Retrieval-augmented generation over PDFs without OCR, text extraction or chunking. Each page is rendered as an image, embedded with a vision embedding model, retrieved with two-stage search in Qdrant, and read by a vision language model that answers with page citations.

Author: Pavan Kumar Mantha

## Why no OCR

Conventional RAG extracts text from a PDF, splits it into chunks and embeds the chunks. Tables, charts, multi-column layouts and scanned pages often break at the extraction step, and the errors carry through to every later stage.

This project skips extraction entirely. A page is treated as a picture, so its layout and visual structure reach both the retriever and the generator unchanged. One page is one retrieval unit.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        PDF[PDF documents] --> R[Page-to-image renderer]
        R -->|page images| B[(Azure Blob Storage)]
        R -->|page images| E1[Granite vision embedder<br/>document encoding]
        E1 -->|dense + multi-vector + payload| Q[(Qdrant)]
    end
    subgraph Query
        U[User question] --> E2[Granite vision embedder<br/>query encoding]
        E2 --> S[Two-stage retrieval<br/>1. dense prefetch<br/>2. MaxSim rerank]
        S <--> Q
        S -->|top-k pages + blob paths| A[Augmentation]
        B -->|page images| A
        U --> A
        A --> L[Gemma 4 12B-it on vLLM]
        L --> ANS[Answer with page citations]
    end
```

| Stage | Component | Detail |
|---|---|---|
| Rendering | PyMuPDF | One RGB image per page at a configurable DPI |
| Image storage | Azure Blob Storage | Page images stored as PNG at `<doc_id>/page_00001.png` |
| Embedding | `ibm-granite/granite-embedding-748m-vision-r2` | One forward pass yields a 768-d dense vector and 128-d token-level multi-vectors |
| Index | Qdrant | One point per page with two named vectors and a payload holding the blob path |
| Retrieval | Qdrant Query API | Dense prefetch, then MaxSim late-interaction rerank, in a single request |
| Generation | `google/gemma-4-12B-it` on vLLM | Receives the top-k page images and the question, answers with citations |

## Project layout

```
non-ocr-rag/
├── pyproject.toml
├── .env
└── src/
    ├── data/
    │   ├── golden_dataset.jsonl
    │   └── golden_results.jsonl
    └── non_ocr_rag/
        ├── settings.py
        ├── pdf_page_renderer.py
        ├── blob_store.py
        ├── page_embedder.py
        ├── qdrant_index.py
        ├── vision_llm_client.py
        ├── visual_rag_pipeline.py
        └── golden_dataset_runner.py
```

| File | Responsibility |
|---|---|
| `settings.py` | Loads every endpoint, credential and tuning value from environment variables |
| `pdf_page_renderer.py` | Renders each PDF page to an image, lazily, so large PDFs do not fill memory |
| `blob_store.py` | Uploads page images to Azure Blob Storage and downloads them by path |
| `page_embedder.py` | Wraps the Granite vision embedding model for pages and queries |
| `qdrant_index.py` | Creates the collection, upserts page points and runs two-stage retrieval |
| `vision_llm_client.py` | Builds the multimodal prompt and calls Gemma 4 through the OpenAI-compatible API |
| `visual_rag_pipeline.py` | Driver that orchestrates ingestion and question answering |
| `golden_dataset_runner.py` | Runs a golden dataset through the pipeline and records answers, retrieved pages, citations and latency |

## Prerequisites

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/) (or pip)
- A running Qdrant instance
- An Azure Storage account with a container for page images and a SAS token with read, write, create and list permissions
- A GPU server running vLLM with Gemma 4 12B-it. vLLM's guide sizes this model for a single GPU with 40 GB or more
- A machine to run the pipeline and the embedding model. Apple Silicon (MPS), CUDA and CPU are supported; CPU is slow for ingestion

## Setup

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure the environment

Create a `.env` file in the project root:

```env
# Azure Blob
AZURE_BLOB_ACCOUNT_URL=https://<storage-account>.blob.core.windows.net
AZURE_BLOB_SAS_TOKEN=<sas-token>
AZURE_BLOB_CONTAINER=page-images

# Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=<qdrant-api-key>
QDRANT_COLLECTION=visual_rag_pages

# Embedder
EMBED_MODEL=ibm-granite/granite-embedding-748m-vision-r2
EMBED_DEVICE=mps
EMBED_BATCH_SIZE=4

# PDF rendering
RENDER_DPI=150

# Retrieval
PREFETCH_LIMIT=100
TOP_K=3

# Vision LLM on vLLM
VLLM_BASE_URL=http://<gpu-host>:8000/v1
VLLM_API_KEY=<vllm-api-key>
VLLM_MODEL=google/gemma-4-12B-it
VLLM_MAX_TOKENS=1024
VLLM_TEMPERATURE=0.0
```

Keep `.env` out of version control.

### 3. Start the vision language model

On the GPU server:

```bash
pip install vllm

vllm serve google/gemma-4-12B-it \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 4, "audio": 0}' \
  --mm-processor-kwargs '{"max_soft_tokens": 1120}' \
  --reasoning-parser gemma4 \
  --api-key <vllm-api-key>
```

Notes from our setup on Ubuntu 22.04 with vLLM 0.31.0:

- `--limit-mm-per-prompt` must allow at least `TOP_K` images per request.
- If start-up fails while building the FlashInfer sampling module, prefix the command with `VLLM_USE_FLASHINFER_SAMPLER=0` to use the built-in sampler.
- A `cc1plus` error during that build means the C++ compiler matching your `gcc` version is missing, for example `sudo apt-get install -y g++-12`.
- Run the server inside `tmux` or `screen` so it survives the SSH session.

## Usage

Run all commands from the project root, because `.env` is resolved from the working directory.

### Ingest a PDF

```bash
uv run src/non_ocr_rag/visual_rag_pipeline.py ingest src/data/<document>.pdf
```

This renders every page, uploads the images, embeds them and upserts them to Qdrant. The document ID defaults to the PDF file name; override it with `--doc-id`. Re-ingesting the same document overwrites its pages.

### Ask a question

```bash
uv run src/non_ocr_rag/visual_rag_pipeline.py ask "How quickly must Fannie Mae be notified of a cybersecurity incident, and through which channel?"
```

The output is the answer followed by the retrieved pages and their MaxSim scores.

### Run the golden dataset

```bash
uv run src/non_ocr_rag/golden_dataset_runner.py \
  --dataset src/data/golden_dataset.jsonl \
  --output src/data/golden_results.jsonl
```

Each line of the dataset has the form:

```json
{"question": "...", "answer": "...", "pages": [21]}
```

Each line of the results file records the question, expected answer, expected pages, generated answer, retrieved pages with scores, pages cited in the answer, latency and any error.

## First evaluation

A golden dataset of 20 questions was run over one 28-page document (Fannie Mae Information Security and Business Resiliency Supplement) with `TOP_K=3`.

### Retrieval

| Metric | Value |
|---|---|
| Hit rate @3 | 1.000 (20 of 20) |
| Mean recall @3 | 0.975 |
| MRR | 0.967 |
| Top-1 accuracy | 0.950 (19 of 20) |

### Generation

| Measure | Result |
|---|---|
| Answers fully correct | 8 of 20 |
| Answers partially correct | 8 of 20 |
| Answers incorrect | 4 of 20 |
| Answers citing a gold page | 14 of 20 |
| Mean latency per question | 8.6 s |

Retrieval finds the right page almost every time. Generation is the weak link: with the correct page in the prompt, the model still misread words, dropped list items, answered from a neighbouring page, and in one case looped until the token limit.

How to read these numbers:

- Retrieval metrics are computed from the results file.
- Answer and citation grades are manual judgements against the golden answers, on a small sample. They are a diagnostic, not a benchmark score.
- It was not confirmed whether the `max_soft_tokens` setting was in effect for this run.

## Known limitations

- **No compression of the index.** Dense vectors are stored at the full 768 dimensions and multi-vectors are stored unpooled in float32. This is fine for a few documents and too large for a corpus of millions of pages.
- **No resume on ingestion.** A failed run restarts from the first page. It is safe, since uploads and upserts overwrite, but it repeats work.
- **Model reload per command.** The `ingest` and `ask` commands each load the embedding model. The golden dataset runner loads it once.
- **Single-document evaluation.** The golden dataset has no document ID per question, so it does not yet suit a multi-document index.
- **Citation parsing is pattern based.** The runner extracts cited pages with a regular expression, and the model does not always use one citation format.
- **Plain HTTP to the LLM endpoint.** Restrict the port by firewall or use an SSH tunnel before sending sensitive documents.

## Roadmap

- Confirm and tune the visual token budget per page for the generator
- Matryoshka truncation of the dense vector, token pooling and int8 storage for the multi-vectors
- An evaluation module that scores retrieval, citation and answer correctness automatically
- Document IDs in the golden dataset for multi-document evaluation

## Acknowledgements

- [IBM Granite Embedding Vision](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2)
- [Google Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it)
- [Qdrant](https://qdrant.tech/)
- [vLLM](https://docs.vllm.ai/)
- [PyMuPDF](https://pymupdf.readthedocs.io/)

--- END ---
