import argparse
from dataclasses import dataclass
from pathlib import Path

from blob_store import BlobStore
from page_embedder import PageEmbedder
from pdf_page_renderer import PdfPageRenderer, RenderedPage
from qdrant_index import QdrantIndex, RetrievedPage
from settings import Settings
from vision_llm_client import PageImage, VisionLLMClient


@dataclass
class RagAnswer:
    answer: str
    sources: list[RetrievedPage]


class VisualRagPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.renderer = PdfPageRenderer(self.settings)
        self.blob_store = BlobStore(self.settings)
        self.embedder = PageEmbedder(self.settings)
        self.index = QdrantIndex(self.settings)
        self.llm = VisionLLMClient(self.settings)

    def _ingest_batch(self, batch: list[RenderedPage]) -> None:
        blob_paths = [self.blob_store.upload_page(page) for page in batch]
        embeddings = self.embedder.encode_pages([page.image for page in batch])
        self.index.upsert_pages(batch, blob_paths, embeddings)

    def ingest(self, pdf_path: str | Path, doc_id: str | None = None) -> int:
        self.blob_store.ensure_container()
        self.index.ensure_collection()
        batch, count = [], 0
        for page in self.renderer.render(pdf_path, doc_id):
            batch.append(page)
            if len(batch) == self.settings.embed_batch_size:
                self._ingest_batch(batch)
                count += len(batch)
                print(f"ingested {count}/{page.total_pages} pages")
                batch = []
        if batch:
            self._ingest_batch(batch)
            count += len(batch)
        return count

    def ask(self, query: str) -> RagAnswer:
        sources = self.index.search(self.embedder.encode_query(query))
        if not sources:
            return RagAnswer(answer="No pages were retrieved for this query.", sources=[])
        pages = [
            PageImage(source.doc_id, source.page_number, self.blob_store.download_bytes(source.blob_path))
            for source in sources
        ]
        return RagAnswer(answer=self.llm.answer(query, pages), sources=sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest")
    ingest_parser.add_argument("pdf_path")
    ingest_parser.add_argument("--doc-id", default=None)
    ask_parser = commands.add_parser("ask")
    ask_parser.add_argument("query")
    args = parser.parse_args()

    pipeline = VisualRagPipeline()
    if args.command == "ingest":
        total = pipeline.ingest(args.pdf_path, args.doc_id)
        print(f"done: {total} pages ingested")
    else:
        result = pipeline.ask(args.query)
        print(result.answer)
        for source in result.sources:
            print(f"- {source.doc_id} page {source.page_number} (score {source.score:.4f})")