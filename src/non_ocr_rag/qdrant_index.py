import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from page_embedder import Embedding
from pdf_page_renderer import RenderedPage
from settings import Settings


@dataclass
class RetrievedPage:
    doc_id: str
    page_number: int
    blob_path: str
    score: float


class QdrantIndex:
    DENSE = "dense"
    MULTI = "multi"
    DENSE_SIZE = 768
    MULTI_SIZE = 128

    def __init__(self, settings: Settings):
        self.collection = settings.qdrant_collection
        self.prefetch_limit = settings.prefetch_limit
        self.top_k = settings.top_k
        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=60)

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                self.DENSE: models.VectorParams(size=self.DENSE_SIZE, distance=models.Distance.COSINE),
                self.MULTI: models.VectorParams(
                    size=self.MULTI_SIZE,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                    hnsw_config=models.HnswConfigDiff(m=0),
                ),
            },
        )
        self.client.create_payload_index(
            collection_name=self.collection,
            field_name="doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    @staticmethod
    def point_id(doc_id: str, page_number: int) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}/{page_number}"))

    def upsert_pages(
            self, pages: list[RenderedPage], blob_paths: list[str], embeddings: list[Embedding]
    ) -> None:
        points = [
            models.PointStruct(
                id=self.point_id(page.doc_id, page.page_number),
                vector={self.DENSE: embedding.dense, self.MULTI: embedding.multi},
                payload={
                    "doc_id": page.doc_id,
                    "page_number": page.page_number,
                    "total_pages": page.total_pages,
                    "blob_path": blob_path,
                },
            )
            for page, blob_path, embedding in zip(pages, blob_paths, embeddings)
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def search(self, query: Embedding) -> list[RetrievedPage]:
        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=models.Prefetch(query=query.dense, using=self.DENSE, limit=self.prefetch_limit),
            query=query.multi,
            using=self.MULTI,
            limit=self.top_k,
            with_payload=True,
        )
        return [
            RetrievedPage(
                doc_id=point.payload["doc_id"],
                page_number=point.payload["page_number"],
                blob_path=point.payload["blob_path"],
                score=point.score,
            )
            for point in response.points
        ]