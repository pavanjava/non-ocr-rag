from dataclasses import dataclass

import torch
from PIL import Image
from sentence_transformers import MultiVectorEncoder

from settings import Settings


@dataclass
class Embedding:
    dense: list[float]
    multi: list[list[float]]


class PageEmbedder:
    def __init__(self, settings: Settings):
        self.batch_size = settings.embed_batch_size
        dtype = torch.bfloat16 if settings.embed_device.startswith("cuda") else torch.float32
        self.model = MultiVectorEncoder(
            settings.embed_model,
            trust_remote_code=True,
            device=settings.embed_device,
            model_kwargs={"dtype": dtype},
        )

    @staticmethod
    def _to_embedding(output: dict) -> Embedding:
        dense = torch.as_tensor(output["sentence_embedding"]).float().cpu().tolist()
        multi = torch.as_tensor(output["token_embeddings"]).float().cpu().tolist()
        return Embedding(dense=dense, multi=multi)

    def encode_pages(self, images: list[Image.Image]) -> list[Embedding]:
        outputs = self.model.encode_document(images, output_value=None, batch_size=self.batch_size)
        return [self._to_embedding(output) for output in outputs]

    def encode_query(self, query: str) -> Embedding:
        outputs = self.model.encode_query([query], output_value=None)
        return self._to_embedding(outputs[0])