import base64
from dataclasses import dataclass

from openai import OpenAI

from settings import Settings


@dataclass
class PageImage:
    doc_id: str
    page_number: int
    data: bytes


class VisionLLMClient:
    SYSTEM_PROMPT = (
        "You answer questions using only the document page images provided. "
        "Cite the document and page number for every fact you use. "
        "If the pages do not contain the answer, say that the answer was not found in the retrieved pages."
    )

    def __init__(self, settings: Settings):
        self.model = settings.vllm_model
        self.max_tokens = settings.vllm_max_tokens
        self.temperature = settings.vllm_temperature
        self.client = OpenAI(base_url=settings.vllm_base_url, api_key=settings.vllm_api_key)

    @staticmethod
    def _image_part(page: PageImage) -> dict:
        encoded = base64.b64encode(page.data).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}

    def _build_content(self, query: str, pages: list[PageImage]) -> list[dict]:
        content = []
        for page in pages:
            content.append({"type": "text", "text": f"Document: {page.doc_id} | Page: {page.page_number}"})
            content.append(self._image_part(page))
        content.append({"type": "text", "text": f"Question: {query}"})
        return content

    def answer(self, query: str, pages: list[PageImage]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": self._build_content(query, pages)},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content