from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pymupdf
from PIL import Image

from settings import Settings


@dataclass
class RenderedPage:
    doc_id: str
    page_number: int
    total_pages: int
    image: Image.Image


class PdfPageRenderer:
    def __init__(self, settings: Settings):
        self.dpi = settings.render_dpi

    def render(self, pdf_path: str | Path, doc_id: str | None = None) -> Iterator[RenderedPage]:
        pdf_path = Path(pdf_path)
        doc_id = doc_id or pdf_path.stem
        with pymupdf.open(pdf_path) as document:
            total = document.page_count
            for index in range(total):
                pixmap = document.load_page(index).get_pixmap(dpi=self.dpi, alpha=False)
                image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                yield RenderedPage(doc_id, index + 1, total, image)