from io import BytesIO

from azure.core.credentials import AzureSasCredential
from azure.core.exceptions import ResourceExistsError
from azure.storage.blob import ContainerClient, ContentSettings
from PIL import Image

from pdf_page_renderer import RenderedPage
from settings import Settings


class BlobStore:
    def __init__(self, settings: Settings):
        self.container = ContainerClient(
            account_url=settings.azure_blob_account_url,
            container_name=settings.azure_blob_container,
            credential=AzureSasCredential(settings.azure_blob_sas_token.lstrip("?")),
        )

    def ensure_container(self) -> None:
        try:
            self.container.create_container()
        except ResourceExistsError:
            pass

    @staticmethod
    def blob_path(doc_id: str, page_number: int) -> str:
        return f"{doc_id}/page_{page_number:05d}.png"

    def upload_page(self, page: RenderedPage) -> str:
        path = self.blob_path(page.doc_id, page.page_number)
        buffer = BytesIO()
        page.image.save(buffer, format="PNG")
        self.container.upload_blob(
            name=path,
            data=buffer.getvalue(),
            overwrite=True,
            content_settings=ContentSettings(content_type="image/png"),
        )
        return path

    def download_bytes(self, blob_path: str) -> bytes:
        return self.container.download_blob(blob_path).readall()

    def download_image(self, blob_path: str) -> Image.Image:
        return Image.open(BytesIO(self.download_bytes(blob_path))).convert("RGB")