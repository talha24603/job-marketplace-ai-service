import io
import pypdf


class PDFExtractionService:

    @staticmethod
    def extract_text(pdf_bytes: bytes) -> str:
        text = ""

        # Load PDF from bytes stream
        pdf_file = io.BytesIO(pdf_bytes)
        reader = pypdf.PdfReader(pdf_file)

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        return text.strip()