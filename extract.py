import io
import os
import docx
import pymupdf
import pytesseract
from fastapi import HTTPException
from PIL import Image

EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(EXE):
    pytesseract.pytesseract.tesseract_cmd = EXE

def ocr(data):
    return pytesseract.image_to_string(Image.open(io.BytesIO(data)))

def extract(filename, data):
    name = filename.lower()
    if name.endswith((".png", ".jpg", ".jpeg")):
        return [ocr(data)]
    if name.endswith(".docx"):
        d = docx.Document(io.BytesIO(data))
        lines = [p.text for p in d.paragraphs]
        for table in d.tables:
            lines += [" | ".join(c.text for c in row.cells) for row in table.rows]
        return ["\n".join(lines)]
    if name.endswith(".pdf"):
        texts = []
        for page in pymupdf.open(stream=data, filetype="pdf"):
            text = page.get_text()
            if not text.strip():
                text = ocr(page.get_pixmap(dpi=200).tobytes("png"))
            texts.append(text)
        return texts
    raise HTTPException(400, "Please upload a PDF, DOCX, PNG or JPG")
