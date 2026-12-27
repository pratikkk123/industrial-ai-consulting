from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz
import pytesseract
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(
    title="Document Intelligence API",
    version="0.2.0",
    description="Extract and validate supplier invoice fields from text-based and scanned PDF files.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://pratikkk123.github.io"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_OCR_PAGES = 10
OCR_DPI_SCALE = 2.0
ALLOWED_CONTENT_TYPES = {"application/pdf", "application/octet-stream"}


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "Document Intelligence API",
        "version": app.version,
        "health": "/health",
        "extract": "/api/extract",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "document-intelligence", "ocr": "tesseract"}


def clean(value: str | None) -> str | None:
    if not value:
        return None
    value = re.sub(r"\\s+", " ", value).strip(" \\t\\r\\n:;-")
    return value or None


def first_match(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return clean(match.group(1))
    return None


def money_value(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.replace(",", "").replace("₹", "").replace("INR", "").strip()
    try:
        return str(Decimal(normalized).quantize(Decimal("0.01")))
    except InvalidOperation:
        return value.strip()


def extract_fields(text: str) -> dict[str, Any]:
    return {
        "supplier_name": first_match(text, [
            r"(?:supplier|vendor|seller|from)\\s*[:\\-]\\s*([^\\n]+)",
            r"^\\s*([A-Z][A-Za-z0-9&.,()' -]{3,}(?:Pvt\\.? Ltd\\.?|Private Limited|Limited|LLP))\\s*$",
        ]),
        "supplier_gstin": first_match(text, [r"GSTIN\\s*[:\\-]?\\s*([0-9A-Z]{15})"]),
        "invoice_number": first_match(text, [
            r"(?:invoice\\s*(?:no\\.?|number|#)|bill\\s*(?:no\\.?|number))\\s*[:\\-]?\\s*([A-Z0-9\\-/]+)"
        ]),
        "invoice_date": first_match(text, [
            r"(?:invoice\\s*date|date)\\s*[:\\-]?\\s*(\\d{1,2}[/-]\\d{1,2}[/-]\\d{2,4}|\\d{4}-\\d{2}-\\d{2}|\\d{1,2}\\s+[A-Za-z]{3,9}\\s+\\d{4})"
        ]),
        "po_number": first_match(text, [
            r"(?:PO\\s*(?:no\\.?|number|#)|purchase\\s*order\\s*(?:no\\.?|number|#))\\s*[:\\-]?\\s*([A-Z0-9\\-/]+)"
        ]),
        "subtotal": money_value(first_match(text, [
            r"(?:sub\\s*total|subtotal|taxable\\s*value)\\s*[:\\-]?\\s*(?:INR\\s*)?[₹]?\\s*([\\d,]+\\.\\d{2}|[\\d,]+)"
        ])),
        "tax_amount": money_value(first_match(text, [
            r"(?:GST|IGST|CGST\\s*\\+\\s*SGST|tax\\s*amount|total\\s*tax)\\s*(?:\\([^)]*\\))?\\s*[:\\-]?\\s*(?:INR\\s*)?[₹]?\\s*([\\d,]+\\.\\d{2}|[\\d,]+)"
        ])),
        "total_amount": money_value(first_match(text, [
            r"(?:grand\\s*total|invoice\\s*total|total\\s*amount|amount\\s*due|net\\s*payable|total)\\s*[:\\-]?\\s*(?:INR\\s*)?[₹]?\\s*([\\d,]+\\.\\d{2}|[\\d,]+)"
        ])),
        "currency": "INR" if ("₹" in text or re.search(r"\\bINR\\b", text, re.I)) else None,
    }


def validate(fields: dict[str, Any]) -> dict[str, Any]:
    required = ["supplier_name", "invoice_number", "invoice_date", "total_amount"]
    missing = [key for key in required if not fields.get(key)]
    warnings: list[str] = []
    if missing:
        warnings.append("Missing required fields: " + ", ".join(missing))
    try:
        subtotal = Decimal(str(fields["subtotal"])) if fields.get("subtotal") else None
        tax = Decimal(str(fields["tax_amount"])) if fields.get("tax_amount") else None
        total = Decimal(str(fields["total_amount"])) if fields.get("total_amount") else None
        if subtotal is not None and tax is not None and total is not None:
            if abs((subtotal + tax) - total) > Decimal("1.00"):
                warnings.append("Subtotal plus tax does not match the total; verify discounts, rounding or additional charges.")
    except (InvalidOperation, TypeError):
        warnings.append("One or more amount fields could not be parsed as numbers.")
    return {"is_valid": not missing and not warnings, "missing_fields": missing, "warnings": warnings}


def read_pdf_text(content: bytes) -> tuple[str, bool, list[int]]:
    try:
        document = fitz.open(stream=content, filetype="pdf")
        page_texts: list[str] = []
        ocr_pages: list[int] = []
        for index, page in enumerate(document):
            page_text = page.get_text("text").strip()
            if len(page_text) < 20 and index < MAX_OCR_PAGES:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(OCR_DPI_SCALE, OCR_DPI_SCALE), alpha=False)
                image = Image.open(BytesIO(pixmap.tobytes("png")))
                try:
                    page_text = pytesseract.image_to_string(
                        image, lang="eng", config="--psm 6", timeout=20
                    ).strip()
                    if page_text:
                        ocr_pages.append(index + 1)
                except RuntimeError as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=f"OCR timed out on page {index + 1}. Try a smaller or clearer PDF.",
                    ) from exc
            page_texts.append(page_text)
        document.close()
        return "\\n".join(page_texts).strip(), bool(ocr_pages), ocr_pages
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Unable to read this PDF: {exc}") from exc


@app.post("/api/extract")
async def extract_invoice(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = (file.filename or "").lower()
    if not filename.endswith(".pdf") or (file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES):
        raise HTTPException(status_code=415, detail="Upload a PDF invoice.")
    content = await file.read(MAX_FILE_BYTES + 1)
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 10 MB limit.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=415, detail="The uploaded file does not appear to be a valid PDF.")

    text, ocr_used, ocr_pages = read_pdf_text(content)
    if len(text) < 20:
        raise HTTPException(
            status_code=422,
            detail="No readable text was found, even after OCR. Check scan quality, orientation and language.",
        )

    fields = extract_fields(text)
    return {
        "filename": Path(file.filename or "invoice.pdf").name,
        "extraction_mode": "Python rules + Tesseract OCR" if ocr_used else "Python rules (PDF text)",
        "ocr_used": ocr_used,
        "ocr_pages": ocr_pages,
        "fields": fields,
        "field_status": {
            key: ("Extracted" if value else "Not found")
            for key, value in fields.items()
        },
        "validation": validate(fields),
        "text_characters": len(text),
        "review_required": True,
    }
