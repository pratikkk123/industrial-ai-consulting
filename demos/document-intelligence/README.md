# Document Intelligence Demo

A first working prototype for extracting common supplier-invoice fields from PDF documents.

## Components

- `index.html`: static frontend for GitHub Pages. Uploads PDFs to the configured API, displays editable extracted fields, and exports CSV.
- `api/main.py`: Python FastAPI service. Reads text-based PDFs with PyMuPDF, applies transparent regex extraction rules, and validates required fields and amount arithmetic.
- `api/requirements.txt`: Python dependencies.

## Run locally

From the repository root:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r demos/document-intelligence/api/requirements.txt
uvicorn main:app --app-dir demos/document-intelligence/api --reload
```

Open `demos/document-intelligence/index.html` in a browser. The API URL defaults to `http://127.0.0.1:8000`.

Alternatively serve the static site locally:

```bash
python -m http.server 8080
```

Then open `http://127.0.0.1:8080/demos/document-intelligence/`.

## API

- `GET /` service metadata
- `GET /health` health check
- `POST /api/extract` multipart upload with form field `file`

Interactive API docs are available at `/docs`.

## Deployment

GitHub Pages can host the frontend only. Deploy the FastAPI service separately to a Python-capable host, then enter its base URL in the demo UI. Set CORS `allow_origins` to the exact GitHub Pages origin (for this site: `https://pratikkk123.github.io`) before using real documents. Use HTTPS in production.

## Current limitations

- Extraction is rule-based, not an LLM or trained document AI model.
- The first version supports text-based PDFs. Scanned PDFs need OCR (for example, Tesseract) and are rejected with a clear message for now.
- Invoice layouts vary. Extraction rules must be tuned and tested against representative documents.
- Field extraction is not guaranteed. Human review is mandatory; do not post results directly into accounting or ERP systems.
- The API does not persist uploaded files or extracted data. The PDF is processed in memory and discarded after the request.
- Do not upload sensitive or confidential documents to a public demo deployment. Add authentication, rate limiting, retention controls and stricter CORS before handling customer data.
