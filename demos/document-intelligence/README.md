# Document Intelligence Demo

A prototype for extracting common supplier-invoice fields from text-based and scanned PDF documents.

## Components

- `index.html`: static frontend for GitHub Pages. Uploads PDFs to the configured API, displays editable extracted fields, and exports CSV.
- `api/main.py`: Python FastAPI service. Reads text-based PDFs with PyMuPDF; for pages with little or no embedded text, it renders the page and runs Tesseract OCR. It then applies transparent regex extraction rules and validates required fields and amount arithmetic.
- `api/requirements.txt`: Python dependencies, including the Tesseract Python wrapper and Pillow.
- `api/Dockerfile`: installs the Tesseract OCR system binary and packages the API for Docker deployment.

## Run locally

Install the Tesseract OCR engine on your machine first and make sure the `tesseract` command is on PATH.

From the repository root:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r demos/document-intelligence/api/requirements.txt
uvicorn main:app --app-dir demos/document-intelligence/api --reload
```

Open `demos/document-intelligence/index.html` in a browser. The API URL defaults to the deployed API address in the UI.

## API

- `GET /` service metadata
- `GET /health` health check
- `POST /api/extract` multipart upload with form field `file`

Interactive API docs are available at `/docs`.

## Deployment

GitHub Pages hosts the frontend. Deploy the FastAPI backend as a Docker web service using `api/Dockerfile`; the image installs Tesseract OCR and the English language data. Configure the service root directory as `demos/document-intelligence/api`. Set CORS `allow_origins` to the exact GitHub Pages origin (`https://pratikkk123.github.io`). Use HTTPS.

## OCR behaviour

- Pages containing embedded PDF text are read directly.
- Pages with little or no embedded text are rendered and passed through Tesseract OCR.
- OCR is limited to the first 10 pages of a PDF; each OCR page has a timeout.
- English OCR language data is installed in the Docker image. Other languages need additional Tesseract language packs and configuration.

## Current limitations

- OCR converts scanned page images to text; field identification is still rule-based, not an LLM or trained document AI model.
- Poor scan quality, skew, handwriting, unusual layouts and non-English invoices can reduce accuracy.
- Invoice layouts vary. Extraction rules must be tuned and tested against representative documents.
- Field extraction is not guaranteed. Human review is mandatory; do not post results directly into accounting or ERP systems.
- The API does not persist uploaded files or extracted data. The PDF is processed in memory and discarded after the request.
- Do not upload sensitive or confidential documents to a public demo deployment. Add authentication, rate limiting, retention controls and stricter access controls before handling customer data.
