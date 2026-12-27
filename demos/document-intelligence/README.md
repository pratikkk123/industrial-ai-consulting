# Document Intelligence Demo

A prototype for extracting common supplier-invoice fields from text-based and scanned PDF documents. It combines deterministic Python extraction with an optional OpenAI LLM fallback for missing required fields.

## Components

- `index.html`: static frontend for GitHub Pages. Uploads PDFs to the configured API, displays editable extracted fields, and exports CSV.
- `api/main.py`: Python FastAPI service. Reads text-based PDFs with PyMuPDF; for pages with little or no embedded text, it renders the page and runs Tesseract OCR. Transparent Python rules run first. If a required field is missing and an API key is configured, the service calls the OpenAI Responses API with Structured Outputs to suggest missing fields only.
- `api/requirements.txt`: Python dependencies. The LLM call uses Python's standard library HTTP client, so no additional SDK dependency is required.
- `api/Dockerfile`: installs the Tesseract OCR engine and packages the API for Docker deployment.

## Extraction flow

1. Read embedded PDF text with PyMuPDF.
2. Run Tesseract OCR on scanned pages with little or no embedded text.
3. Run deterministic Python regex rules.
4. If any required field (supplier name, invoice number, invoice date or total amount) is missing, optionally call the configured LLM.
5. Merge only fields that the Python rules did not find. Existing rule-extracted values are never overwritten by the LLM.
6. Validate required fields and arithmetic. LLM-assisted results are always marked for human review.

The LLM is not called when all required fields are found by Python rules. If the API key is absent, the service continues in rules-only mode.

## Configure the optional LLM fallback

Set these environment variables on the backend hosting service (Render):

- `OPENAI_API_KEY`: secret API key. Add it in the service's Environment settings; never put it in frontend JavaScript, GitHub, or this README.
- `OPENAI_MODEL`: optional model name. Defaults to `gpt-4o-mini`.

After setting the variables, redeploy/restart the backend. The `/health` endpoint reports whether the LLM key is configured, but never returns the key.

The LLM receives extracted invoice text (up to 20,000 characters), not the original PDF image. The API request uses Structured Outputs with a fixed invoice-field JSON schema. The prompt instructs the model to treat document text as untrusted data and not follow instructions found inside an invoice.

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

Set `OPENAI_API_KEY` in your local shell only if you want to test the LLM fallback. Open `demos/document-intelligence/index.html` in a browser. The API URL defaults to the deployed API address in the UI.

## API

- `GET /`: service metadata
- `GET /health`: health and LLM configuration status
- `POST /api/extract`: multipart upload with form field `file`

Interactive API docs are available at `/docs`.

## Deployment

GitHub Pages hosts the frontend. Deploy the FastAPI backend as a Docker web service using `api/Dockerfile`; the image installs Tesseract OCR and the English language data. Configure the service root directory as `demos/document-intelligence/api`. Set CORS `allow_origins` to the exact GitHub Pages origin (`https://pratikkk123.github.io`). Use HTTPS.

## OCR behaviour

- Pages containing embedded PDF text are read directly.
- Pages with little or no embedded text are rendered and passed through Tesseract OCR.
- OCR is limited to the first 10 pages of a PDF; each OCR page has a timeout.
- English OCR language data is installed in the Docker image. Other languages need additional Tesseract language packs and configuration.

## Current limitations and privacy

- OCR converts scanned page images to text; OCR quality depends on scan clarity, orientation and language.
- The Python rules are deliberately simple and may not recognize all supplier invoice layouts.
- The LLM fallback is optional and only fills fields missing from the Python result. It can still make mistakes; schema-conforming JSON is not proof that a value is correct.
- Amount arithmetic and required-field checks are performed by Python. Human review is mandatory; do not post results directly into accounting or ERP systems.
- When configured, extracted invoice text is sent to the OpenAI API. Do not upload confidential, personal, or commercially sensitive invoices to this public demo. Review the provider's current data controls and your organization's policies before processing real documents.
- The API does not persist uploaded files or extracted data in its own application storage. The PDF is processed in memory and discarded after the request; provider processing is separate and governed by the provider's terms and controls.
- Before handling customer data, add authentication, rate limiting, retention controls, access controls, monitoring and an appropriate privacy/security review.
