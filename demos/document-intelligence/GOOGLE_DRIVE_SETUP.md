# Google Drive shared-folder setup

Document Intelligence uses a Google service account to access two shared Drive folders. The browser never receives the service-account private key.

## 1. Create the folders

Create these folders in Google Drive (names can differ; the IDs are what matter):

- `Incoming_Invoices` — place PDFs, JPG/JPEG, PNG or WEBP files here.
- `Invoice_Reports` — generated XLSX workbooks are saved here.

The backend processes at most 10 unprocessed files per run. Successfully processed source files remain in the input folder and receive an app-private Drive property so they are not selected again. Failed files are not marked processed and can be retried after correction.

## 2. Create a Google service account

1. Open Google Cloud Console and select or create a project.
2. Enable the **Google Drive API**.
3. Create a service account under **IAM & Admin → Service Accounts**.
4. Create a JSON key and download it securely.
5. Copy the service account email address (it ends in `iam.gserviceaccount.com`).
6. Share both folders with that email. Give the input folder Viewer access and the output folder Editor access. If using a Shared Drive, add the service account as a member with only the required role.

Do not commit the JSON key to GitHub or paste it into the website.

## 3. Configure Render environment variables

In the Render web service environment settings, add:

- `GOOGLE_SERVICE_ACCOUNT_JSON` — the complete JSON key file contents as one environment-variable value.
- `DRIVE_INPUT_FOLDER_ID` — the folder ID from the input folder URL.
- `DRIVE_OUTPUT_FOLDER_ID` — the folder ID from the output folder URL.
- `DRIVE_BATCH_TOKEN` — a long random secret used to protect the Drive status and batch endpoints.

Keep the existing `OPENAI_API_KEY` setting. Do not expose any of these values in frontend source code.

After saving the variables, redeploy the service.

## 4. Run a batch

1. Open the Document Intelligence demo.
2. Enter the `DRIVE_BATCH_TOKEN` in the Google Drive section.
3. Select **Check Drive connection**.
4. Select **Process Drive batch**.

The generated workbook contains exactly three sheets: `Invoices`, `Line_Items`, and `Processing_Log`.

## Operational notes

- Each source file is limited to 10 MB.
- Only PDF and supported image files are considered.
- A batch considers up to 10 unprocessed files.
- A failed file does not stop other files in the same batch.
- The source files are not moved or deleted.
- The service-account key and batch token must remain private.
- Extraction results require human review before accounting or ERP use.
- The current demo has no user login or per-customer tenant isolation. Do not use it for confidential production invoices until authentication, access controls, audit logging, retention policy and deployment hardening are added.
