# ncode_sutram_face_recognition

Standalone, multi-tenant face recognition service. The central backend never sees image
pixels: detection, alignment and embedding run in a **Python 3.11 client-side service**
(on each kiosk), and only the embedding vector plus metadata is sent to the server.

- `backend/` — central FastAPI server: embeddings in, identity out, SQLite BLOB gallery, JWT
  tenant isolation, events and webhooks.
- `client_side/app/` — local inference service (loopback only), vision adapters, local SQLite
  recognition cache, and the central API client.
- `client_side/ui/desktop.py` — Tkinter desktop UI (the operator-facing app).
- `client_side/scripts/copy_models.py` — install-time, read-only copy of the two ONNX models
  from the optional `cvfr_dataset` reference project.

The architecture and inherited benchmark constraints are recorded in `AGENTS.md`.

## Quick start (PowerShell)

```powershell
# central server (set the same JWT_SECRET in every shell that talks to it)
$env:JWT_SECRET = "dev-secret-with-at-least-32-bytes"
py -3.11 -m venv backend\.venv311
backend\.venv311\Scripts\pip install -r backend\requirements.txt
backend\.venv311\Scripts\python backend\scripts\dev_token.py   # dev JWT + tenant seed
backend\.venv311\Scripts\uvicorn app.main:app --app-dir backend --reload --port 8000

# client (Tkinter UI + local inference service)
py -3.11 -m venv client_side\.venv311
client_side\.venv311\Scripts\pip install -r client_side\requirements.txt
client_side\.venv311\Scripts\python client_side\scripts\copy_models.py
client_side\.venv311\Scripts\python client_side\scripts\verify_model.py   # smoke gate
$env:CLIENT_JWT = "<token printed by dev_token.py>"
client_side\.venv311\Scripts\python client_side\ui\desktop.py

# optional loopback HTTP transport (tooling/tests only)
client_side\.venv311\Scripts\uvicorn app.main:app --app-dir client_side --reload --host 127.0.0.1 --port 8765

# offline checks
backend\.venv311\Scripts\python -m pytest backend\tests -q
client_side\.venv311\Scripts\python -m pytest client_side\tests -q
```

Set `CLIENT_JWT` to the token printed by `dev_token.py`, and `CENTRAL_API_URL` / `JWT_SECRET`
as needed. See `AGENTS.md` for the full configuration contract, API contract and milestones.

In the Identify tab, **Start live recognition** opens the webcam and draws a rectangle on the
top-1 detected face: green with student ID / name / similarity for known identities, red with
`UNKNOWN` otherwise. The full camera frame is letterboxed to fit the live panel — no cropping or
stretching; resize the window and the preview re-fits automatically. Video keeps playing while
inference runs in a worker thread; boxes update at the pipeline's measured rate (about 1 s/frame
on this machine, not a kiosk benchmark), and local cache hits skip the central backend entirely.
**Stop live recognition** releases the camera.

## Current status

M1–M5 are implemented (vision pipeline, central ingestion/identification, webhook plumbing,
Tkinter UI + local cache, CORS/auth hardening). Threshold `0.42` is a placeholder that still
needs tenant-data calibration (M6), and the real webhook URL/secret must be supplied (M7).
The client-side service must be benchmarked on the target kiosk hardware; the numbers in
`AGENTS.md` are from the reference CPU, not from a kiosk.
