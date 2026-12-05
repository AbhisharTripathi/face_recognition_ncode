# ncode_sutram_face_recognition — Project Plan (revised)

Standalone, multi-tenant face recognition service. **The server backend no longer sees images.**
The **client side** is installed on each kiosk as a **Python 3.11-only** application with two
parts: a Tkinter desktop UI (what the operator sees) and a local Python inference service (the
"backend on the client side"). Detection, alignment and embedding run locally; the central server
receives only embeddings, identifies the person against a tenant gallery, stores the event, and
fires a webhook. **No JavaScript, React or browser runtime is used anywhere.**

## 0. Confirmed decisions (latest revision supersedes the previous draft)

| item | decision |
|---|---|
| Repo | Standalone Git repo, separate from `cvfr_dataset` |
| Layout | Monorepo: `backend/` (central server), `client_side/` (Python 3.11 desktop app + local inference service) |
| **Client side** | **Python 3.11 only**. Two parts, both Python: (1) Tkinter desktop UI — visible interface; (2) local inference service — "backend on the client side" |
| UI technology | `tkinter` (stdlib) + `ttk`; no React, no browser, no JavaScript, no Vite |
| **Inference location** | **Client-side Python service** runs detector + aligner + embedder (ONNX Runtime CPU) |
| UI → local service | Tkinter UI calls the local service in-process by default; loopback HTTP (`http://127.0.0.1:8765`) is also exposed for tooling/tests |
| **Central backend input** | **Embedding vector only** (plus metadata), never image pixels |
| Default detector | `scrfd_500m` (SCRFD det_500m, InsightFace), running in the client-side service via ONNX Runtime |
| Default embedder | `arcface_buffalo_l` (InsightFace w600k_r50, ResNet-50, WebFace600K), 512-d RGB |
| Enrolment | Tkinter UI adds `name` + `student_id`, posts the local embedding to the central backend |
| Recognition | Tkinter UI posts the local embedding; central backend returns known/unknown + identity + similarity |
| Client-side cache | Identified embeddings cached in a local SQLite DB; repeat hits skip the central backend entirely |
| Clear cache | Explicit button in the Tkinter UI clears the local cache |
| Crop image | **Produced by the client-side Python service and returned with the inference result**; Tkinter renders it. The central backend cannot return a crop because it never receives an image |
| Tenancy | Shared SQLite DB; `tenant_id` on every row; tenant read only from JWT claim |
| Persistence | Central SQLite with embeddings as float32 `BLOB`, loaded into NumPy memory once; separate local cache DB on each client |
| Webhook | Central backend POSTs an event to a URL supplied later; payload/retry spec below |
| CORS | Explicit allowlist middleware on both HTTP services, not `*`; preflight and `Authorization` header enabled |

---

## 1. Environment

### Central backend (`backend/`)
- Python **3.11.9** (`py -3.11`), venv `backend/.venv311`.
- Packages: `fastapi`, `uvicorn[standard]`, `numpy`, `PyJWT` (or `python-jose`), `pydantic`,
  `httpx` (webhook delivery), `pytest`. No image-upload package is needed.
- **No ONNX/Torch/OpenCV here** — models live on the client machine.
- SQLite via stdlib `sqlite3`, WAL mode enabled.

### Client-side UI (`client_side/ui/`)
- Python **3.11.9** with `tkinter` / `ttk` from the standard library (no web stack).
- Displays Enrol / Identify tabs, file picker, aligned crop preview, result labels and a
  `Clear recognition cache` button.
- Calls the local inference pipeline in-process; calls the central backend over HTTPS/HTTP for
  enrol/identify. The HTTP service below is an optional transport, not a browser dependency.

### Client-side inference service (`client_side/app/`) — "backend on the client side"
- Python **3.11.9**, venv `client_side/.venv311`, installed on each client machine.
- Packages: `fastapi`, `uvicorn[standard]`, `numpy`, `onnxruntime`, `opencv-python-headless`,
  `Pillow`, `httpx`, `pytest`. `tkinter` is stdlib.
- Exposes an in-process pipeline (`infer_frame`) and a loopback-only HTTP API
  (`127.0.0.1:8765`). It never holds a gallery, identities or JWTs.
- Model files on the client machine under `client_side/models/` (git-ignored):
  - `det_500m.onnx` (SCRFD-500M, extracted from `buffalo_s.zip`)
  - `w600k_r50.onnx` (ArcFace R50, extracted from `buffalo_l.zip`)
  - an install script may copy these from the read-only reference project (see §15); they can
    also be downloaded from a versioned static host.

### Client-side cache (`client_side/data/cache.sqlite3`)
- SQLite via stdlib `sqlite3`, WAL mode, embedding stored as float32 `BLOB` (2048 bytes for 512-d).
- Keyed by `tenant_id + model_id`; loaded into a NumPy matrix for cosine lookup on each frame.
- Owned by `client_side/app/cache/embedding_cache.py`; cleared by the UI button.

### Config env vars
```text
# central backend
JWT_SECRET or JWKS_URL
DB_PATH=backend/data/gallery.sqlite3
CORS_ALLOW_ORIGINS=https://attendance.example.com
ACTIVE_EMBEDDER=arcface_buffalo_l
EXPECTED_DIM=512
PREPROCESS_SIGNATURE=arcface_112_rgb_mean127.5_std127.5_v1
COSINE_THRESHOLD=0.42          # recalibrate; see §5; must match client UI and local service
WEBHOOK_URL=                   # provided later; empty = log only
WEBHOOK_SECRET=
WEBHOOK_TIMEOUT_MS=3000
WEBHOOK_MAX_RETRIES=3
GALLERY_VERSION_TTL_SECONDS=30

# client side (Python 3.11 only)
CLIENT_INFERENCE_HOST=127.0.0.1        # never 0.0.0.0
CLIENT_INFERENCE_PORT=8765
CLIENT_MODEL_DIR=client_side/models
CLIENT_CACHE_DB=client_side/data/cache.sqlite3
CLIENT_SHORT_SIDE=320                  # overridable for --short-side ablations
CLIENT_CORS_ALLOW_ORIGINS=http://127.0.0.1:8765
CENTRAL_API_URL=http://localhost:8000
CLIENT_JWT=                            # dev token; production uses the existing auth layer
CVFR_DATASET_PATH=C:\Users\dell\Desktop\cvfr_dataset   # optional install-time model source (§15)
```

---

## 2. Data flow

### 2.1 Enrolment

```
Tkinter UI camera/file frame (numpy BGR array)
  -> client-side pipeline.infer_frame(bgr, detector_id, embedder_id, short_side=320)
       detector.top1(short_side=320) -> box + 5 landmarks
       5-point similarity transform to 112x112 ArcFace template
       embedder.embed(RGB crop) -> L2-normalized float32 vector
       returns { embedding, aligned_crop_bgr, landmarks, detector_id, latency_ms, ... }
  -> client side computes sha256(image_bytes) and sha256(float32 embedding bytes)
  -> httpx POST central /v1/enroll {
       name, student_id, model_id, dim,
       embedding: [512 floats], sha256, preprocess_signature
     }
  -> central backend validates dim/model/signature
  -> INSERT identity with embedding BLOB + sha256 uniqueness
  -> bump tenants.gallery_version
  -> response {identity_id, gallery_version}
```

The Tkinter UI displays the aligned crop returned by the client-side pipeline; the raw frame is
never sent to the central backend and is not persisted by the client side.

### 2.2 Recognition

```
Tkinter UI captures frame
  -> client-side pipeline.infer_frame -> embedding + aligned_crop_bgr + landmarks + latency_ms
  -> LOCAL CACHE LOOKUP in client_side SQLite: cosine against cached known embeddings
       if max_sim >= threshold and galleryVersion current => return cached name locally,
       NO central backend request
       else => httpx POST central /v1/identify {model_id, dim, embedding, sha256?, detector_id?, ...}
  -> central backend searches tenant gallery matrix: gallery @ probe
  -> known if max_sim >= threshold, else unknown
  -> INSERT events row; enqueue webhook
  -> response {decision, identity, similarity, threshold, gallery_version, event_id}
  -> client side stores embedding + identity in its local SQLite cache
  -> Tkinter UI renders the aligned crop returned by the pipeline beside the result
```

**Critical consequence of the new architecture:** the central backend cannot return a crop.
The client-side pipeline returns the aligned crop together with the embedding; the Tkinter UI
only displays it. The central server never receives image pixels.

---

## 3. Interfaces

### 3.1 Client vision interfaces (swappable, client-side Python service)

Located in `client_side/app/vision/`. These are Python protocols:

```python
@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1,y1,x2,y2 in original image coords
    landmarks: np.ndarray                    # 5 points, image-left then image-right eye order
    score: float

class FaceDetector(Protocol):
    name: str
    def detect(self, bgr: np.ndarray, short_side: int = 320) -> list[Detection]: ...

class Embedder(Protocol):
    name: str
    input_size: int
    dim: int
    def embed(self, aligned_rgb: np.ndarray) -> np.ndarray: ...  # L2-normalized float32
```

A `ModelSpec` declares `name`, `input_size`, `dim`, `colour_order`, `mean`, `std`,
`weights_file`, `training_set`, `licence`. Adding a model = one spec + one adapter in the local
service; no changes to the Tkinter UI or the central backend.

Registry keys (client inference service):

| kind | key | full name | input | colour | notes |
|---|---|---|---:|---|---|
| detector | `scrfd_500m` | SCRFD det_500m (InsightFace) | dynamic | BGR internally | **default** |
| detector | `scrfd_10g` | SCRFD det_10g (InsightFace) | dynamic | BGR internally | heavier |
| detector | `blazeface` | MediaPipe Tasks BlazeFace short-range | dynamic | RGB | fast, poor landmarks |
| detector | `yunet` | OpenCV Zoo YuNet 2023mar | dynamic | BGR | lower coverage |
| detector | `mtcnn` | facenet-pytorch P/R/O-Net | pyramid | RGB | slow on client CPU |
| embedder | `arcface_buffalo_l` | InsightFace w600k_r50 (ResNet-50, WebFace600K) | 112 | **RGB** | **default**, dim 512 |
| embedder | `arcface_w600k_mbf` | InsightFace MobileFaceNet (WebFace600K) | 112 | RGB | dim 512, fast |
| embedder | `adaface_ir101` | AdaFace IR-101 (WebFace12M) | 112 | **BGR** | dim 512 |
| embedder | `magface_ir101` | MagFace IR-101 (MS1MV2) | 112 | **BGR** | dim 512 |
| embedder | `facenet_vggface2` | FaceNet InceptionResnetV1 (VGGFace2) | 160 | RGB | dim 512 |
| embedder | `facenet_casia` | FaceNet InceptionResnetV1 (CASIA-WebFace) | 160 | RGB | dim 512 |

### 3.2 Backend interfaces (no image path)

```python
class EmbeddingValidator(Protocol):
    def validate(self, model_id: str, dim: int, vector: list[float], signature: str) -> np.ndarray: ...

class Identifier(Protocol):
    def identify(self, tenant_id: str, embedding: np.ndarray) -> IdentificationResult: ...

class WebhookDispatcher(Protocol):
    def enqueue(self, event: dict) -> str: ...   # returns delivery id
```

---

## 4. Client-side local cache (new requirement)

The cache lives only on the client side, in `client_side/data/cache.sqlite3`. The vision pipeline
is stateless with respect to identity: it computes one embedding per call and never stores a
gallery, a tenant or a JWT.

- Store in a **SQLite table `cache_v1`**, keyed by `(tenant_id, model_id, embedding_hash)`.
- Each record:
  ```text
  tenant_id, model_id, embedding_hash, embedding BLOB (float32 LE),
  identity_id, student_id, name, similarity, threshold, gallery_version, created_at
  ```
- On recognition:
  1. Load the tenant/model rows into a contiguous `(N, D)` NumPy matrix and compute
     `cache_matrix @ probe`.
  2. If `max_sim >= threshold` **and** cached `gallery_version` matches the latest known version,
     return the cached identity locally — **zero central backend request**.
  3. Otherwise call central `/v1/identify`.
- After a backend response with `decision == "known"`, upsert the probe embedding into the cache.
- If backend returns a newer `gallery_version`, invalidate cache rows with older versions.
- If `model_id`, `dim` or `preprocess_signature` changes, clear the cache.
- **Tkinter button**: `Clear recognition cache` → deletes the SQLite rows and the in-memory
  matrix, shows a confirmation message. This is the only manual cache control.
- Cache is an optimisation only; it never writes back to the central backend and is never
  authoritative for enrolment deduplication.

---

## 5. Optimizations inherited from `cvfr_dataset` (mandatory)

These rules come from the benchmark project and must be preserved even though inference now runs
in a local Python service on the client machine rather than in a server-side pipeline.

1. **Alignment outside the model.** One 5-point similarity transform produces the same 112x112
   template for every embedder; no model-internal detector is trusted.
2. **Detector short side = 320 px.** Detect at that scale, map boxes/landmarks back to original
   coordinates. Keep a configurable `--short-side` equivalent for ablations.
3. **Top-1 by detector confidence.** Never choose a face using a gallery identity or GT. GT box
   margin `0.76` is evaluation-only; production has no GT.
4. **L2-normalized embeddings.** Cosine similarity = dot product. Assert unit length. Do not
   double-normalize.
5. **Preprocessing signature.** Every embedding carries `(model_id, dim, colour_order, mean, std,
   signature)`. The local service emits it, the central backend rejects mismatches, and the
   client-side cache clears on change.
6. **Dedupe by hash, not filename.** `sha256(image_bytes)` is computed on the client side at
   enrolment; the central backend enforces `UNIQUE(tenant_id, sha256)` and
   `UNIQUE(tenant_id, embedding_sha256)`.
7. **SQLite BLOB gallery.** `embedding.astype('<f4').tobytes()` (512 dims = 2048 bytes). Load all
   tenant vectors into contiguous `(N, D)` NumPy arrays at startup; search with `gallery @ probe`.
   Never query SQLite per frame. Bump `gallery_version` on write; kiosks poll or use TTL.
8. **Channel order is a silent failure mode.** ArcFace/InsightFace = RGB; AdaFace/MagFace = BGR.
   Wrong order gives well-formed vectors with near-random accuracy. Keep a `verify-model` smoke
   gate in the local Python service before switching embedders.
9. **Contiguous tensors.** ONNX/TorchScript adapters must pass contiguous arrays; traced
   AdaFace/MagFace graphs call `view` after pooling.
10. **Determinism.** Fixed sort order, no RNG in alignment, pinned ONNX intra/inter-op thread
    counts where available, SCRFD ORT log severity lowered in the local service.
11. **Fail loudly** on unreadable frame, no detection, dim mismatch, model/signature mismatch,
    missing tenant, duplicate `student_id`/`sha256`, or missing gallery row.
12. **Print chance level** `1/N_tenant` in offline evaluation reports.
13. **Latency budget (measured natively, benchmark CPU).** `scrfd_500m` = 11 ms,
    `arcface_buffalo_l` = 201 ms, total ≈ 212 ms (~4.7 fps). These are Python/ONNX CPU numbers
    from the benchmark machine, **not** client-machine guarantees; measure the local service plus
    loopback HTTP on each target kiosk before claiming real-time. Client-side cache hits add **zero
    network latency** and skip the pipeline too.
14. **Threshold calibration.** Use verification metrics (AUC/EER/TAR@FAR) from the source project.
    Default target **FAR = 0.1%**; recalibrate on tenant data. Keep one threshold value shared by
    the client-side cache, the central backend and (for reporting) the local service, or cache
    hits will disagree with the backend.
15. **Open-set is simplified.** Backend implements calibrated top-1 reject (`unknown`), not full
    DIR@FAR evaluation. State this honestly.
16. **IR and hard cameras.** IR is essentially solved; cameras 6–7 at distance 1 are the weak
    point. Do not quote d1 gains without paired comparison.

### 5.1 Inherited source-project context (`cvfr_dataset`)

This new repo does not contain the datasets. The following facts and numbers are the reason
the defaults and thresholds exist; they may be re-read from the separate benchmark project
through the optional read-only bridge in §15, never by importing or modifying that project.

**SCface** (`archive/SCface_database`): 130 subjects; `mugshot_frontal_cropped_all` is the 130-image
gallery; 21 surveillance conditions (7 cameras x 3 distances) + IR `cam8`; `all.txt` holds 4-point
landmarks for 130 x 23 keys; filename `<id>_cam<1-7>_<distance>.jpg`; the trailing digit is
**distance**, not frame index. `surveillance_cameras_distance_*` and
`surveillance_cameras_IR_cam8` are byte-identical duplicates and must never be used as extra data.
Chance Rank-1 = `1/130 = 0.77%`.

**Original Images** (`Original Images/Original Images`): 31 identities, 2,562 unconstrained photos,
double-nested path, 4 known duplicate pairs; use only for robustness/demo, not headline metrics.

**Protocols**: A = closed-set 1:N Rank-k/CMC; B = 1:1 verification (AUC, EER, TAR@FAR at 10%/1%/0.1%,
AP, best F1); C = open-set DIR@FAR (still open upstream); D = ablations (alignment source, upscaling,
quality buckets, IR vs visible). AP is not comparable to AUC at 0.77% base rate — compare AP only
between models.

**Metric validation**: verification code was checked against closed-form Gaussian cases
(d = 1 → AUC 0.7611 vs theory 0.7602; EER 0.3082 vs 0.3085).

**Rank-1 baseline (mean over cameras, chance 0.77%)**:

| model | d1 | d2 | d3 | IR |
|---|---:|---:|---:|---:|
| `adaface_ir101` | 79.5% | 95.9% | 99.9% | 100.0% |
| `arcface_buffalo_l` | 78.1% | 95.5% | 99.6% | 100.0% |
| `arcface_w600k_mbf` | 60.3% | 91.3% | 98.0% | 100.0% |
| `magface_ir101` | 51.9% | 85.8% | 97.9% | 100.0% |
| `facenet_vggface2` | 19.2% | 59.2% | 88.2% | 93.8% |
| `facenet_casia` | 11.1% | 38.9% | 66.6% | 93.1% |

**Verification d1 (positive base rate 0.77%)**:

| model | AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% | FAR@TAR=99% | AP | best F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `adaface_ir101` | 0.9842 | 6.6% | 83.2% | 65.0% | 29.8% | 0.777 | 73.3% |
| `arcface_buffalo_l` | 0.9768 | 7.8% | 78.6% | 62.2% | 41.9% | 0.745 | 71.4% |
| `arcface_w600k_mbf` | 0.9572 | 11.2% | 64.3% | 43.5% | 55.2% | 0.574 | 56.7% |
| `magface_ir101` | 0.9197 | 16.1% | 56.2% | 37.1% | 76.9% | 0.486 | 51.0% |

At d3/IR, `arcface_buffalo_l` reaches AUC 0.9999/1.0000 and TAR@FAR=0.1% of 98.0%/100%.
MagFace’s weakness was **not** channel order (RGB ablation only +1.3 Rank-1): its feature norm
halves at d1 (27.9 gallery → 12.7 probe), so cosine direction degrades.

**Detector benchmark (320 px short side, GT box margin 0.76 measured, chance 0.77%)**:

| detector | recall@.5 d1 | centre-hit d1 | NME d1 | ms/img | wild det rate |
|---|---:|---:|---:|---:|---:|
| `scrfd_10g` | 97.5% | 97.8% | 9.8% | 74 | 100% |
| `blazeface` | 97.8% | 99.8% | 16.9% | 3 | 98.5% |
| `scrfd_500m` | 91.0% | 91.3% | 10.8% | 11 | 100% |
| `haar` | 90.7% | 90.8% | n/a | 21 | 93.6% |
| `mtcnn` | 86.9% | 87.4% | 11.0% | 57 | 100% |
| `yunet` | 82.1% | 82.1% | 14.7% | 11 | 100% |

Downstream Rank-1 with `arcface_buffalo_l` confirmation:

| detector | d1 | d2 | d3 | IR | AUC d1 |
|---|---:|---:|---:|---:|---:|
| `scrfd_10g` | 74.84% | 94.73% | 99.78% | 100% | 0.9771 |
| `scrfd_500m` | 71.21% | 95.16% | 99.12% | 100% | 0.9804 |
| GT landmarks | 78.13% | 95.49% | 99.56% | 100% | 0.9768 |

Coverage, not crop quality, separates the mid-field: `yunet` covers only 81.5% of d1 probes, so
`rank1_all` collapses to 52.86% even though `rank1_covered` is 64.82%. BlazeFace finds faces but
localises poorly (NME 16.9%). At d1 with R50, supplied GT landmarks beat `scrfd_10g` by 3.30 points
(p = 0.0021); with mbf the sign flips (+2.09 for detector, p = 0.11). Always use paired `compare`
before quoting a detector gap. Detection costs 0–3.3 points at d1 and ≤0.8 at d2/d3.

**Known gotchas to preserve**: `all.txt` has a trailing blank line; cropped mugshots have landmarks,
original mugshots and rotations do not; InsightFace expects RGB, AdaFace/MagFace BGR; TorchScript
`view` rejects non-contiguous tensors; OpenCV 5 removed Caffe SSD importer; MediaPipe 1.2.3 has no
`mp.solutions` (use `mediapipe.tasks.python.vision`, confidence in `categories[0].score`,
keypoints normalised); YuNet/BlazeFace already return eyes in image-left/right order — swapping
them raises NME from ~6% to ~55% of IOD.

---

## 6. SQLite schema (shared DB, `tenant_id` everywhere)

```sql
CREATE TABLE tenants (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    jwt_claim     TEXT NOT NULL,
    gallery_version INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE identities (
    id                 TEXT PRIMARY KEY,
    tenant_id          TEXT NOT NULL REFERENCES tenants(id),
    student_id         TEXT NOT NULL,
    name               TEXT NOT NULL,
    sha256             TEXT NOT NULL,          -- image hash from client side
    embedding_sha256   TEXT NOT NULL,          -- hash of float32 vector bytes
    model_id           TEXT NOT NULL,
    dim                INTEGER NOT NULL,
    preprocess_signature TEXT NOT NULL,
    embedding          BLOB NOT NULL,          -- little-endian float32, 2048 bytes for 512-d
    enrolled_at        TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(tenant_id, student_id),
    UNIQUE(tenant_id, sha256),
    UNIQUE(tenant_id, embedding_sha256)
);

CREATE TABLE events (
    id            TEXT PRIMARY KEY,
    tenant_id     TEXT NOT NULL REFERENCES tenants(id),
    identity_id   TEXT,                        -- NULL => decision='unknown'
    decision      TEXT NOT NULL,               -- 'known' | 'unknown'
    similarity    REAL,
    threshold     REAL,
    model_id      TEXT NOT NULL,
    detector_id   TEXT,                        -- reported by client side, informational
    sha256        TEXT,
    camera_id     TEXT,
    captured_at   TEXT,
    latency_ms    REAL,                        -- local-service-reported if provided
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE webhook_deliveries (
    id            TEXT PRIMARY KEY,
    event_id      TEXT NOT NULL REFERENCES events(id),
    target_url    TEXT NOT NULL,
    status        TEXT NOT NULL,               -- pending | delivered | failed
    attempts      INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP,
    delivered_at  TEXT
);

CREATE INDEX idx_identities_tenant ON identities(tenant_id);
CREATE INDEX idx_events_tenant_time ON events(tenant_id, created_at);
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
```

---

## 7. API contract

There are two distinct HTTP surfaces; do not confuse them.

### 7.0 Client-side API (`client_side/`, loopback only)

No JWT and no tenant. The Tkinter UI normally calls the pipeline **in-process**
(`infer_frame(bgr, ...) -> InferResult`) with numpy arrays; the HTTP surface below exists for
tooling, tests and other local Python clients. Bind to `127.0.0.1` only.

`GET http://127.0.0.1:8765/health` → `{"status":"ok","detector":"scrfd_500m","embedder":"arcface_buffalo_l"}`

`GET http://127.0.0.1:8765/v1/models` → detector/embedder specs, `dim`, `preprocess_signature`,
`short_side`, `threshold` (informational — the central backend is authoritative).

`POST http://127.0.0.1:8765/v1/infer`
```json
{
  "image_base64": "<jpeg or png bytes, base64>",
  "detector_id": "scrfd_500m",
  "embedder_id": "arcface_buffalo_l",
  "short_side": 320
}
```
`200`:
```json
{
  "model_id": "arcface_buffalo_l",
  "dim": 512,
  "preprocess_signature": "arcface_112_rgb_mean127.5_std127.5_v1",
  "embedding": [0.012, -0.031, 0.004],
  "embedding_sha256": "<sha256 of little-endian float32 bytes>",
  "aligned_crop_base64": "<jpeg bytes, base64; Tkinter decodes to PIL/PhotoImage>",
  "detection": {"box": [x1,y1,x2,y2], "landmarks": [[x,y], ...], "score": 0.98},
  "detector_id": "scrfd_500m",
  "latency_ms": 212.4
}
```
`POST http://127.0.0.1:8765/v1/cache/lookup` → local SQLite cache hit/miss for a probe embedding.
`POST http://127.0.0.1:8765/v1/cache/clear` → `{"cleared": <row count>}` (used by the UI button).

`422` on unreadable frame or no face; `503` if a model file is missing. The aligned crop is
generated here, never by the central backend.

### 7.1 Central backend API (`backend`)

Auth on every route except `/health`: `Authorization: Bearer <JWT>`. `tenant_id` is read **only**
from the token claim; any `tenant_id` in body/query is ignored or rejected.

### `POST /v1/enroll`
Body (JSON):
```json
{
  "name": "Aarav Sharma",
  "student_id": "SUTRAM-001",
  "model_id": "arcface_buffalo_l",
  "dim": 512,
  "preprocess_signature": "arcface_112_rgb_mean127.5_std127.5_v1",
  "sha256": "<image sha256>",
  "embedding": [0.012, -0.031, 0.004]
}
```
Validation: `dim == EXPECTED_DIM`, `model_id == ACTIVE_EMBEDDER`, `signature` matches, vector is
finite and L2-normalized within tolerance. Store BLOB, bump `gallery_version`.
`200` → `{identity_id, student_id, gallery_version}`.
`409` on duplicate `student_id`/`sha256`/`embedding_sha256`; `422` on bad vector.

### `POST /v1/identify`
Body (JSON):
```json
{
  "model_id": "arcface_buffalo_l",
  "dim": 512,
  "preprocess_signature": "arcface_112_rgb_mean127.5_std127.5_v1",
  "embedding": [0.010, -0.028, 0.006],
  "sha256": "<optional image hash>",
  "detector_id": "scrfd_500m",
  "camera_id": "cam-entrance-1",
  "captured_at": "2026-11-25T09:12:33Z",
  "latency_ms": 212.4
}
```
`200`:
```json
{
  "decision": "known",
  "identity_id": "...",
  "student_id": "SUTRAM-001",
  "name": "Aarav Sharma",
  "similarity": 0.83,
  "threshold": 0.42,
  "gallery_version": 17,
  "event_id": "...",
  "webhook_queued": true,
  "chance_level": "1/130"
}
```
Unknown → identity fields `null`, decision `"unknown"`, webhook still queued.
No crop field — the crop comes from the local client inference API (§7.0), not this server.

### Other routes
- `GET /health` → `{"status":"ok","gallery_version":17}`
- `GET /v1/models` → expected embedder spec + dim + threshold
- `GET /v1/gallery/version` → `{gallery_version}`
- `GET /v1/events?limit=50` → tenant-scoped recent events
- `GET /v1/webhook/status?event_id=...` → delivery status (optional)

---

## 8. CORS (fix proactively)

Use FastAPI `CORSMiddleware` with an explicit allowlist, not `*`:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_allow_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Camera-Id", "X-Capture-Ts"],
    expose_headers=["X-Gallery-Version"],
    max_age=600,
)
```

Rules:
- Central backend: include only the exact origins of real HTTP callers. There is no browser UI
  now, but external integrations may still call the API; keep the allowlist explicit.
- The client-side service keeps the same middleware with an explicit `CLIENT_CORS_ALLOW_ORIGINS`
  allowlist. It serves no JWT routes and has no browser consumer, so CORS is hardening only;
  `Content-Type` and `OPTIONS` are still allowed for local tooling.
- `allow_credentials=True` forbids wildcard origin — keep explicit origins.
- `Authorization` must be in `allow_headers` on the central backend or a JWT client's preflight
  fails.
- Middleware answers `OPTIONS` preflight; do not add a custom OPTIONS route that shadows it.
- If a caller reads any custom response header, add it to `expose_headers`.
- If CORS still fails: confirm the request origin matches exactly (scheme + host + port), and
  confirm middleware is added before routers.

---

## 9. Webhook

`WEBHOOK_URL` will be supplied later. Until then, log the payload and mark delivery `pending`
or skip with a clear startup warning.

- After the event row is committed, enqueue delivery; do not block the identification response
  on a slow endpoint.
- `POST` JSON with headers:
  - `Content-Type: application/json`
  - `X-Event-Id: <event_id>`
  - `X-Signature: sha256=<HMAC_SHA256(body, WEBHOOK_SECRET)>` when secret is configured
- Payload:
```json
{
  "event_id": "...",
  "tenant_id": "sutram-main",
  "decision": "known",
  "identity": {"student_id": "SUTRAM-001", "name": "Aarav Sharma"},
  "similarity": 0.83,
  "threshold": 0.42,
  "model_id": "arcface_buffalo_l",
  "camera_id": "cam-entrance-1",
  "captured_at": "2026-11-25T09:12:33Z",
  "timestamp": "2026-11-25T09:12:34Z"
}
```
- Retry with exponential backoff up to `WEBHOOK_MAX_RETRIES`; record attempts and last error in
  `webhook_deliveries`. Unknown identities are also delivered (useful for audit).
- Never include the raw embedding in the webhook payload.

---

## 10. Repository layout

```
ncode_sutram_face_recognition/
├── AGENTS.md
├── backend/                       # central server: embeddings in, identity out
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py               # FastAPI app, CORS, startup gallery load
│   │   ├── config.py
│   │   ├── source_ref.py         # optional read-only cvfr_dataset bridge (§15)
│   │   ├── auth/jwt.py
│   │   ├── api/routes.py
│   │   ├── db/sqlite.py          # schema, WAL, BLOB helpers, gallery loader
│   │   ├── recognition/
│   │   │   ├── validate.py       # embedding/dim/signature checks
│   │   │   └── identify.py       # cosine search + threshold
│   │   ├── webhook/dispatcher.py
│   │   └── eval/                 # offline reports using inherited metrics
│   ├── data/                     # sqlite file, git-ignored
│   └── tests/
└── client_side/                  # Python 3.11 only; installed on each kiosk
    ├── requirements.txt
    ├── scripts/copy_models.py    # read-only copy from cvfr_dataset/weights
    ├── app/                      # part 2: local inference service + cache + API client
    │   ├── main.py               # FastAPI app, loopback bind, CORS allowlist
    │   ├── config.py
    │   ├── pipeline.py           # in-process infer_frame(bgr, ...) -> InferResult
    │   ├── api/routes.py         # /health, /v1/models, /v1/infer, /v1/cache/*
    │   ├── cache/embedding_cache.py
    │   ├── client.py             # httpx central-backend client (JWT header)
    │   └── vision/
    │       ├── detector.py       # SCRFD decode via ONNX Runtime
    │       ├── embedder.py       # ArcFace R50 embed + L2 normalize
    │       ├── align.py          # 5-point similarity transform to 112x112
    │       ├── spec.py
    │       └── registry.py
    ├── ui/desktop.py             # part 1: Tkinter Enrol/Identify UI + clear button
    ├── models/                   # ONNX files, git-ignored, installed per client
    ├── data/                     # cache.sqlite3, git-ignored
    └── tests/
```

---

## 11. Client-side UI (Python/Tkinter, minimal)

- Built with `tkinter` + `ttk` only — no React, no browser, no JavaScript.
- **Enrol tab**: file/camera input, `name`, `student_id`, submit → in-process `infer_frame` →
  `httpx` enrol request to the central backend.
- **Identify tab**: camera/upload → capture frame → `infer_frame` → local SQLite cache check →
  optional identify request → show `name` or `UNKNOWN`, similarity, threshold, latency, and the
  **aligned crop returned by the pipeline** (PIL → `ImageTk.PhotoImage`).
- **Clear recognition cache button**: deletes SQLite rows + in-memory matrix, shows a message box.
- **Service status**: shows whether the local inference service is reachable (`GET /health`) when
  the loopback HTTP transport is running.
- `CENTRAL_API_URL` and `CLIENT_JWT` env vars; JWT supplied by the existing auth layer and
  attached as Bearer only to central-backend calls.

---

## 12. Commands

```powershell
# central backend (server)
py -3.11 -m venv backend\.venv311
backend\.venv311\Scripts\pip install -r backend\requirements.txt
backend\.venv311\Scripts\uvicorn app.main:app --app-dir backend --reload --port 8000

# client side (Python 3.11 only; Tkinter UI + local inference service)
py -3.11 -m venv client_side\.venv311
client_side\.venv311\Scripts\pip install -r client_side\requirements.txt
client_side\.venv311\Scripts\python client_side\scripts\copy_models.py

# visible Tkinter UI (calls the pipeline in-process)
client_side\.venv311\Scripts\python client_side\ui\desktop.py

# optional loopback HTTP service for tooling/tests
client_side\.venv311\Scripts\uvicorn app.main:app --app-dir client_side --reload --host 127.0.0.1 --port 8765

# offline checks
backend\.venv311\Scripts\python -m app.eval.report --embedder arcface_buffalo_l
backend\.venv311\Scripts\python -m pytest backend\tests -q
client_side\.venv311\Scripts\python -m pytest client_side\tests -q

# optional: inspect the read-only benchmark reference (see §15)
$env:PYTHONPATH = "backend"
backend\.venv311\Scripts\python -m app.source_ref
```

---

## 13. Milestones

- **M1** Client-side vision pipeline (Python 3.11): SCRFD-500M + ArcFace via ONNX Runtime CPU,
  5-point alignment, `infer_frame` returning embedding + aligned crop.
- **M2** Central backend embedding ingestion, SQLite BLOB gallery, tenant/JWT, dedupe, gallery version.
- **M3** Identification, threshold decision, event storage, webhook enqueue/retry.
- **M4** Tkinter client UI + local SQLite cache + clear button + crop rendering from the pipeline.
- **M5** CORS/auth hardening on both HTTP surfaces, image-size/payload caps, client latency
  benchmark on target kiosks.
- **M6** Threshold recalibration on tenant data + offline verification reports.
- **M7** Plug in the real `WEBHOOK_URL` and secret when provided.

---

## 14. Open assumptions

- Webhook URL and secret are not supplied yet; placeholder config only.
- Client-machine latency is not measured; benchmark CPU numbers must not be quoted as kiosk numbers.
- Threshold `0.42` is a starting placeholder from the FAR=0.1% discussion; recalibrate before use.
- Original images are not retained by the central backend; the local pipeline sees a frame only
  for the duration of one `infer_frame` call and returns the aligned crop to the Tkinter UI.
- Multi-process/kiosk cache coherence relies on `gallery_version` polling with TTL.
- If an existing client UI is integrated later, the JSON contracts in §7 are the stable boundary.
- The benchmark reference in §15 is optional; if it is absent, the numbers in §5.1 are the
  authoritative snapshot and no runtime behaviour changes.
- Each client machine runs its own Python 3.11 client-side app; it is not a shared server.

---

## 15. Read-only reference to `cvfr_dataset` (optional)

`cvfr_dataset` stays a **separate project**. This repo never imports, executes or writes to it.
When it is present, a small allowlist of generated text artefacts may be read for offline work
only — M6 threshold calibration, verification reports and model-spec checks. The only binary
assets taken from it are the two ONNX models, copied once at client install time (below):

```text
CVFR_DATASET_PATH=C:\Users\dell\Desktop\cvfr_dataset   # default; override if the folder moves
```

- All access goes through `backend/app/source_ref.py`. Every path is resolved inside the
  configured root, checked against a fixed allowlist, and opened read-only (`open(..., "r")`).
- Allowed: `manifests/scface.csv`, `archive/SCface_database/all.txt`, `src/models/spec.py` and
  `src/models/registry.py` (as **text only**), and generated `results/` tables (`*.csv`,
  `*.md`, `*.json`, including `results/detection/`).
- Runtime reads (central backend or local inference service) never touch raw dataset images,
  model weights or Python code from that tree, and never write/delete/mkdir there. The single
  exception is the explicit install-time `client_side/scripts/copy_models.py`, which copies
  `weights/det_500m.onnx` and `weights/w600k_r50.onnx` into `client_side/models/`; the source is
  opened read-only and is never modified.
- The central backend still never sees pixels. The client-side pipeline sees a frame only for the
  duration of one `infer_frame` call and returns the aligned crop to the Tkinter UI.
- The bridge is **not** on the request path. No identification decision, cache lookup or
  webhook payload depends on it. If the source project is missing, the service behaves exactly
  as documented above.
- An explicitly configured `CVFR_DATASET_PATH` that does not exist is a hard error (fail
  loudly). With the default path absent, `source_root()` returns `None` and callers fall back
  to the constants recorded in §5.1.
- Even when reading manifests, never treat `surveillance_cameras_distance_*` or
  `surveillance_cameras_IR_cam8` as extra data — they are byte-identical duplicates.
