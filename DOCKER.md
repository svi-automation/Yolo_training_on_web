# Running VisionForge in Docker (GPU)

The container runs the app from source in a normal venv — no PyInstaller — so it avoids
the DLL-bundling problems the `.exe` hit. CUDA comes from the host driver through the
NVIDIA Container Toolkit.

## Prerequisites (host)

- NVIDIA GPU + driver (the RTX PRO 6000 / driver 596.72 is fine).
- Docker + **NVIDIA Container Toolkit**. Verify the GPU is visible to containers:
  ```
  docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
  ```

## Build & run

```bash
docker compose up -d --build
docker compose logs -f          # the first-run admin password is printed here, once
```
Open `http://localhost:8842`, sign in as `admin` with that password, change it from the
Users page.

## Deploy to another machine via a private registry

Build once, run anywhere — the target needs no source code, only Docker + the NVIDIA
toolkit + a `./data` folder.

**On the build machine** (tag under your registry name, then push):
```bash
export VF_IMAGE=<dockerhub-user>/visionforge:latest   # Windows PowerShell: $env:VF_IMAGE="..."
docker login -u <dockerhub-user>                      # paste a Personal Access Token as the password
docker compose build
docker compose push
```
Create the repo on Docker Hub as **Private** first (free tier includes one). For unlimited
private repos, GitHub Container Registry (`ghcr.io/<user>/visionforge`) works the same way.

**On the target machine** (only `docker-compose.deploy.yml` + `./data` are needed):
```bash
export VF_IMAGE=<dockerhub-user>/visionforge:latest
docker login -u <dockerhub-user>                      # a private image needs login to pull
docker compose -f docker-compose.deploy.yml pull
docker compose -f docker-compose.deploy.yml up -d
docker compose -f docker-compose.deploy.yml logs -f   # first-run admin password prints here
```
`docker-compose.deploy.yml` has no `build:` and mounts only `./data`, so it runs purely
from the pulled image.

**Offline alternative** (no registry — copy a tar):
```bash
# build machine
docker compose build
docker save visionforge:latest | gzip > visionforge-image.tar.gz
# copy the file across, then on the target:
docker load -i visionforge-image.tar.gz
VF_IMAGE=visionforge:latest docker compose -f docker-compose.deploy.yml up -d
```

The image is large (torch + paddle + cuDNN, several GB); the first push/pull is slow but
later ones only move changed layers.

## Where data lives

Everything is on the host under `./data` (bind-mounted to `/app/data`):
- `data/images`, `data/annotations`, `data/datasets`, `data/models`
- `data/visionforge.db` (the SQLite DB — set via `DATABASE_URL` in `docker-compose.yml`)

Replacing/rebuilding the container keeps all of it. Nothing user-generated is baked into
the image.

## Moving existing projects in

The DB stores **absolute paths** (e.g. `D:\VisionForge\data\images\...`) which do not
resolve under `/app/data`. The SQLite *file* itself is cross-platform, so you can bring the
whole install over and just rewrite those path strings. Two ways:

### Option A — reuse the entire `data/` folder + DB (best for many projects)

1. Copy the old install's **`data/` folder** next to `docker-compose.yml` on the host (so
   it becomes `./data`). Make sure the old **`visionforge.db`** sits at
   `./data/visionforge.db` (that is where `DATABASE_URL` points).
   - If your old DB was at the exe root (next to `VisionForge.exe`, not inside `data/`),
     move it into `./data/visionforge.db`.
2. `docker compose up -d`. **The path rewrite is automatic** — the container entrypoint runs
   `migrate_db_paths.py` on every start before the app. It anchors on the `data` folder
   segment (so it works no matter where the old exe lived), converts `\` to `/`, and writes a
   timestamped `.bak-*` backup the first time it changes anything. It is idempotent: once the
   paths are under `/app/data` it does nothing on later boots (no backup spam). All projects,
   images, annotations and past runs come across.

To preview the rewrite without starting the app, run it by hand (optional):
```bash
docker compose run --rm visionforge \
    /opt/venv/bin/python migrate_db_paths.py /app/data/visionforge.db --dry-run
```

### Option B — export/import per project (clean slate, no old DB)

1. On the old machine, export each project: Projects page → **⬇ .vfproj**.
2. Start the container fresh, then Projects → **⬆ Import .vfproj**. Import rewrites paths to
   the container's `./data` on the way in.

## GPU / OCR notes

- **YOLO training/inference** use torch `cu128` (has `sm_120`, so Blackwell works). Check
  `http://localhost:8842/api/training/gpu-info` — `cuda_available` should be `true` and
  `arch_list` should include `sm_120`. That endpoint also reports `nvidia_smi` and
  `cuda_init_error` if something is off.
- **OCR (Paddle) training/export** run in the second venv `/opt/venv-paddle`
  (`PADDLE_PYTHON_EXE`). paddle wants CUDA 12.0 / cuDNN 8, so that pair is pip-installed
  into its venv and put on `LD_LIBRARY_PATH` by `backend/core/paddle_env.py` — the base
  image's cuDNN 9 is left to torch.
- **OCR GPU on Blackwell (RTX 50 / RTX PRO 6000):** the sidecar uses
  `paddlepaddle-gpu==3.2.2` from the **CUDA 12.9** Linux index, which **does** carry `sm_120`
  kernels — so OCR GPU training works on Blackwell here (unlike the Windows .exe, which is
  stuck on paddle 2.6.1 because no `sm_120` wheel exists for Windows). Verified on Linux that
  PaddleOCR's classic `tools/train.py` (SVTR_LCNet) trains unchanged under paddle 3.2.2 on
  both CPU and GPU. This Linux/Docker path is the *only* way to get OCR GPU on Blackwell.
- First YOLO training **downloads the base model weight** (e.g. `yolo26n.pt`) unless you
  place weights in `./data/models/pretrained/` on the host beforehand. Set
  `YOLO_OFFLINE=true` in compose only if you have pre-placed them.

## Not available in the container

- The **desktop LabelMe launcher** (Annotate → "Launch LabelMe") needs a GUI and does not
  work headless. Use the **web annotator** instead — it has full functionality.

## Adjusting if the Paddle build fails

`paddlepaddle-gpu==2.6.1.post120` is pulled from the Linux wheel index in the Dockerfile.
If that exact build/Python combo is unavailable, relax the pin in `requirements-paddle.txt`
to `paddlepaddle-gpu==2.6.1` (still CUDA 12.0). OCR is the only feature affected;
everything else builds independently.
