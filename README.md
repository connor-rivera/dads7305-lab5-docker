# DADS 7305 Lab 5: Docker: Train, Hand Off and Serve an Iris Classifier

[![Build and smoke test](https://github.com/connor-rivera/dads7305-lab5-docker/actions/workflows/docker.yml/badge.svg)](https://github.com/connor-rivera/dads7305-lab5-docker/actions/workflows/docker.yml)

A small machine-learning service that runs entirely in Docker. One container **trains** an Iris flower classifier and hands the model to a second container through a shared volume. The second container **serves** predictions on a web page and a JSON API. A third container **smoke-tests** the running server. Docker Compose starts them in order, and each one waits until the one before it is ready. GitHub Actions runs the same steps on every push.

This project is based on Prof. Ramin Mohammadi's [MLOps Docker_Labs/Lab2](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs/Lab2). The changes I made to it are listed in [Changes from the original lab](#changes-from-the-original-lab).

**Author:** Connor Rivera · DADS 7305 Machine Learning Operations · Fall 2026

## How it works

```
docker compose up
        │
        ▼
 trainer ──── writes iris.tflite ───► [ models volume ] ───► serving (read-only)
 (exits 0 if the                                              │ http://localhost
  model passes)                                               │ waits until /health = OK
                                                              ▼
                                                         smoke-test
                                                      (5 checks, exits 0 or 1)
```

| Service | Image | What it does | Starts when |
|---|---|---|---|
| `trainer` | `iris-lab5-train` (Dockerfile stage `train`) | Trains the model, checks it, writes `iris.tflite` to the `models` volume, then exits | Right away |
| `serving` | `iris-lab5-serve` (Dockerfile stage `serve`) | Runs the web page and API on port 80 with gunicorn, using the model from the volume | `trainer` has **exited with code 0** |
| `smoke-test` | `python:3.11-slim` | Calls the API: `/health`, one flower of each species, and one bad request | `serving` is **healthy** |

The `Dockerfile` has two stages. The **train** stage installs TensorFlow, trains the model and converts it to a small `.tflite` file. The **serve** stage gets *only* that file. It runs the model with [LiteRT](https://ai.google.dev/edge/litert) (formerly TensorFlow Lite), a small runtime that can run a model but not train one. TensorFlow is not in the serving image at all.

## Changes from the original lab

### What was wrong with the original

I ran the original lab unchanged first (commit `a054063`). It had these problems:

1. **The web page could not be reached.** Flask listened on port **4000**, but the Dockerfile and Compose published port **80**. Opening http://localhost gave a blank page (connection reset).
2. **Predictions were mostly wrong.** Training scaled the inputs with a `StandardScaler`, but the scaler was never saved. The server sent raw centimetre values to a model trained on scaled values. I ran the original training script 6 times and fed each model raw values from the test set, as the server does: accuracy was 33–63%, and in 5 of the 6 runs the model put almost every flower into a single species (usually Virginica).
3. **Compose ignored the Dockerfile.** Both containers started from a bare `python:3.10-slim` image and **pip-installed TensorFlow every time they started**. The model was passed between them with shell `cp` commands.
4. **Editing the code reinstalled TensorFlow.** The Dockerfile copied `main.py` *before* `pip install`, so any code change threw away Docker's cached install.
5. **It ran as root, used Flask's debug server, and had no healthcheck.** Docker had no way to know whether the server was working.
6. **Nothing was pinned** except TensorFlow 2.15, so two builds could install different package versions.

### What I changed

| # | Change | Files | What it does |
|---|---|---|---|
| 1 | **Two pinned requirement files** and a `.dockerignore` | `requirements-train.txt`, `requirements-serve.txt`, `.dockerignore` | Each stage installs only what it needs, at fixed versions. `.dockerignore` keeps local files (including any locally trained model) out of the images. |
| 2 | **Scaling inside the model** | `src/model_training.py` | A Keras `Normalization` layer replaces the `StandardScaler`, so the scaling is saved inside the model file and can't be skipped. This fixes the scaling bug. |
| 3 | **Quality gate during the build** | `src/model_training.py`, `Dockerfile` | Training uses separate train/validation/test splits, a fixed seed and early stopping. If test accuracy is below 0.90 (`MIN_TEST_ACC`), the script exits with code 1, so `docker build` fails and **no image is made**. |
| 4 | **Smaller serving runtime (LiteRT)** | `src/model_training.py`, `src/main.py`, `Dockerfile` | Training also exports `iris.tflite`, checks that it gives the same answer as the Keras model on every test row, and checks that raw cm values for a known Setosa come back as Setosa. Only that file is copied into the serving image. |
| 5 | **Server fixes** | `src/main.py` | Port 8080 (mapped to 80 on your computer). `/` now shows the prediction form (it was a welcome message). A `/health` endpoint. `/predict` takes JSON or form input, returns a `confidence` with the species, and rejects bad input with a `400` error. gunicorn instead of the Flask debug server. |
| 6 | **Dockerfile rebuilt** | `Dockerfile` | `python:3.11-slim` base, dependencies installed before the code is copied (so code edits rebuild in under a second), a non-root `app` user, and a `HEALTHCHECK` that calls `/health` every 10 seconds |
| 7 | **Compose rebuilt** | `docker-compose.yml` | Builds from the Dockerfile instead of installing at start-up. Trainer → volume → server, using `depends_on` conditions: the server starts only if training succeeds, and the smoke test starts only once the server is healthy. The volume is mounted **read-only** in the server. |
| 8 | **Smoke test** | `tests/smoke_test.py` | Checks `/health`, one flower of each species, and that a bad request gets a `400`. It uses only the Python standard library. |
| 9 | **CI** | `.github/workflows/docker.yml` | On every push and pull request, GitHub Actions builds both images, starts the stack, waits for healthy, runs the smoke test and prints the image size |
| 10 | **Housekeeping** | `Dockerfile`, `.gitignore`, `HOWTO` | Renamed `dockerfile` to the standard `Dockerfile`. Added a `.gitignore` so locally trained models aren't committed. Removed `HOWTO` (two out-of-date commands); this README replaces it. |

### Before and after (measured)

| | Original | After |
|---|---|---|
| Server reachable at http://localhost | No | Yes |
| Accuracy on the server's raw cm input | 33–63% over 6 runs | 93.3% on the held-out test set |
| Serving image size (original `dockerfile`) | 4.15 GB | **408 MB** |
| Rebuild after editing `main.py` (original `dockerfile`) | 180 s (reinstalls TensorFlow) | **0.8 s** |
| Server memory use while running | not measured | **78 MB** (about 1 GB when it served with full TensorFlow) |
| Runs as | root | `app` (non-root) |
| Healthcheck | none | healthy about 6 s after starting |
| Bad model can be served | Yes | No: the build or the trainer fails first |

Measured on an Apple Silicon Mac with Docker 29.8.2. The image size and rebuild time for the original come from building its `dockerfile` with `docker build`; its `docker-compose.yml` didn't use that file. The original accuracy runs used its training script unchanged, on TensorFlow 2.21 instead of 2.15. The "about 1 GB" memory figure is from a step in this lab that still served with full TensorFlow, before the switch to LiteRT.

## Project structure

```
.
├── .github/workflows/
│   └── docker.yml          # CI: build, start, wait for healthy, smoke test
├── src/
│   ├── model_training.py   # Trains, gates, exports iris.keras + iris.tflite
│   ├── main.py             # Flask app: /, /health, /predict (run by gunicorn)
│   ├── templates/
│   │   └── predict.html    # Web form (unchanged from the original)
│   └── statics/            # Flower images (unchanged from the original)
├── tests/
│   └── smoke_test.py       # End-to-end checks against a running server
├── Dockerfile              # Two stages: train, serve
├── docker-compose.yml      # trainer → volume → serving → smoke-test
├── requirements-train.txt  # Packages for the train stage
├── requirements-serve.txt  # Packages for the serve stage
├── .dockerignore
└── README.md
```

## What you need to install

| Software | Version tested | Notes |
|---|---|---|
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Docker 29.8.2, Compose v5.6.0 | Any recent version with `docker compose` (Compose v2 or newer) should work. The default memory setting is enough. |
| [Git](https://git-scm.com/downloads) | any | To download this repo. Already installed on most Macs. |
| A web browser | any | To use the prediction page |

You do **not** need Python, TensorFlow or Flask on your computer. They are installed inside the images:

| Inside the containers | Version |
|---|---|
| Python | 3.11 (`python:3.11-slim`) |
| TensorFlow / Keras (train image only) | 2.21.0 / 3.15.1 |
| scikit-learn (train image only) | 1.9.1 |
| LiteRT (`ai-edge-litert`) | 2.4.1 |
| NumPy | 2.4.6 |
| Flask / gunicorn (serve image only) | 3.1.3 / 27.0.1 |

Tested on macOS (Apple Silicon) and on GitHub's Ubuntu x86 runners.

**Windows users:** run the commands below in **WSL** (Windows Subsystem for Linux) or **Git Bash**. A few of them use `grep` and `$?`, which PowerShell doesn't have.

## Setup

**1. Download the repo and go into it**

```bash
git clone https://github.com/connor-rivera/dads7305-lab5-docker.git
cd dads7305-lab5-docker
```

**2. Make sure Docker Desktop is open and running.** Its window should say "Engine running". To check from the terminal:

```bash
docker info
```

This should print information about the Docker server, not an error.

## Running the lab

**1. Build the images and start the trainer and server**

```bash
docker compose up -d --build --wait serving
```

The first build downloads Python and TensorFlow (about 1 GB) and takes about 3–5 minutes. Later builds take a few seconds. The command finishes when the server is healthy. The last lines should be:

```
 Container lab5-trainer-1 Exited
 Container lab5-serving-1 Healthy
```

(The `lab5-` prefix is your folder name, so it may be different for you.)

**2. Check what the trainer did**

```bash
docker compose logs trainer | grep -E "Test accuracy|Saved /models"
```

```
trainer-1  | Test accuracy: 0.933
trainer-1  | Saved /models/iris.tflite (matches Keras, sanity check passed)
```

**3. Run the smoke test**

```bash
docker compose run --rm smoke-test
```

```
PASS GET /health
PASS predict Setosa (got Setosa)
PASS predict Versicolor (got Versicolor)
PASS predict Virginica (got Virginica)
PASS missing fields -> 400
0 failure(s)
```

Plain `docker compose up -d` also works. It starts all three services in order, including the smoke test, and `docker compose logs smoke-test` shows the result. Steps 1 and 3 do the same thing in two parts, so you can see each part finish.

**4. Use the web page:** open <http://localhost>, enter four measurements in cm and click **ANALYZE**. For example, `5.1, 3.5, 1.4, 0.2` gives **SETOSA** and `6.3, 3.3, 6.0, 2.5` gives **VIRGINICA**.

**5. Or call the API directly**

```bash
curl -X POST localhost/predict -H 'Content-Type: application/json' \
  -d '{"sepal_length":6.3,"sepal_width":3.3,"petal_length":6.0,"petal_width":2.5}'
```

```json
{"confidence":1.0,"predicted_class":"Virginica"}
```

A bad request gets an error and status `400`:

```bash
curl -i -X POST localhost/predict -H 'Content-Type: application/json' -d '{"sepal_length":5.1}'
```

```
HTTP/1.1 400 BAD REQUEST
...
{"error":"missing field: sepal_width"}
```

## What a successful run looks like

```bash
docker compose ps -a
```

| Service | Status |
|---|---|
| `trainer` | `Exited (0)`. It is a one-time job, so exiting is expected; `0` means success. |
| `serving` | `Up ... (healthy)`, with port `0.0.0.0:80->8080/tcp` |

Also:

- The smoke test prints 5 `PASS` lines and `0 failure(s)`.
- The CI badge at the top of this page is green, and the [Actions tab](https://github.com/connor-rivera/dads7305-lab5-docker/actions) shows the same output from a clean machine.

## Trying the safety checks

**The quality gate.** Run the trainer with a target it can't reach:

```bash
docker compose run --rm -e MIN_TEST_ACC=0.99 trainer; echo "exit=$?"
```

```
Test accuracy: 0.933
FAIL: below 0.99, model not saved
exit=1
```

Nothing is written to the volume, so the server keeps serving the last good model. During `docker build` the same check runs in the train stage, so a model below 0.90 stops the build.

**Retraining without rebuilding the server.** The server reads the model from the volume, so a new model only needs a retrain and a restart:

```bash
docker compose run --rm trainer
docker compose restart serving
```

**Check the server runs without root and without TensorFlow:**

```bash
docker compose exec serving whoami
docker compose exec serving python -c "import tensorflow"
```

The first prints `app`. The second fails with `ModuleNotFoundError: No module named 'tensorflow'`, which is expected.

## Stopping and cleaning up

```bash
docker compose down        # stop and remove the containers (keeps the model volume)
docker compose down -v     # also delete the model volume (next start retrains)
```

To remove the images as well: `docker rmi iris-lab5-train iris-lab5-serve`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Bind for 0.0.0.0:80 failed: port is already allocated` | Another program is using port 80. In `docker-compose.yml`, change `"80:8080"` to `"8000:8080"` and use http://localhost:8000. |
| `Cannot connect to the Docker daemon` | Docker Desktop isn't running. Open it and wait for "Engine running". |
| `dependency failed to start: container ... trainer ... exited (1)` | The model failed the quality gate or a check. Run `docker compose logs trainer` to see which one. |
| The page at http://localhost is blank | The server may still be starting. Run `docker compose ps`; wait until `serving` shows `(healthy)`. |
| `docker compose up --exit-code-from smoke-test` stops everything early | That flag stops every container as soon as *any* container exits, and the trainer exits on purpose. Use `up --wait` and then `run smoke-test`, as above. |

## Known limitations

- The **train** image is still large (about 2.6 GB) because it needs full TensorFlow. Only the serving image is small, which is the one you would deploy.
- Iris has 150 rows, so the test set has 30 flowers and the accuracy (0.933 = 28 of 30) moves in steps of about 3%. The 0.90 gate is a demonstration, not a tuned threshold.
- The server's input check (0–30 cm) only catches obviously wrong values; it doesn't detect flowers unlike anything in the training data.
- The trainer container runs as root, because it is a short job with no open ports. The serving container, which faces the network, runs as a non-root user.
