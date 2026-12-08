# Sheet metal inspection station

A local, CPU-based visual inspection system for measuring how lighting changes affect defect recall and reviewer workload. The baseline and PatchCore candidate inspect the same sequence. Each decision carries its model version, thresholds, heatmap, latency and eventual human verdict.

[Open the recorded fixture benchmark](docs/fixture-benchmark.html) to explore images, heatmaps and masks directly in a browser. The [engineering decision memo](docs/decision.md) explains the observed failure and release decision.

## Run the demo

From this directory on the prepared Mac:

```sh
./inspectctl demo
```

Open the loopback address printed by the command. A new station builds its synthetic images and models on first launch. The prepared station already has a completed run called `walkthrough`. Enter a fresh replay name to step through individual inspections. Stop the server with Ctrl-C.

For a fresh checkout, use Python 3.9 on an Apple Silicon Mac running macOS 14 or newer. Set up the environment once:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.lock
./inspectctl demo --headless
./inspectctl demo
```

The local requirements lock pins the environment used for the recorded benchmark. The default browser console works with those packages. To run the Streamlit review/evaluation interface and use OpenCV registration in newly trained baselines, install the UI extras:

```sh
.venv/bin/python -m pip install -r requirements-ui.txt
./inspectctl --home .inspection/opencv demo --ui streamlit
```

The fixture encoder is a seeded, untrained ResNet-18 trunk. It exercises feature extraction, coreset construction, nearest-neighbor scoring, and shadow release on CPU. Real-data PatchCore training requires the official ImageNet weights. Every bundle records its actual backend and encoder. Synthetic data are generated deterministically from source. No third-party images are distributed.

## Five-minute walkthrough

1. Start the demo and type a new replay name. Inspect 12 items. Open a pending item and compare the image to its anomaly overlay. Save a verdict, then find that item in History.
2. Inspect 12 more to finish the regular-light segment. Inspect another 12 to introduce the lighting shift. Observe the queue and compare shadows in diagnostics. Use the offline benchmark viewer for labeled examples and their ground truth.
3. Promote the shadow and inspect one more item. Check the active bundle ID. Roll back, inspect the next item and revisit the earlier decision. Historical decisions retain the original bundle. Promotion in this demo demonstrates the mechanism, independent of the evidence-based release recommendation.
4. Open the decision memo and the benchmark. Compare projected demand to the 500 available reviews per 10,000 parts. Start a new run when you need a clean timeline. Reusing a name resumes the existing sequence.

## Evaluate real Sheet Metal data

Obtain the Sheet Metal category under the terms on the [official MVTec AD 2 page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2). The dataset uses CC BY-NC-SA 4.0. Obtain the [official PyTorch ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) and keep the file locally. The importer accepts the category folder or its parent, and expects the official train/good, validation/good, test_public/good, test_public/bad and test_public/ground_truth/bad directories. Use a different station home for each dataset snapshot.

```sh
./inspectctl --home .inspection/metal prepare /path/to/sheet_metal
baseline=$(./inspectctl --home .inspection/metal train baseline)
candidate=$(./inspectctl --home .inspection/metal train patchcore --weights /path/to/resnet18-f37072fd.pth)
./inspectctl --home .inspection/metal release set --active "$baseline" --shadow "$candidate"
./inspectctl --home .inspection/metal evaluate
./inspectctl --home .inspection/metal replay --run trial-1 --hz 1
./inspectctl --home .inspection/metal demo
```

Preparation validates images and defective-item masks, checks dimensions, identifies byte-identical files across splits, and records counts and hashes. Training reads only train and validation images. Replay verifies image checksums and routes changed or unreadable input to review. Keep an unchanged copy of the dataset and model code with each release. For a revised dataset, run prepare in a fresh home.

## Read the outputs

| Output in the station home | Contents |
|---|---|
| `manifest.json` | Input paths, content hashes, split, lighting, labels and mask references |
| `bundles/<id>/` | Frozen artifacts, registration backend or encoder, input dimensions, thresholds, calibration sample size, manifest and code hashes |
| `station.db` | Release history, original and overlay previews, model scores, routes, processing times and human verdicts |
| `reports/benchmark.md` | Recall and false-flag counts, Wilson intervals, latency, projected demand, failure examples and release recommendation |
| `reports/viewer.html` | Portable offline report with a representative image from each observed lighting/label/route combination and masks where applicable |
| `reports/metrics.json` | Machine-readable per-item evidence, per-light measurements, paired latency and recommendation |

`inspectctl --home DIR release status` shows current versions. `release promote` atomically activates the shadow. `release rollback` restores the preceding active model. `release set --active ID` turns off shadow scoring. `replay --limit N` processes up to N additional items. `evaluate` uses temporary station storage to keep experiments out of the operator queue. It overwrites the latest benchmark report in that home.

## How a release is evaluated

At training time both models calibrate on good validation images. Values above the 97th percentile enter review and values above the 99th percentile enter priority review. Equal scores stay in the lower band. Both queues count against capacity. The same model bundle handles replay and evaluation through image decoding, scoring, evidence generation and SQLite persistence. Timing starts at input read and ends after the inspection commit. A separate timing update records elapsed milliseconds. An interrupted timing update can leave a durable decision with unavailable latency.

The test images are replayed in regular light first and then by lighting condition, with a stable order within each condition. We estimate production review demand as 0.005 × defect recall + 0.995 × good-item flag rate. The provisional selection rule requires at least 90% recall, at most 5% projected review demand, zero processing errors and p95 below one second overall and in every reported lighting group. Among eligible bundles, higher recall wins, with a baseline preference on ties. An actual release requires a representative independent pilot.

Run verification with:

```sh
.venv/bin/python -m unittest discover -s tests -v
./inspectctl demo --headless
```

The review queue is single-station SQLite storage and the server binds to loopback. Two operators attempting to adjudicate the same item cannot both save a verdict. Uncertain cases and input failures remain visible. Ground truth is available in evaluation artifacts and the Streamlit Evaluation tab.
