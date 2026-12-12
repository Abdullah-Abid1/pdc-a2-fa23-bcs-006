# PDC Assignment 2 — Food-101 multi-GPU training, containerized serving, Jenkins retraining

**Student:** Abdullah Abid (FA23-BCS-006) · CSC334 Parallel and Distributed Computing, Fall 2026

| Item | Value |
|---|---|
| Web app | `http://16.179.246.1:8000` (`GET /accuracy`, `POST /predict`) |
| Jenkins | `http://16.179.246.1:8080` (anonymous read) |
| Docker Hub | [`abdullah112211/fa23-bcs-006-food101`](https://hub.docker.com/r/abdullah112211/fa23-bcs-006-food101) |
| Kaggle kernel | `abdullahabid121/pdc-a2-fa23-bcs-006-train` (GPU T4 x2) |

## Layout

```
config/FA23-BCS-006.json   personal split config (seed 180011057)
split.py                   instructor's split script (unchanged)
train.txt / test.txt       my split: 70,700 / 20,200 image IDs (no images in this repo)
data/                      data batches pushed by the grader (data/batch_XX.csv: image_id,label)
kaggle/train.py            training script (Kaggle script kernel, ResNet-50, DDP on 2 GPUs)
kaggle/kernel-metadata.json
app/main.py                FastAPI service; reads model/model.pt and model/metrics.json
Dockerfile                 python:3.11-slim + CPU PyTorch + app + model
jenkins/build.sh           the Jenkins Freestyle "Execute shell" build step
```

## How it works

1. **Training (Kaggle, T4 x2).** `train.py` starts as a normal Python process, prints the GPU count, and
   re-launches itself with `torchrun` (one process per GPU, `DistributedDataParallel`, NCCL, mixed precision).
   * *First run* (checkpoint dataset has no `model.pt`): ImageNet-pretrained ResNet-50, 16 epochs on all of `train.txt`.
   * *Retrain* (checkpoint has `model.pt`): load it, 5 epochs on the new batch rows + 30,000 random `train.txt` images.
   * Top-1 accuracy is always measured on `test.txt`. The script writes `model.pt` and `metrics.json`.
2. **Serving.** The Docker image packages `model.pt` + `metrics.json`, so `/accuracy` always describes the served model.
3. **Jenkins (on push).** GitHub webhook → `jenkins/build.sh`: find the new `data/*.csv` in the last commit →
   new version of the private Kaggle data dataset → `kaggle kernels push --accelerator NvidiaTeslaT4` → poll
   (40 min timeout) → download outputs → **gate**: if new accuracy > `curl $APP_URL/accuracy`, upload the
   checkpoint, `docker build/push` `:latest` and `:build-N`, replace the container and print `model deployed`;
   otherwise print `model rejected`.

## Reproduce the split

```
python split.py config/FA23-BCS-006.json <food-101 folder with meta/ and images/> .
# train=70700 test=20200
```
