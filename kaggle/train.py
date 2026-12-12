"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-006), runs as a Kaggle script kernel on GPU T4 x2.

Modes (chosen automatically):
  * first run  - checkpoint dataset has no model.pt: fine-tune ImageNet ResNet-50 on all of train.txt
  * retrain    - checkpoint dataset has model.pt: load it, 5 more epochs on batch rows + 30,000 train.txt images
  * bench      - RUN["mode"] == "bench": time one epoch on 1 GPU and on 2 GPUs (for the Speedup section)

Multi-GPU: the kernel starts as plain `python train.py`; it re-launches itself with torchrun
(one process per GPU, DistributedDataParallel, NCCL).
Outputs in /kaggle/working: model.pt, metrics.json (read by the web app), bench.json (bench mode).
"""
# RUN is rewritten by the Jenkins build (jenkins/build.sh) before `kaggle kernels push`.
RUN = {"mode": "auto", "batch": "none", "model_version": "v1"}

import os, sys, json, time, random, subprocess
from pathlib import Path

STUDENT_ID = "FA23-BCS-006"
SEED = 180011057
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
INPUT = Path("/kaggle/input")
FIRST_EPOCHS, RETRAIN_EPOCHS, RETRAIN_SAMPLE = 16, 5, 30000
BATCH_PER_GPU = 64


def log(*a):
    if int(os.environ.get("RANK", "0")) == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def find(marker, must_have=None):
    """Locate a directory under /kaggle/input that contains `marker` (Kaggle mount paths vary)."""
    for root, dirs, files in os.walk(INPUT, followlinks=True):
        if (marker in files or marker in dirs) and Path(root).name != "meta" or (marker == "classes.txt" and marker in files):
            if must_have is None or (Path(root) / must_have).exists():
                return Path(root)
        dirs[:] = [d for d in dirs if d != "images"]          # don't walk 101k images
    return None


# ----------------------------------------------------------------------------------------------
# launcher (plain python process)
# ----------------------------------------------------------------------------------------------
def launcher():
    import torch
    n = torch.cuda.device_count()
    print(f"GPU count: {n}", flush=True)
    for i in range(n):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
    print("RUN =", RUN, flush=True)
    if n == 0:
        sys.exit("ERROR: no GPU visible - enable GPU T4 x2 for this kernel")
    me = os.path.abspath(__file__)
    runs = [1, n] if RUN.get("mode") == "bench" else [n]
    for k in runs:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={k}", me, "--worker"]
        print("launch:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    if RUN.get("mode") == "bench":
        b1 = json.loads((OUT / "bench_1gpu.json").read_text())
        b2 = json.loads((OUT / f"bench_{n}gpu.json").read_text())
        res = {"epoch_seconds_1gpu": b1["epoch_seconds"], f"epoch_seconds_{n}gpu": b2["epoch_seconds"],
               "speedup": round(b1["epoch_seconds"] / b2["epoch_seconds"], 3), "images_per_epoch": b1["images"]}
        (OUT / "bench.json").write_text(json.dumps(res, indent=2))
        print("BENCH RESULT:", json.dumps(res), flush=True)
    else:
        print("metrics.json:", (OUT / "metrics.json").read_text(), flush=True)


# ----------------------------------------------------------------------------------------------
# worker (one process per GPU, started by torchrun)
# ----------------------------------------------------------------------------------------------
def worker():
    import torch, torch.nn as nn, torch.distributed as dist
    from torch.utils.data import Dataset, DataLoader
    from torch.utils.data.distributed import DistributedSampler
    from torchvision import models, transforms
    from PIL import Image

    t_start = time.time()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.backends.cudnn.benchmark = True

    food = find("classes.txt")                     # .../meta
    food = food.parent
    images = food / "images"
    if not images.exists():                        # images/ may sit next to meta/ one level up
        images = find("images", must_have=None)
        images = images / "images" if images else None
    data = find("train.txt", must_have="test.txt")   # our split (Food-101's own meta/ is skipped)
    ckpt_dir = find("model.pt")
    log(f"food-101 meta: {food/'meta'} | images: {images} | split/batches: {data} | checkpoint: {ckpt_dir}")
    assert images and images.exists(), "Food-101 images/ not found"
    assert data is not None, "data dataset (train.txt/test.txt) not found"

    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids = [l.strip() for l in open(data / "train.txt") if l.strip()]
    test_ids = [l.strip() for l in open(data / "test.txt") if l.strip()]
    log(f"classes={len(classes)} train={len(train_ids)} test={len(test_ids)} world={world}")

    mode = RUN.get("mode", "auto")
    if mode == "auto":
        mode = "retrain" if ckpt_dir is not None else "first"
    log("mode:", mode)

    # ---- training list: (image_id, class_index) ------------------------------------------------
    if mode in ("first", "bench"):
        items = [(i, cidx[i.split("/")[0]]) for i in train_ids]
    else:
        bfile = data / f"{RUN['batch']}.csv"
        if not bfile.exists():
            raise SystemExit(f"ERROR: batch file {bfile.name} not in the data dataset (version not ready?)")
        import csv
        with open(bfile, newline="") as f:
            rows = [r for r in csv.DictReader(f)]
        batch_items = []
        for r in rows:
            iid, lab = r["image_id"].strip(), r["label"].strip()
            if lab in cidx and (images / f"{iid}.jpg").exists():
                batch_items.append((iid, cidx[lab]))       # class always from the label column
        test_set = set(test_ids)
        pool = [i for i in train_ids if i not in test_set]
        rnd = random.Random(SEED + len(rows))
        sample = rnd.sample(pool, min(RETRAIN_SAMPLE, len(pool)))
        items = batch_items + [(i, cidx[i.split("/")[0]]) for i in sample]
        log(f"retrain: batch {RUN['batch']} rows={len(rows)} usable={len(batch_items)} + {len(sample)} train.txt images")

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_train = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
                                   transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    tf_test = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), norm])

    class DS(Dataset):
        def __init__(self, items, tf): self.items, self.tf = items, tf
        def __len__(self): return len(self.items)
        def __getitem__(self, k):
            iid, y = self.items[k]
            img = Image.open(images / f"{iid}.jpg").convert("RGB")
            return self.tf(img), y

    workers = max(2, (os.cpu_count() or 4) // world + 1)
    train_ds = DS(items, tf_train)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=SEED)
    loader = DataLoader(train_ds, batch_size=BATCH_PER_GPU, sampler=sampler, num_workers=workers,
                        pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)

    # ---- model ---------------------------------------------------------------------------------
    model = models.resnet50(weights=None if mode == "retrain" else models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    prev_metrics = {}
    if mode == "retrain":
        ck = torch.load(ckpt_dir / "model.pt", map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        if (ckpt_dir / "metrics.json").exists():
            prev_metrics = json.loads((ckpt_dir / "metrics.json").read_text())
        log("loaded checkpoint, previous metrics:", prev_metrics)
    model = model.to(dev, memory_format=torch.channels_last)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local])

    epochs = {"first": FIRST_EPOCHS, "retrain": RETRAIN_EPOCHS, "bench": 1}[mode]
    base_lr = (0.1 if mode != "retrain" else 0.01) * BATCH_PER_GPU * world / 256
    head = [p for n, p in model.named_parameters() if "fc." in n]
    body = [p for n, p in model.named_parameters() if "fc." not in n]
    opt = torch.optim.SGD([{"params": body, "lr": base_lr}, {"params": head, "lr": base_lr * (5 if mode != "retrain" else 1)}],
                          momentum=0.9, nesterov=True, weight_decay=5e-5)
    steps = epochs * len(loader)
    warm = len(loader) // 2 if mode != "retrain" else 0
    import math
    lam = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda")

    epoch_times = []
    for ep in range(epochs):
        model.train(); sampler.set_epoch(ep)
        torch.cuda.synchronize(); dist.barrier(); t0 = time.time()
        tot, n = torch.zeros(1, device=dev), 0
        for x, y in loader:
            x = x.to(dev, non_blocking=True, memory_format=torch.channels_last); y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.detach(); n += 1
        torch.cuda.synchronize(); dist.barrier()
        dt = time.time() - t0; epoch_times.append(round(dt, 1))
        dist.all_reduce(tot)
        log(f"epoch {ep+1}/{epochs}  loss {tot.item()/max(1,n)/world:.4f}  time {dt:.1f}s  "
            f"({len(loader)*BATCH_PER_GPU*world/dt:.0f} img/s on {world} GPU)")

    if mode == "bench":
        if rank == 0:
            (OUT / f"bench_{world}gpu.json").write_text(json.dumps(
                {"gpus": world, "epoch_seconds": epoch_times[0], "images": len(loader) * BATCH_PER_GPU * world}))
        dist.destroy_process_group(); return

    # ---- evaluate top-1 on test.txt (each rank takes every world-th image) -----------------------
    model.eval()
    test_items = [(i, cidx[i.split("/")[0]]) for i in test_ids][rank::world]
    tl = DataLoader(DS(test_items, tf_test), batch_size=128, num_workers=workers, pin_memory=True)
    correct, count = torch.zeros(1, device=dev), torch.zeros(1, device=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in tl:
            p = model(x.to(dev, non_blocking=True, memory_format=torch.channels_last)).argmax(1)
            correct += (p.cpu() == y).sum().item(); count += len(y)
    dist.all_reduce(correct); dist.all_reduce(count)
    acc = round(correct.item() / count.item(), 4)
    minutes = round((time.time() - t_start) / 60, 1)
    log(f"TEST top-1 accuracy = {acc}  on {int(count.item())} images  (run took {minutes} min)")

    if rank == 0:
        torch.save({"arch": "resnet50", "classes": classes, "state_dict": model.module.state_dict()}, OUT / "model.pt")
        if mode == "first":
            gpus, train_minutes = world, minutes
        else:   # gpus / train_minutes always describe the first full training run
            gpus, train_minutes = prev_metrics.get("gpus", world), prev_metrics.get("train_minutes", minutes)
        metrics = {"accuracy": acc, "model_version": RUN.get("model_version", "v1"),
                   "trained_on_batch": RUN.get("batch", "none") if mode == "retrain" else "none",
                   "gpus": gpus, "train_minutes": train_minutes, "student_id": STUDENT_ID,
                   "this_run_minutes": minutes, "this_run_gpus": world, "epochs": epochs,
                   "epoch_seconds": epoch_times, "train_images": len(items), "test_images": int(count.item())}
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    worker() if "--worker" in sys.argv else launcher()
