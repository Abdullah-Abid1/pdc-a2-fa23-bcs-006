#!/bin/bash
# Jenkins Freestyle "Execute shell" step - PDC Assignment 2 (FA23-BCS-006)
# Credentials (Jenkins Credentials, injected with "Use secret text(s) or file(s)"):
#   KAGGLE_USERNAME / KAGGLE_API_TOKEN <- credential "kaggle-api"
#   DOCKER_USER     / DOCKER_TOKEN <- credential "dockerhub"
set -euo pipefail

ROLL=fa23-bcs-006
DATA_DS="$KAGGLE_USERNAME/pdc-a2-$ROLL-data"          # private: train.txt, test.txt, data/*.csv
CKPT_DS="$KAGGLE_USERNAME/pdc-a2-$ROLL-ckpt"          # private: model.pt + metrics.json of the served model
KERNEL="$KAGGLE_USERNAME/pdc-a2-$ROLL-train"
IMAGE="$DOCKER_USER/$ROLL-food101"
APP_URL="${APP_URL:-http://localhost:8000}"
PORT=8000
STAGE="$WORKSPACE/.stage"

wait_dataset() {   # wait until the newest version of dataset $1 is ready
  sleep 30
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1 | tail -1 || true)
    echo "  dataset $1 status: $s"
    [[ "$s" == *ready* ]] && return 0
    [[ "$s" == *error* ]] && { echo "dataset processing failed"; return 1; }
    sleep 20
  done
  echo "dataset $1 not ready after 20 min"; return 1
}

# ---------------------------------------------------------------- (1) find the new batch
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "No batch file added or changed under data/ in the latest commit - nothing to do."
  exit 0
fi
BATCH=$(basename "$BATCH_FILE" .csv)
echo "=== new batch: $BATCH_FILE ($(($(wc -l < "$BATCH_FILE") - 1)) rows) ==="

rm -rf "$STAGE"; mkdir -p "$STAGE/data" "$STAGE/kernel" "$STAGE/out" "$STAGE/ckpt"
cp train.txt test.txt "$STAGE/data/"
cp data/*.csv "$STAGE/data/"
printf '{"title":"pdc-a2-%s-data","id":"%s","licenses":[{"name":"CC0-1.0"}]}' "$ROLL" "$DATA_DS" > "$STAGE/data/dataset-metadata.json"
echo "=== uploading $BATCH as a new version of $DATA_DS ==="
kaggle datasets version -p "$STAGE/data" -m "build-$BUILD_NUMBER: $BATCH"
wait_dataset "$DATA_DS" || exit 1

# ---------------------------------------------------------------- (2) start retraining on Kaggle (T4 x2)
cp kaggle/train.py kaggle/kernel-metadata.json "$STAGE/kernel/"
sed -i "s|^RUN = .*|RUN = {\"mode\": \"auto\", \"batch\": \"$BATCH\", \"model_version\": \"build-$BUILD_NUMBER\"}|" "$STAGE/kernel/train.py"
grep '^RUN = ' "$STAGE/kernel/train.py"
echo "=== kaggle kernels push (GPU T4 x2) ==="
kaggle kernels push -p "$STAGE/kernel" --accelerator NvidiaTeslaT4

# ---------------------------------------------------------------- (3) poll until finished (40 min timeout)
sleep 30
DEADLINE=$(( $(date +%s) + 40*60 ))
while true; do
  s=$(kaggle kernels status "$KERNEL" 2>&1 | tail -1 || true)
  echo "  $(date +%H:%M:%S) $s"
  case "$s" in
    *COMPLETE*|*complete*) break ;;
    *ERROR*|*error*|*CANCEL*|*cancel*) echo "Kaggle run failed"; kaggle kernels output "$KERNEL" -p "$STAGE/out" -o >/dev/null 2>&1 || true; tail -50 "$STAGE"/out/*.log 2>/dev/null || true; exit 1 ;;
  esac
  [ "$(date +%s)" -gt "$DEADLINE" ] && { echo "Timeout: Kaggle run took more than 40 minutes"; exit 1; }
  sleep 30
done

# ---------------------------------------------------------------- (4) download model.pt + metrics.json
kaggle kernels output "$KERNEL" -p "$STAGE/out" -o
ls -la "$STAGE/out"
test -f "$STAGE/out/model.pt" && test -f "$STAGE/out/metrics.json"
cat "$STAGE/out/metrics.json"
grep -E "GPU count|TEST top-1" "$STAGE"/out/*.log 2>/dev/null || true

# ---------------------------------------------------------------- gate
NEW=$(jq -r .accuracy "$STAGE/out/metrics.json")
OLD=$(curl -sf --max-time 15 "$APP_URL/accuracy" | jq -r '.accuracy // 0' 2>/dev/null || echo 0)
[ -z "$OLD" ] && OLD=0
echo "=== gate: new accuracy $NEW vs running app $OLD ==="
if python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$OLD') else 1)"; then
  echo "new model is better -> deploy"
  cp "$STAGE/out/model.pt" "$STAGE/out/metrics.json" "$STAGE/ckpt/"
  printf '{"title":"pdc-a2-%s-ckpt","id":"%s","licenses":[{"name":"CC0-1.0"}]}' "$ROLL" "$CKPT_DS" > "$STAGE/ckpt/dataset-metadata.json"
  kaggle datasets version -p "$STAGE/ckpt" -m "build-$BUILD_NUMBER ($BATCH) acc=$NEW"

  rm -rf app/model && mkdir -p app/model && cp "$STAGE/out/model.pt" "$STAGE/out/metrics.json" app/model/
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker push "$IMAGE:latest"
  docker logout

  docker rm -f food101 || true
  docker run -d --name food101 --restart always -p $PORT:8000 "$IMAGE:build-$BUILD_NUMBER"
  for i in $(seq 1 30); do curl -sf "$APP_URL/accuracy" && break; sleep 3; done
  echo
  wait_dataset "$CKPT_DS" || echo "WARNING: checkpoint dataset still processing"
  docker image prune -f >/dev/null || true
  echo "model deployed"
else
  echo "model rejected"
fi
