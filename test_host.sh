#!/usr/bin/env bash
# Quick integration test for the host environment
set -e
PASS=0; FAIL=0

ok()  { echo "[PASS] $1"; PASS=$((PASS+1)); }
err() { echo "[FAIL] $1"; FAIL=$((FAIL+1)); }

echo "============================================"
echo " Forensic Gallery — Host Integration Tests"
echo "============================================"

# ── Infrastructure ──────────────────────────────

echo ""
echo "--- Infrastructure ---"

python3 -c "import redis; redis.from_url('redis://localhost:6379').ping()" 2>/dev/null \
  && ok "Redis localhost:6379" || err "Redis localhost:6379"

python3 -c "
from pymongo import MongoClient
MongoClient('mongodb://root:password@localhost:27017/?authSource=admin',
            serverSelectionTimeoutMS=3000).admin.command('ping')
" 2>/dev/null && ok "MongoDB localhost:27017" || err "MongoDB localhost:27017"

python3 -c "
import pika
c = pika.BlockingConnection(pika.URLParameters('amqp://guest:guest@localhost:5672/'))
c.close()
" 2>/dev/null && ok "RabbitMQ localhost:5672" || err "RabbitMQ localhost:5672"

QDRANT=$(curl -sf http://localhost:6333/healthz 2>/dev/null) \
  && ok "Qdrant localhost:6333" || err "Qdrant localhost:6333"

# ── Qdrant collections ───────────────────────────

echo ""
echo "--- Qdrant collections ---"

python3 - << 'EOF'
from qdrant_client import QdrantClient
q = QdrantClient("http://localhost:6333")
cols = {c.name for c in q.get_collections().collections}
for name in ("frames", "person_reid", "vehicle_reid"):
    if name in cols:
        print(f"[PASS] collection '{name}' exists")
    else:
        print(f"[FAIL] collection '{name}' MISSING")
EOF

# ── Inference sidecar ────────────────────────────

echo ""
echo "--- Inference sidecar (localhost:8001) ---"

HEALTH=$(curl -sf http://localhost:8001/health 2>/dev/null)
if [ -z "$HEALTH" ]; then
  echo "[SKIP] Inference service not running — start it with: ./start_inference.sh"
else
  echo "$HEALTH" | python3 -c "
import sys, json
d = json.load(sys.stdin)
status = d.get('status')
clip   = d.get('clip_loaded')
print(f'[{\"PASS\" if status==\"ok\" else \"FAIL\"}] /health  status={status}')
print(f'[{\"PASS\" if clip else \"FAIL\"}] CLIP model loaded={clip}  device={d.get(\"device\")}')
"

  # CLIP text embedding
  RESP=$(curl -sf -X POST http://localhost:8001/inference/clip/text \
    -H "Content-Type: application/json" \
    -d '{"text": "red car near building"}' 2>/dev/null)
  echo "$RESP" | python3 -c "
import sys, json
d = json.load(sys.stdin)
dim = d.get('dim', 0)
print(f'[{\"PASS\" if dim==512 else \"FAIL\"}] /inference/clip/text  dim={dim}')
" 2>/dev/null || echo "[FAIL] /inference/clip/text"

  # CLIP image embedding
  python3 -c "from PIL import Image; Image.new('RGB',(64,64),(200,50,50)).save('/tmp/_test.jpg')" 2>/dev/null
  RESP=$(curl -sf -X POST http://localhost:8001/inference/clip/image \
    -F "file=@/tmp/_test.jpg" 2>/dev/null)
  echo "$RESP" | python3 -c "
import sys, json
d = json.load(sys.stdin)
dim = d.get('dim', 0)
print(f'[{\"PASS\" if dim==512 else \"FAIL\"}] /inference/clip/image  dim={dim}')
" 2>/dev/null || echo "[FAIL] /inference/clip/image"
fi

# ── RabbitMQ round-trip ──────────────────────────

echo ""
echo "--- RabbitMQ round-trip ---"
python3 - << 'EOF'
import pika, json
conn = pika.BlockingConnection(pika.URLParameters("amqp://guest:guest@localhost:5672/"))
ch = conn.channel()
ch.queue_declare(queue="test.host_roundtrip", durable=False)
ch.basic_publish(exchange="", routing_key="test.host_roundtrip", body=b'{"ping":1}')
_, _, body = ch.basic_get("test.host_roundtrip", auto_ack=True)
ch.queue_delete(queue="test.host_roundtrip")
conn.close()
if json.loads(body).get("ping") == 1:
    print("[PASS] RabbitMQ publish→consume round-trip")
else:
    print("[FAIL] RabbitMQ round-trip data mismatch")
EOF

echo ""
echo "============================================"
