# trainE5.py
import os, sys, time, hashlib, argparse, copy, math
sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
smoke = parser.parse_args().smoke
SEED, BS, EPOCHS = 213, 64, 2
SRC, DST = os.environ['PACK'], os.environ['RESULT']
DEV, BF = "cuda", torch.bfloat16
start = time.perf_counter()
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_float32_matmul_precision("high")

def log(msg):
    torch.cuda.synchronize()
    print(f"[{time.perf_counter()-start:7.1f}s] {msg}", flush=True)

with open(SRC, "rb") as f:
    digest = hashlib.sha256(f.read()).hexdigest()
with np.load(SRC, allow_pickle=False) as z:
    anchors = torch.tensor(z["pos"],device=DEV,dtype=torch.long)
    tokens, lens, folds, y = (z[k] for k in ("tokens", "lens", "folds", "y"))
N = len(lens)
assert np.all(y[folds==5]==-1) and not (tokens==1).any()
assert lens.sum() == len(tokens) and 4 <= lens.min() <= lens.max() <= 192
assert np.isin(folds, range(6)).all() and np.isin(y[folds != 5], [0, 1]).all()
p = np.full((EPOCHS, N), np.nan, dtype=np.float32)
if not smoke and os.path.exists(DST):
    with np.load(DST, allow_pickle=False) as z:
        if z["digest"].item() != digest:
            raise RuntimeError("Input digest mismatch. Existing results preserved.")
        p = z["p"]
        assert p.shape == (EPOCHS, N) and p.dtype == np.float32
order = [5] if smoke else [5, 0, 1, 2, 3, 4]
todo = [k for k in order if not np.isfinite(p[:, folds == k]).all()]
log(f"{torch.cuda.get_device_name()} N={N} pending={todo} smoke={smoke}")
if not todo:
    sys.exit(0)

width = (int(lens.max()) + 7) // 8 * 8
padded = np.full((N, width), 1, dtype=np.int32)
padded[np.arange(width)[None, :] < lens[:, None]] = tokens
ids = torch.from_numpy(padded).to(DEV)
labels = torch.tensor(y, dtype=torch.long, device=DEV)
weights = torch.tensor([1.0, 1.0], device=DEV)

def batches(rows, rng=None):
    if rng is None:
        a = rows[np.argsort(lens[rows])]
        return [a[i:i+BS] for i in range(0, len(a), BS)]
    a = rng.permutation(rows)
    out = []
    for i in range(0, len(a), BS * 16):
        b = a[i:i+BS*16]
        b = b[np.argsort(lens[b], kind="stable")]
        out.extend(b[j:j+BS] for j in range(0, len(b), BS))
    rng.shuffle(out)
    return out

def inputs(b):
    L = (int(lens[b].max()) + 7) // 8 * 8
    idx = torch.from_numpy(b).to(DEV, non_blocking=True)
    valid = ids[idx, :L].ne(1)
    mask = torch.zeros((len(b), 1, 1, L), device=DEV, dtype=BF)
    mask.masked_fill_(~valid[:, None, None, :], float("-inf"))
    return idx, L, valid, mask

def split(k):
    tr = np.flatnonzero((folds != 5) & (folds != k))
    qu = np.flatnonzero(folds == k)
    if smoke:
        tr = tr[np.argsort(lens[tr])[-128:]]
        qu = qu[np.argsort(lens[qu])[-64:]]
    return tr, qu

log("Loading local E5")
base = AutoModel.from_pretrained(os.environ["ENCODER"], local_files_only=True,
    use_safetensors=True, add_pooling_layer=False, attn_implementation="sdpa")
assert len(base.encoder.layer) == 24
D = base.config.hidden_size
template = base.encoder.layer[8:]
emb = base.embeddings.requires_grad_(False).eval().to(DEV, dtype=BF)
bottom = base.encoder.layer[:8].requires_grad_(False).eval().to(DEV, dtype=BF)
del base
cache = torch.zeros((N, width, D), dtype=BF, device=DEV)
rows = np.concatenate(split(5)) if smoke else np.arange(N)
log(f"Caching frozen layers, {len(rows)} examples")
with torch.no_grad():
    for b in batches(rows):
        idx, L, valid, mask = inputs(b)
        pos = valid.long().cumsum(1) * valid + 1
        h = emb(input_ids=ids[idx, :L], position_ids=pos)
        for layer in bottom:
            h = layer(h, attention_mask=mask)[0]
        cache[idx, :L] = h
del emb, bottom, layer, h
torch.cuda.empty_cache()
log(f"Cache ready, {cache.nbytes / 2**30:.2f} GiB")

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = copy.deepcopy(template)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(D, 2))

    def forward(self, b):
        idx, L, valid, mask = inputs(b)
        x = cache[idx, :L]
        for layer in self.layers:
            x = layer(x, attention_mask=mask)[0]
        focused=x[torch.arange(len(idx),device=DEV),anchors[idx]].float()
        mean=(x * valid.unsqueeze(-1)).sum(1, dtype=torch.float32) / valid.sum(1,keepdim=True)
        return idx, self.head(.75*focused+.25*mean).float()

def fit(k):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tr, qu = split(k)
    net = Classifier().to(DEV)
    groups = []
    for module, lr in [(net.layers, 1.65e-5), (net.head, 2e-4)]:
        for decay in [True, False]:
            params = [v for v in module.parameters() if (v.ndim > 1) == decay]
            groups.append(dict(params=params, lr=lr, weight_decay=.01 if decay else 0.))
    opt = torch.optim.AdamW(groups, fused=True)
    steps = EPOCHS * math.ceil(len(tr) / BS)
    warm = max(1, int(steps * .08))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s:
        min((s + 1) / warm, (steps - s) / max(1, steps - warm)))
    log(f"Fold {k} train={len(tr)} query={len(qu)} steps={steps}")
    for epoch in range(EPOCHS):
        net.train()
        losses = torch.zeros((), device=DEV)
        for b in batches(tr, rng):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, dtype=BF):
                idx, logits = net(b)
                loss = F.cross_entropy(logits, labels[idx], weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            sched.step()
            losses += loss.detach() * len(b)
        net.eval()
        pred = torch.zeros(N, device=DEV)
        with torch.no_grad(), torch.autocast(DEV, dtype=BF):
            for b in batches(qu):
                idx, logits = net(b)
                pred[idx] = logits.softmax(-1)[:, 1]
        p[epoch, qu] = pred.cpu().numpy()[qu]
        assert np.isfinite(p[epoch, qu]).all()
        log(f"Fold {k} epoch={epoch+1} loss={losses.item()/len(tr):.5f} "
            f"mean_p={p[epoch, qu].mean():.5f} peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")

for k in todo:
    fit(k)
    if not smoke:
        with open(DST + ".tmp", "wb") as f:
            np.savez(f, p=p, digest=np.array(digest))
            f.flush()
            os.fsync(f.fileno())
        os.replace(DST + ".tmp", DST)
        log(f"Fold {k} checkpoint saved")
log("Smoke complete" if smoke else "Training complete")
