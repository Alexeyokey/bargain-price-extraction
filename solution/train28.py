# train28.py
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import hashlib
import io
import json
import math
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModel


INPUT = Path("presence28.npz")
OUTPUT = Path("presence28result.npz")
MODEL = Path("./ru19")

SUPPORTED_MODELS = {
    "roberta": "RobertaModel",
    "xlm-roberta": "XLMRobertaModel",
    "bert": "BertModel",
}


def ru19_limit(directory, require_config=False):
    directory = Path(directory)
    config_path = directory / "config.json"
    tokenizer_config_path = directory / "tokenizer_config.json"

    limit = 512

    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
        kind = cfg.get("model_type")

        if kind not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported ru19 model_type={kind!r}")

        if cfg.get("pad_token_id") != 1:
            raise ValueError("Expected ru19 pad_token_id=1")

        if cfg.get("is_decoder", False):
            raise ValueError("Expected a bidirectional encoder")

        if cfg.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("Unsupported position embedding type")

        for key, expected in (("bos_token_id", 0), ("eos_token_id", 2)):
            value = cfg.get(key)
            if value is not None and value != expected:
                raise ValueError(f"Unexpected {key}={value}")

        positions = int(cfg["max_position_embeddings"])
        offset = 2 if kind in ("roberta", "xlm-roberta") else 0
        limit = min(limit, positions - offset)

    elif require_config:
        raise FileNotFoundError(config_path)

    if tokenizer_config_path.is_file():
        info = json.loads(
            tokenizer_config_path.read_text(encoding="utf-8-sig")
        )
        advertised = info.get("model_max_length")

        # Ignore the very large sentinel for unspecified tokenizer limits.
        if (
            isinstance(advertised, int)
            and not isinstance(advertised, bool)
            and 0 < advertised < 1_000_000
        ):
            limit = min(limit, advertised)

    if not 8 <= limit <= 512:
        raise ValueError(f"Invalid ru19 sequence limit={limit}")

    return limit


SEED = 280319
EPOCHS = 2
BATCH = 32
PAD = 1
MAXLEN = ru19_limit(MODEL, require_config=True)
BACKBONE_LR = 1e-5
HEAD_LR = 5e-5
WEIGHT_DECAY = 0.01
WARMUP = 0.10
DROPOUT = 0.15
DEVICE = torch.device("cuda:0")

START = time.perf_counter()


def log(message):
    elapsed = time.perf_counter() - START
    print(f"[{elapsed:7.1f}s] {message}", flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_data():
    raw = INPUT.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()


    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        expected = {"tokens", "lens", "folds", "y", "tokenizer_sha256"}

        check(
            len(data.files) == len(expected) and set(data.files) == expected,
            "Unexpected archive schema",
        )

        tokens = data["tokens"]
        lens = data["lens"]
        folds = data["folds"]
        y = data["y"]
        tokenizer_hash = data["tokenizer_sha256"]

    check(
        tokenizer_hash.shape == (32,) and tokenizer_hash.dtype == np.uint8,
        "Invalid tokenizer fingerprint",
    )

    tokenizer_path = MODEL / "tokenizer.json"

    if tokenizer_path.is_file():
        actual = hashlib.sha256(tokenizer_path.read_bytes()).digest()

        check(
            tokenizer_hash.tobytes() == actual,
            "Prepared tokenizer differs from server ru19 tokenizer",
        )

        log("ru19 tokenizer SHA256 verified")
    else:
        log("Server tokenizer absent, checking encoder vocabulary and IDs")

    n = len(lens)


    check(n == 5502, f"Unexpected N={n}")
    check(tokens.ndim == 1, "tokens must be flat")
    check(tokens.dtype == np.int32, "tokens dtype")
    check(lens.dtype == np.int32, "lens dtype")
    check(folds.dtype == np.int8, "folds dtype")
    check(y.dtype == np.int8, "y dtype")
    check(lens.shape == folds.shape == y.shape == (n,), "Bad shapes")
    check(np.all((lens >= 2) & (lens <= 512)), "Invalid packed lengths")
    check(int(lens.sum(dtype=np.int64)) == tokens.size, "Token count")
    check(np.all((folds >= 0) & (folds <= 5)), "Invalid folds")
    check(np.all((y == -1) == (folds == 5)), "Held labels mismatch")
    check(np.isin(y[folds < 5], [0, 1]).all(), "Invalid train labels")
    check(np.all(np.bincount(folds, minlength=6) > 0), "Empty fold")
    check(int(tokens.min()) >= 0, "Negative token ID")


    check(not np.any(tokens == PAD), "Unexpected interior padding")

    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lens, dtype=np.int64, out=offsets[1:])

    check(np.all(tokens[offsets[:-1]] == 0), "Missing initial BOS")
    check(np.all(tokens[offsets[1:] - 1] == 2), "Missing terminal EOS")
    check(np.count_nonzero(tokens == 0) == n, "Unexpected interior BOS")
    check(np.count_nonzero(tokens == 2) == n, "Unexpected interior EOS")

    # A tokenizer-only preparation host may lack encoder configuration.
    # Apply the same head/tail policy if the server advertises a lower cap.
    original_lens = lens
    lens = np.minimum(original_lens, MAXLEN).astype(np.int32, copy=False)
    clipped = int(np.count_nonzero(original_lens > MAXLEN))

    if clipped:
        log(f"Encoder limit={MAXLEN}, additional clipped rows={clipped}")

    head = MAXLEN // 4 - 1
    tail = MAXLEN - 2 - head

    width = min(MAXLEN, ((int(lens.max()) + 7) // 8) * 8)
    padded = np.full((n, width), PAD, dtype=np.int64)

    for i in range(n):
        row = tokens[offsets[i]:offsets[i + 1]]

        if len(row) <= MAXLEN:
            padded[i, :len(row)] = row
        else:
            padded[i, 0] = 0
            padded[i, 1:1 + head] = row[1:1 + head]
            padded[i, 1 + head:MAXLEN - 1] = row[-1 - tail:-1]
            padded[i, MAXLEN - 1] = 2

    check(np.all(padded[:, 0] == 0), "Invalid CLS position")
    check(np.all(padded[np.arange(n), lens - 1] == 2), "Invalid EOS position")
    check(
        np.array_equal((padded != PAD).sum(axis=1), lens),
        "Padded length mismatch",
    )


    log(f"N={n} folds={np.bincount(folds).tolist()}")
    log(
        f"length mean={lens.mean():.1f} "
        f"p50/p90/p99={np.percentile(lens, [50, 90, 99]).tolist()} "
        f"max={lens.max()}"
    )
    log(f"train positive rate={y[folds < 5].mean():.5f}")
    log(f"sha256={digest}")

    x_gpu = torch.from_numpy(padded).to(DEVICE)
    y_gpu = torch.from_numpy(y.astype(np.float32)).to(DEVICE)

    return x_gpu, y_gpu, lens, folds, digest, int(tokens.max())


def load_backbone(max_token):
    check((MODEL / "config.json").is_file(), "Missing config.json")
    check(
        (MODEL / "model.safetensors").is_file()
        or (MODEL / "model.safetensors.index.json").is_file(),
        "Missing local safetensors weights",
    )

    cfg = AutoConfig.from_pretrained(
        str(MODEL),
        local_files_only=True,
        trust_remote_code=False,
    )

    kind = cfg.model_type
    check(kind in SUPPORTED_MODELS, f"Unsupported model_type={kind}")

    expected_class = SUPPORTED_MODELS[kind]
    model_class = getattr(transformers, expected_class)

    check(cfg.pad_token_id == PAD, "Wrong encoder padding ID")
    check(not cfg.is_decoder, "Decoder configuration is unsupported")
    check(max_token < cfg.vocab_size, "Token outside encoder vocabulary")
    check(cfg.hidden_size > 0, "Invalid hidden size")
    check(cfg.num_hidden_layers > 0, "Invalid encoder depth")

    position_offset = PAD + 1 if kind in ("roberta", "xlm-roberta") else 0

    check(
        MAXLEN + position_offset <= cfg.max_position_embeddings,
        "Sequence limit exceeds configured position table",
    )

    kwargs = dict(
        config=cfg,
        add_pooling_layer=False,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
        output_loading_info=True,
    )

    if getattr(model_class, "_supports_sdpa", False):
        kwargs["attn_implementation"] = "sdpa"

    backbone, info = AutoModel.from_pretrained(
        str(MODEL),
        trust_remote_code=False,
        **kwargs,
    )

    check(
        isinstance(backbone, model_class),
        f"Expected {expected_class}, got {type(backbone).__name__}",
    )

    missing = [
        k for k in info.get("missing_keys", [])
        if not k.endswith(("position_ids", "token_type_ids"))
    ]

    check(not missing, f"Missing backbone weights: {missing[:10]}")
    check(
        not info.get("mismatched_keys", []),
        f"Mismatched weights: {info.get('mismatched_keys')}",
    )
    check(
        not info.get("error_msgs", []),
        f"Loading errors: {info.get('error_msgs')}",
    )

    # Pretraining heads may legitimately be unused by the base encoder.
    unexpected = info.get("unexpected_keys", [])
    unexpected_encoder = [
        k for k in unexpected
        if ".encoder.layer." in k
        or k.startswith("encoder.layer.")
        or ".embeddings.word_embeddings." in k
        or k.startswith("embeddings.word_embeddings.")
    ]

    check(
        not unexpected_encoder,
        f"Unexpected encoder weights: {unexpected_encoder[:10]}",
    )

    cfg = backbone.config
    embeddings = backbone.embeddings
    words = backbone.get_input_embeddings()
    positions = embeddings.position_embeddings

    check(
        words is embeddings.word_embeddings,
        "Unexpected input embedding layout",
    )
    check(words.padding_idx == PAD, "Embedding padding mismatch")
    check(max_token < words.num_embeddings, "Actual vocabulary too small")
    check(
        words.embedding_dim == cfg.hidden_size,
        "Embedding dimension mismatch",
    )
    check(
        len(backbone.encoder.layer) == cfg.num_hidden_layers,
        "Actual encoder depth mismatch",
    )
    check(
        MAXLEN + position_offset <= positions.num_embeddings,
        "Actual position embedding table too small",
    )

    if kind in ("roberta", "xlm-roberta"):
        check(positions.padding_idx == PAD, "Position padding mismatch")

    for name in ("position_ids", "token_type_ids"):
        buffer = getattr(embeddings, name, None)
        if buffer is not None:
            check(
                buffer.shape[-1] >= MAXLEN,
                f"Short embedding buffer: {name}",
            )

    backbone.requires_grad_(True)
    words.requires_grad_(False)
    words.to(dtype=torch.bfloat16)
    backbone.to(DEVICE)

    # Keep one immutable trainable-weight snapshot across all five folds.
    # Place it on the GPU only when ample memory remains.
    snapshot_bytes = sum(
        p.numel() * p.element_size()
        for p in backbone.parameters()
        if p.requires_grad
    )

    free_bytes, _ = torch.cuda.mem_get_info(DEVICE)
    reserve = 18 * 1024 ** 3

    snapshot_device = (
        DEVICE
        if free_bytes >= snapshot_bytes + reserve
        else torch.device("cpu")
    )

    initial = {
        name: param.detach().to(device=snapshot_device, copy=True)
        for name, param in backbone.named_parameters()
        if param.requires_grad
    }

    trainable = sum(
        p.numel() for p in backbone.parameters() if p.requires_grad
    )
    frozen = sum(
        p.numel() for p in backbone.parameters() if not p.requires_grad
    )

    attention = getattr(cfg, "_attn_implementation", None) or "eager"

    log(
        f"encoder={type(backbone).__name__} "
        f"model_type={kind} hidden={cfg.hidden_size} "
        f"layers={cfg.num_hidden_layers} "
        f"vocab={words.num_embeddings} "
        f"positions={positions.num_embeddings} "
        f"limit={MAXLEN} offset={position_offset} "
        f"attention={attention} snapshot={snapshot_device} "
        f"trainable={trainable / 1e6:.1f}M "
        f"frozen={frozen / 1e6:.1f}M"
    )

    # Verify the maximum padded width with an actual encoder forward.
    probe = torch.full((1, MAXLEN), PAD, dtype=torch.long, device=DEVICE)
    probe[:, 0] = 0
    probe[:, 1:-1] = max_token
    probe[:, -1] = 2

    backbone.eval()

    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16
    ):
        hidden = backbone(
            input_ids=probe,
            attention_mask=probe.ne(PAD),
            output_attentions=False,
            output_hidden_states=False,
            return_dict=False,
        )[0]

        check(
            tuple(hidden.shape) == (1, MAXLEN, cfg.hidden_size),
            "Encoder maximum-length probe shape mismatch",
        )
        check(
            torch.isfinite(hidden).all().item(),
            "Nonfinite encoder maximum-length probe",
        )

    del probe, hidden

    return backbone, initial, attention


@torch.no_grad()
def restore_backbone(backbone, initial):
    for name, param in backbone.named_parameters():
        param.grad = None
        if param.requires_grad:
            param.copy_(initial[name])


class PresenceHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.dropout = nn.Dropout(DROPOUT)
        self.linear = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.linear.bias)

    def forward(self, cls):
        return self.linear(self.dropout(cls)).squeeze(-1)


def make_optimizer(backbone, head):
    groups = []
    trainable = []

    for module, lr in ((backbone, BACKBONE_LR), (head, HEAD_LR)):
        decay = []
        no_decay = []

        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue

            trainable.append(param)

            if param.ndim == 1 or name.endswith(".bias"):
                no_decay.append(param)
            else:
                decay.append(param)

        for params, wd in ((decay, WEIGHT_DECAY), (no_decay, 0.0)):
            if params:
                groups.append(
                    dict(
                        params=params,
                        lr=lr,
                        base_lr=lr,
                        weight_decay=wd,
                    )
                )

    frozen_id = id(backbone.embeddings.word_embeddings.weight)
    check(
        all(id(p) != frozen_id for p in trainable),
        "Frozen embeddings entered optimizer",
    )
    check(
        len({id(p) for p in trainable}) == len(trainable),
        "Duplicate optimizer parameters",
    )

    optimizer = torch.optim.AdamW(
        groups,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=True,
    )
    return optimizer, trainable


def set_lr(optimizer, step, total_steps):
    # One-based optimizer step. Linear warmup, then linear decay.
    warmup_steps = max(1, math.ceil(total_steps * WARMUP))

    if step <= warmup_steps:
        multiplier = step / warmup_steps
    else:
        multiplier = (
            (total_steps - step + 1)
            / (total_steps - warmup_steps + 1)
        )

    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * multiplier


def descending_length(indices, lens):
    order = np.argsort(-lens[indices], kind="stable")
    return indices[order]


def make_train_batches(indices, lens, rng):
    # Shuffle before length bucketing and reshuffle complete batches.
    # Effective batch composition changes every epoch.
    shuffled = rng.permutation(indices)
    batches = []
    pool_size = BATCH * 16

    for start in range(0, len(shuffled), pool_size):
        pool = shuffled[start:start + pool_size]
        pool = descending_length(pool, lens)

        for j in range(0, len(pool), BATCH):
            batches.append(pool[j:j + BATCH])

    rng.shuffle(batches)
    return batches


def micro_plan(sorted_lens, token_budget, max_batch):
    # Every incoming group is sorted by descending sequence length.
    # Round padded width to a multiple of eight for tensor cores.
    start = 0
    n = len(sorted_lens)

    while start < n:
        width = min(MAXLEN, ((int(sorted_lens[start]) + 7) // 8) * 8)
        capacity = max(1, min(max_batch, token_budget // width))

        # Prefer balanced splits over a large batch plus tiny remainder.
        remaining = n - start
        if remaining > capacity:
            parts = math.ceil(remaining / capacity)
            size = math.ceil(remaining / parts)
        else:
            size = remaining

        end = start + size
        yield start, end, width
        start = end


def forward_logits(backbone, head, ids):
    mask = ids.ne(PAD)

    hidden = backbone(
        input_ids=ids,
        attention_mask=mask,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=False,
    )[0]

    return head(hidden[:, 0, :]).float()


@torch.inference_mode()
def predict(backbone, head, x_gpu, lens, indices, token_budget):
    backbone.eval()
    head.eval()

    order = np.argsort(-lens[indices], kind="stable")
    sorted_indices = indices[order]
    sorted_lens = lens[sorted_indices]

    gpu_indices = torch.from_numpy(
        np.ascontiguousarray(sorted_indices, dtype=np.int64)
    ).to(DEVICE)

    sorted_x = x_gpu.index_select(0, gpu_indices)
    predictions = torch.empty(
        len(indices), device=DEVICE, dtype=torch.float32
    )

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for start, end, width in micro_plan(
            sorted_lens,
            token_budget=token_budget * 2,
            max_batch=64,
        ):
            ids = sorted_x[start:end, :width].contiguous()
            logits = forward_logits(backbone, head, ids)
            predictions[start:end] = logits.sigmoid()

    result = np.empty(len(indices), dtype=np.float32)
    result[order] = predictions.cpu().numpy()

    check(np.isfinite(result).all(), "Nonfinite predictions")
    check(np.all((result >= 0) & (result <= 1)), "Invalid probabilities")

    return result


def fit_fold(
    fold,
    backbone,
    initial,
    x_gpu,
    y_gpu,
    lens,
    train_indices,
    eval_indices,
    token_budget,
):
    fold_start = time.perf_counter()
    seed = SEED + fold * 1009
    seed_all(seed)
    rng = np.random.default_rng(seed)

    check(len(train_indices) > 0, "Empty training split")
    check(len(eval_indices) > 0, "Empty inference split")
    check(
        np.intersect1d(train_indices, eval_indices).size == 0,
        "Train/inference overlap",
    )

    # Fold zero starts from the freshly loaded backbone.
    if fold != 0:
        restore_backbone(backbone, initial)

    head = PresenceHead(backbone.config.hidden_size).to(DEVICE)
    optimizer, trainable = make_optimizer(backbone, head)
    optimizer.zero_grad(set_to_none=True)

    steps_per_epoch = math.ceil(len(train_indices) / BATCH)
    total_steps = EPOCHS * steps_per_epoch
    step = 0

    result = np.empty((EPOCHS, len(eval_indices)), dtype=np.float32)

    torch.cuda.reset_peak_memory_stats()

    log(
        f"fold={fold} seed={seed} train={len(train_indices)} "
        f"predict={len(eval_indices)} steps={total_steps} "
        f"token_budget={token_budget}"
    )

    for epoch in range(EPOCHS):
        epoch_start = time.perf_counter()
        backbone.train()
        head.train()

        batches = make_train_batches(train_indices, lens, rng)
        check(len(batches) == steps_per_epoch, "Wrong step count")

        # Transfer epoch permutation once instead of synchronizing
        # CPU and GPU separately for every individual microbatch.
        epoch_indices = np.concatenate(batches).astype(
            np.int64, copy=False
        )
        check(len(epoch_indices) == len(train_indices), "Lost samples")

        gpu_indices = torch.from_numpy(epoch_indices).to(DEVICE)
        epoch_x = x_gpu.index_select(0, gpu_indices)
        epoch_y = y_gpu.index_select(0, gpu_indices)

        loss_total = torch.zeros((), device=DEVICE, dtype=torch.float32)
        offset = 0
        micro_count = 0

        for batch in batches:
            batch_size = len(batch)
            batch_lens = lens[batch]

            step += 1
            set_lr(optimizer, step, total_steps)
            optimizer.zero_grad(set_to_none=True)

            for start, end, width in micro_plan(
                batch_lens,
                token_budget=token_budget,
                max_batch=BATCH,
            ):
                a = offset + start
                b = offset + end

                ids = epoch_x[a:b, :width].contiguous()
                targets = epoch_y[a:b]

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                ):
                    logits = forward_logits(backbone, head, ids)
                    loss_sum = F.binary_cross_entropy_with_logits(
                        logits,
                        targets,
                        reduction="sum",
                    )

                # Correct weighting even for unequal microbatch sizes
                # and the final incomplete effective batch.
                (loss_sum / batch_size).backward()
                loss_total.add_(loss_sum.detach())
                micro_count += 1

                del logits, loss_sum

            torch.nn.utils.clip_grad_norm_(
                trainable,
                max_norm=1.0,
                foreach=True,
            )
            optimizer.step()
            offset += batch_size

        optimizer.zero_grad(set_to_none=True)
        check(offset == len(train_indices), "Wrong epoch coverage")

        train_loss = loss_total.item() / len(train_indices)
        check(math.isfinite(train_loss), "Nonfinite training loss")

        del epoch_x, epoch_y, gpu_indices

        train_seconds = time.perf_counter() - epoch_start

        result[epoch] = predict(
            backbone,
            head,
            x_gpu,
            lens,
            eval_indices,
            token_budget,
        )

        epoch_seconds = time.perf_counter() - epoch_start
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)

        log(
            f"fold={fold} epoch={epoch + 1}/{EPOCHS} "
            f"loss={train_loss:.6f} "
            f"pmean={result[epoch].mean():.5f} "
            f"pstd={result[epoch].std():.5f} "
            f"micro={micro_count} "
            f"train={train_seconds:.1f}s "
            f"eval={epoch_seconds - train_seconds:.1f}s "
            f"peak={peak:.2f}GiB"
        )

    check(step == total_steps, "Wrong optimizer step count")

    del optimizer, trainable, head
    backbone.zero_grad(set_to_none=True)

    log(f"fold={fold} finished in {time.perf_counter() - fold_start:.1f}s")

    return result


def save_atomic(p, digest):
    check(p.shape == (2, 5502), f"Wrong output shape {p.shape}")
    check(p.dtype == np.float32, "Wrong probability dtype")
    check(np.isfinite(p).all(), "Incomplete output")
    check(np.all((p >= 0) & (p <= 1)), "Probability range")

    digest_array = np.frombuffer(bytes.fromhex(digest), dtype=np.uint8).copy()

    fd, temporary = tempfile.mkstemp(
        prefix=OUTPUT.name + ".",
        suffix=".tmp",
        dir=str(OUTPUT.parent),
    )

    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, p=p, digest=digest_array)
            stream.flush()
            os.fsync(stream.fileno())

        # Validate the actual serialized artifact before publishing it.
        with np.load(temporary, allow_pickle=False) as saved:
            check(set(saved.files) == {"p", "digest"}, "Wrong keys")
            check(saved["p"].dtype == np.float32, "Saved p dtype")
            check(saved["p"].shape == p.shape, "Saved p shape")
            check(np.array_equal(saved["p"], p), "Saved p mismatch")
            check(saved["digest"].shape == (32,), "Digest shape")
            check(saved["digest"].dtype == np.uint8, "Digest dtype")
            check(
                saved["digest"].tobytes().hex() == digest,
                "Digest mismatch",
            )

        os.replace(temporary, OUTPUT)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Train longest 32 labeled chats and predict longest 16 held chats",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=8192,
        help="Maximum padded training tokens per microbatch",
    )
    args = parser.parse_args()

    check(args.tokens >= MAXLEN, f"--tokens must be at least {MAXLEN}")
    check(torch.cuda.is_available(), "CUDA required")
    check(torch.cuda.is_bf16_supported(), "CUDA BF16 required")

    torch.cuda.set_device(DEVICE)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    seed_all(SEED)

    log(
        f"torch={torch.__version__} "
        f"gpu={torch.cuda.get_device_name(DEVICE)} "
        f"mode={'smoke' if args.smoke else 'full'}"
    )

    x_gpu, y_gpu, lens, folds, digest, max_token = load_data()
    backbone, initial, attention = load_backbone(max_token)

    token_budget = args.tokens

    # Eager attention materializes attention matrices.
    if attention != "sdpa":
        token_budget = min(token_budget, 4096)
        log(f"Conservative attention budget={token_budget}")

    labeled = np.flatnonzero(folds < 5)
    held = np.flatnonzero(folds == 5)

    if args.smoke:
        train_indices = descending_length(labeled, lens)[:32]
        eval_indices = descending_length(held, lens)[:16]

        check(len(train_indices) == 32, "Smoke training size")
        check(len(eval_indices) == 16, "Smoke inference size")

        log(
            f"smoke train lengths={lens[train_indices].min()}.."
            f"{lens[train_indices].max()} "
            f"held lengths={lens[eval_indices].min()}.."
            f"{lens[eval_indices].max()}"
        )

        smoke_p = fit_fold(
            0,
            backbone,
            initial,
            x_gpu,
            y_gpu,
            lens,
            train_indices,
            eval_indices,
            token_budget,
        )

        check(smoke_p.shape == (2, 16), "Smoke output shape")
        check(np.isfinite(smoke_p).all(), "Smoke nonfinite result")

        log(
            f"SMOKE OK pmin={smoke_p.min():.6f} "
            f"pmax={smoke_p.max():.6f} "
            f"output file untouched"
        )
        return

    n = len(lens)
    p = np.full((EPOCHS, n), np.nan, dtype=np.float32)
    oof_count = np.zeros(n, dtype=np.int8)
    held_sum = np.zeros((EPOCHS, len(held)), dtype=np.float64)

    for fold in range(5):
        train_indices = np.flatnonzero((folds < 5) & (folds != fold))
        oof_indices = np.flatnonzero(folds == fold)

        # OOF and held inference share a single length-sorted pass.
        eval_indices = np.concatenate((oof_indices, held))

        fold_p = fit_fold(
            fold,
            backbone,
            initial,
            x_gpu,
            y_gpu,
            lens,
            train_indices,
            eval_indices,
            token_budget,
        )

        split = len(oof_indices)

        check(np.all(oof_count[oof_indices] == 0), "Duplicate OOF rows")
        p[:, oof_indices] = fold_p[:, :split]
        oof_count[oof_indices] += 1

        # Average probabilities independently for each epoch.
        held_sum += fold_p[:, split:].astype(np.float64)

        del fold_p

    check(np.all(oof_count[labeled] == 1), "OOF coverage failure")
    check(np.all(oof_count[held] == 0), "Held rows entered OOF")
    check(np.isnan(p[:, held]).all(), "Held rows overwritten")

    p[:, held] = (held_sum / 5.0).astype(np.float32)

    # Protect against accidentally mixing two prepared input versions.
    check(
        hashlib.sha256(INPUT.read_bytes()).hexdigest() == digest,
        "Input changed during training",
    )

    save_atomic(p, digest)

    for epoch in range(EPOCHS):
        log(
            f"epoch={epoch + 1} "
            f"OOF mean={p[epoch, labeled].mean():.6f} "
            f"held mean={p[epoch, held].mean():.6f}"
        )

    output_digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()

    log(
        f"DONE {OUTPUT} shape={p.shape} dtype={p.dtype} "
        f"input_sha256={digest} output_sha256={output_digest}"
    )


if __name__ == "__main__":
    main()
