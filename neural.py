import os
import random
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def fit_predict(train_texts, labels, texts, path, seed=42, epochs=3, batch=16):
    start = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    train_texts, texts = list(train_texts), list(texts)
    labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    n = len(train_texts)
    if not n or labels.shape != (n,):
        raise ValueError("Expected one label per training text and nonempty training data")

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=2, local_files_only=True, ignore_mismatched_sizes=True
    ).to(device)
    encoded = tokenizer(train_texts + texts, truncation=True, max_length=192,
                        padding=False, return_attention_mask=True)

    def collate(indices):
        features = [{k: v[i] for k, v in encoded.items()} for i in indices]
        inputs = tokenizer.pad(features, padding=True, pad_to_multiple_of=8,
                               return_tensors="pt")
        return inputs, labels[indices] if indices[0] < n else None

    kwargs = dict(batch_size=batch, collate_fn=collate, pin_memory=True)
    train_loader = DataLoader(range(n), shuffle=True,
                              generator=torch.Generator().manual_seed(seed), **kwargs)
    pred_loader = DataLoader(range(n, n + len(texts)), shuffle=False, **kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    scaler = torch.cuda.amp.GradScaler()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    predictions = np.empty((epochs, len(texts)), dtype=np.float32)
    print(f"Setup and tokenization: {time.perf_counter() - start:.2f}s", flush=True)

    for epoch in range(epochs):
        t = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        for step, (inputs, targets) in enumerate(train_loader):
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            targets = targets.to(device, non_blocking=True)
            group_size = min(2 * batch, n - (step // 2) * 2 * batch)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                loss = criterion(model(**inputs).logits, targets)
            total_loss += loss.detach()
            scaler.scale(loss / group_size).backward()
            if (step + 1) % 2 == 0 or step + 1 == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        mean_loss = total_loss.item() / n
        train_time = time.perf_counter() - t
        model.eval()
        probs = []
        with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.float16):
            for inputs, _ in pred_loader:
                inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
                logits = model(**inputs).logits.float()
                probs.append(logits.softmax(dim=-1)[:, 1])
        if probs:
            predictions[epoch] = torch.cat(probs).cpu().numpy()
        elapsed = time.perf_counter() - t
        print(f"Epoch {epoch + 1}/{epochs} loss={mean_loss:.5f} "
              f"train={train_time:.2f}s predict={elapsed - train_time:.2f}s "
              f"total={elapsed:.2f}s", flush=True)

    return predictions