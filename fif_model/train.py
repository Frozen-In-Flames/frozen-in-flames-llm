"""Train the Frozen In Flames owned model from random initialization.
Only his corpus, only his architecture and tokenizer. Checkpoints each
epoch so the latest weights can be exported at any time; incremental
fine-tuning per new book continues from the latest checkpoint.
"""
import argparse
import json
import math
import os
import struct
import time

import torch

from fif_model.model import FIFModel, ModelConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_tokens(name):
    path = os.path.join(ROOT, "data", f"{name}.bin")
    raw = open(path, "rb").read()
    return torch.tensor(struct.unpack(f"<{len(raw)//2}H", raw), dtype=torch.long)


def batches(data, block, batch, gen):
    ix = torch.randint(len(data) - block - 1, (batch,), generator=gen)
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])
    return x, y


@torch.no_grad()
def evaluate(model, data, block, batch=16, steps=20):
    model.eval()
    gen = torch.Generator().manual_seed(7)
    losses = []
    for _ in range(steps):
        x, y = batches(data, block, batch, gen)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", default=None, help="checkpoint to continue from (per-book fine-tune)")
    ap.add_argument("--out", default=os.path.join(ROOT, "checkpoints"))
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    torch.manual_seed(20261212)
    cfg = ModelConfig()
    model = FIFModel(cfg)
    start_epoch = 0
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0)
        print(f"continued from {args.init} at epoch {start_epoch}", flush=True)
    print(f"parameters={model.num_params():,}", flush=True)

    train_data, val_data = load_tokens("train"), load_tokens("val")
    steps_per_epoch = len(train_data) // (args.batch * cfg.block_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(10, total_steps // 50)
    print(f"train_tokens={len(train_data):,} val_tokens={len(val_data):,} "
          f"steps_per_epoch={steps_per_epoch} total_steps={total_steps}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    gen = torch.Generator().manual_seed(20261212)
    os.makedirs(args.out, exist_ok=True)
    history, step, t0 = [], 0, time.time()
    print(f"initial val_loss={evaluate(model, val_data, cfg.block_size):.4f}", flush=True)
    for epoch in range(start_epoch, start_epoch + args.epochs):
        epoch_losses = []
        for _ in range(steps_per_epoch):
            if step < warmup:
                lr = args.lr * (step + 1) / warmup
            else:
                progress = (step - warmup) / max(1, total_steps - warmup)
                lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
            for group in opt.param_groups:
                group["lr"] = lr
            x, y = batches(train_data, cfg.block_size, args.batch, gen)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_losses.append(loss.item())
            step += 1
        train_loss = sum(epoch_losses) / len(epoch_losses)
        val_loss = evaluate(model, val_data, cfg.block_size)
        record = {"epoch": epoch + 1, "step": step,
                  "train_loss": round(train_loss, 4),
                  "val_loss": round(val_loss, 4),
                  "val_perplexity": round(math.exp(val_loss), 2),
                  "elapsed_s": round(time.time() - t0)}
        history.append(record)
        print(json.dumps(record), flush=True)
        torch.save({"model": model.state_dict(), "config": cfg.__dict__,
                    "epoch": epoch + 1, "history": history},
                   os.path.join(args.out, "latest.pt"))
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
