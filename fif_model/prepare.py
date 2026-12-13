"""Prepare corpus: corrected books + genre packs + surveys + failsafes
(dataset v1 plain documents) and survey-to-page SFT pairs, formatted
with this model's own special tokens. Trains the owned BPE tokenizer
on this corpus only and writes train/val token arrays.
"""
import hashlib
import json
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fif_model.tokenizer import BPETokenizer

DATASET = os.path.expanduser("~/workspace/fif-llm/dataset/v1")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_texts():
    texts, sources = [], []
    with open(os.path.join(DATASET, "plain.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            texts.append(row["text"])
            sources.append(row["source"])
    with open(os.path.join(DATASET, "sft.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            texts.append(
                f"<|system|>{row['system']}<|end|>\n"
                f"<|user|>{row['prompt']}<|end|>\n"
                f"<|assistant|>{row['completion']}<|end|>")
            sources.append(row["source"])
    return texts, sources


def main(vocab_size=8192):
    os.makedirs(OUT, exist_ok=True)
    texts, sources = load_texts()
    full = "\n<|endoftext|>\n".join(texts)
    print(f"documents={len(texts)} chars={len(full)}")
    tok = BPETokenizer().train(full, vocab_size)
    tok.save(os.path.join(OUT, "tokenizer.json"))
    print(f"vocab={tok.vocab_size} merges={len(tok.merges)}")
    ids = tok.encode(full)
    print(f"tokens={len(ids)} chars_per_token={len(full)/len(ids):.2f}")
    # Deterministic block-level holdout: 512-token blocks, 5% to val.
    block = 512
    blocks = [ids[i:i + block] for i in range(0, len(ids) - block, block)]
    rng = random.Random(20261212)
    rng.shuffle(blocks)
    n_val = max(1, int(len(blocks) * 0.05))
    val, train = blocks[:n_val], blocks[n_val:]
    for name, data in [("train", train), ("val", val)]:
        flat = [t for b in data for t in b]
        path = os.path.join(OUT, f"{name}.bin")
        with open(path, "wb") as f:
            f.write(struct.pack(f"<{len(flat)}H", *flat))
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print(f"{name}: blocks={len(data)} tokens={len(flat)} sha256={digest}")
    manifest = {
        "documents": len(texts),
        "chars": len(full),
        "tokens": len(ids),
        "vocab_size": tok.vocab_size,
        "sources_sample": sources[:8],
        "corpus": "corrected editions only (4 eligible books) + genre packs "
                  "+ surveys + failsafes + 400 SFT pairs, dataset v1",
    }
    with open(os.path.join(OUT, "corpus-manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
