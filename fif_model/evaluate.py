"""Generate samples and run honest checks: held-out perplexity,
gender-consistency of generated pages, continuity markers. A small
owned-architecture, corpus-trained model is expected to be weak; the report says what it
measured, not what was hoped.
"""
import json
import math
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fif_model.model import FIFModel, ModelConfig
from fif_model.tokenizer import BPETokenizer
from fif_model.train import evaluate, load_tokens

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROMPTS = {
    "memoir_page": "<|system|>You are the Frozen In Flames book-writing model.<|end|>\n"
                   "<|user|>Genre: memoir\nRespondent: Ruth Alvarez of El Paso, "
                   "who repairs radios and raised three daughters.<|end|>\n<|assistant|>",
    "devotional": "## Morning\n\nThe light comes back",
    "cookbook": "## The Keeping Table\n\nFirst, wash your hands",
    "framework": "The genre pack defines",
}


def main(ckpt_path):
    torch.manual_seed(20261212)
    tok = BPETokenizer.load(os.path.join(ROOT, "data", "tokenizer.json"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = FIFModel(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    val_loss = evaluate(model, load_tokens("val"), cfg.block_size, steps=40)
    report = {
        "parameters": model.num_params(),
        "epoch": ckpt["epoch"],
        "history": ckpt["history"],
        "held_out_val_loss": round(val_loss, 4),
        "held_out_perplexity": round(math.exp(val_loss), 2),
        "samples": {},
        "checks": {},
    }
    for name, prompt in PROMPTS.items():
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
        out = model.generate(ids, 160, temperature=0.8, top_k=40)
        text = tok.decode(out[0].tolist()[len(tok.encode(prompt)):])
        report["samples"][name] = text
    memoir = report["samples"]["memoir_page"]
    report["checks"]["memoir_she_her"] = len(re.findall(r"\b(she|her|hers)\b", memoir, re.I))
    report["checks"]["memoir_he_him"] = len(re.findall(r"\b(he|him|his)\b", memoir, re.I))
    report["checks"]["memoir_mentions_ruth_or_el_paso_or_radio"] = bool(
        re.search(r"Ruth|El Paso|radio", memoir))
    report["checks"]["repeated_4gram_rate_memoir"] = repeated_ngram_rate(memoir, 4)
    os.makedirs(os.path.join(ROOT, "proof"), exist_ok=True)
    with open(os.path.join(ROOT, "proof", "eval-report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))
    for name, text in report["samples"].items():
        print(f"\n--- sample: {name} ---\n{text}")


def repeated_ngram_rate(text, n):
    words = text.split()
    if len(words) < n + 1:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return round(1 - len(set(grams)) / len(grams), 3)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else os.path.join(ROOT, "checkpoints", "latest.pt"))
