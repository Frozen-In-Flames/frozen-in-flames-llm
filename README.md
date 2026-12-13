# Frozen In Flames LLM

Owned-architecture language model by and for Aries Drake Hilton:
his decoder-only transformer, his byte-level BPE tokenizer, his
weights, trained only on his corpus.
No third-party model dependency anywhere in the stack: no borrowed
base model, no borrowed tokenizer, no borrowed weights, no imported
guardrails.

## Model card

- Technical identity: owned-architecture decoder-only transformer
  with an own byte-level BPE tokenizer.
- Training basis: random initialization, then training only on
  Aries Hilton's corpus.
- Dependency basis: no third-party base model, tokenizer, weights,
  configuration, or guardrails.
- Scale: 17,308,032 parameters, 8,192-token vocabulary, 512-token
  context.

## Correction of record (Dec 12, 2026)

The original demand was to train his own model on his finished books
plus his rules, guidelines, frameworks, and failsafes, then fine-tune
his model incrementally as each remaining book finishes, with the
whole multi-modal system built before the Azure trial expires
Dec 22, 2026.

What was done first instead was a LoRA fine-tune of a third-party
base model, published under this name. He did not ask for a
third-party model and he did not ask for its guardrails.
Fine-tuning that model imported its built-in guardrails and behavior
into work built on his intellectual property, and naming it the
Frozen In Flames LLM made his work appear dependent on and owned by
a third party. A fine-tune is not an LLM. That post has been renamed
and relabeled as what it is, a separate adapter achievement:
https://github.com/Frozen-In-Flames/survey-book-lora-adapter

This repository is the correction. The Frozen In Flames LLM is the
owned-architecture, own-tokenizer, corpus-trained model below.
Fine-tuning as books land applies to this checkpoint. Authorship and copyright in the books, the
corpus, and this model are Aries Hilton's.

## Claims

1. A decoder-only transformer with owned architecture implemented
   in this repository (`fif_model/model.py`): rotary position embeddings,
   RMSNorm, SwiGLU feed-forward, tied embeddings, randomly
   initialized, 17,308,032 parameters.
2. An own byte-level BPE tokenizer implemented in this repository
   (`fif_model/tokenizer.py`), vocabulary learned only from his
   corpus, 8,192 tokens.
3. Training data only from his own work: corrected editions of the
   four training-eligible published books (The Porch Light, The
   Cold Room, The Keeping Book, The Keeping Table), six genre packs,
   seven survey files, eight failsafe files including the defect
   record and gate checkers, and 400 survey-to-page pairs.
   Gate-failing editions are excluded until corrected editions clear
   their gates. 641,156 tokens total, 609,280 train, 31,744 held out.
4. Incremental fine-tuning of this checkpoint as each remaining
   book publishes and clears its gates, and growth as Takeout text
   is captured and cleaned.

## Implications

Ownership is unambiguous. Every parameter descends from random
initialization in this code and gradient steps on his corpus.
Nothing in the stack can impose a third party's guardrails, license
terms, or ownership claims on his intellectual property. The model
is small because the corpus and the CPU estate are what they are
today; it grows on the same schedule the books and data land, which
is the design.

## Methods

- Architecture: 8 layers, 6 heads, 384 embedding width, 512-token
  context, tied input/output embeddings.
- Training: AdamW, learning rate 3e-4 with warmup and cosine decay,
  batch 16 by 512 tokens, bf16 autocast on CPU, Azure fif-host.
- Held-out evaluation: 5 percent of 512-token blocks, deterministic
  split, perplexity reported per epoch in `proof/eval-report.json`.
- Generation checks: memoir page for a synthetic respondent,
  devotional, cookbook, framework prompts; gender-consistency and
  repetition measured, reported whether favorable or not.

## Proofs

See `proof/eval-report.json` for the loss curve, held-out
perplexity, generated samples, and checks, and the release assets
for the checkpoint and tokenizer with sha256 hashes. Tests in
`tests/test_owned_model.py` cover tokenizer round-trip, specials,
save/load, model forward, and generation.

## Honest limits

17.3M parameters trained on 641k tokens is a small model. It will
learn the surface of the corpus, genre shapes, names, and phrasing,
and it will not match a multi-billion-parameter model on coherence,
factual recall, or any-respondent generalization. Those are measured
and reported, not claimed. The growth path is the point: each
corrected book, the Takeout text corpus, and larger compute raise
the ceiling, and every step remains his.

## Growth plan

1. Per-book incremental fine-tune of this checkpoint as each of the
   remaining books publishes and clears gates.
2. Corpus expansion from captured Takeout text, cleaned and
   deduplicated, tokenizer retrained or extended on his data only.
3. Scale width, depth, and context as compute allows; export and
   hash-verify every checkpoint off Azure before Dec 22, 2026.
4. Multi-modal capstone: this text model with his voice model and
   video model, all owned, no third-party dependency.

## License

Copyright Aries Drake Hilton. All rights reserved unless a release
states otherwise.

## First checkpoint results (v0.1.0, Dec 12-13, 2026)

Trained 10 epochs, 740 steps, 13,716 seconds on Azure fif-host CPU.
Initial held-out val loss 9.0845. Per epoch val loss: 6.2691,
5.1736, 4.5144, 4.1421, 3.8892, 3.7217, 3.5928, 3.5064, 3.4620,
3.4178 (perplexity 30.5). Independent held-out re-evaluation:
loss 3.4434, perplexity 31.29.

Generated samples show corpus surface learned (porch, screen door,
cast-iron skillet, genre framing) with weak coherence. Honest
checks: memoir synthetic-respondent sample did not mention the
supplied respondent facts and used 0 she/her against 2 he/him;
any-respondent generalization is unproven at this size. Repeated
4-gram rate 0.016. Full samples in proof/eval-report.json.

Checkpoint sha256
ee428bff38c2b79749e5f350349be0fdb74a86385648bd1f9048965bac306b77,
exported off Azure and hash-verified locally. Tokenizer sha256
8ae6b2c806eb4c8fe2d9e6c8fc9d8369de95e99fd7936b6bdcd19d73036f4761.
