# Multimodal Manifest — Frozen In Flames

**Published December 21, 2026 — publish word given by Aries.**

This manifest is the ledger for the Frozen In Flames multimodal system: which weights are owned, which are excluded, the primary base for each modality, how hashes are recorded, how the self-refinement loop is set up, and what gates a checkpoint must pass before promotion.

The rule this manifest enforces: **a modality is only called "owned" when its primary base is owned. Borrowed or third-party weights are listed as excluded and are never silently promoted into the owned stack.**

## Primary bases by modality

| Modality | Primary base | Status |
| --- | --- | --- |
| Text | Frozen In Flames LLM, **epoch 12** checkpoint | Owned primary base |
| Audio | **Concatenative** voice/audio base (owned recordings, unit selection/concatenation) | Owned primary base |
| Image | **SDF / phenogram** base (signed-distance-field / phenogram representation) | Owned primary base |
| Video | **FrameVAE** base | Owned primary base |

Related public work:

- Text: this repository, [frozen-in-flames-llm](https://github.com/Frozen-In-Flames/frozen-in-flames-llm)
- Voice/audio: [aries-voice-tts](https://github.com/Frozen-In-Flames/aries-voice-tts), [midi-tts](https://github.com/Frozen-In-Flames/midi-tts)
- Text-to-MIDI: [text-to-midi](https://github.com/Frozen-In-Flames/text-to-midi) — a genre prompt makes MIDI, and that MIDI drives the voice (see the pipeline documented in midi-tts)

## owned_weights vs excluded_weights ledger

### owned_weights

Weights and assets that are part of the owned stack. Each entry must have a recorded hash (see Hashes) before it can be promoted.

| ID | Modality | What it is | Hash recorded? |
| --- | --- | --- | --- |
| `text-epoch12` | Text | Frozen In Flames LLM epoch 12 checkpoint — primary text base | Required at promotion |
| `audio-concatenative` | Audio | Concatenative base built from owned recordings | Required at promotion |
| `image-sdf-phenogram` | Image | SDF/phenogram base | Required at promotion |
| `video-framevae` | Video | FrameVAE base | Required at promotion |

### excluded_weights

Third-party weights that may have been used for comparison, bootstrapping experiments, or reference, but are **not** part of the owned stack and must not be shipped, distilled into, or described as owned.

| ID | What it is | Disposition |
| --- | --- | --- |
| `piper` | Piper TTS weights | **Excluded** — not an owned base; not to be promoted into the audio stack |
| `qwen` | Qwen model weights | **Excluded** — not an owned base; not to be promoted into the text/multimodal stack |

Any future third-party weight must be added to `excluded_weights` first, with its source and license noted, before any experiment uses it. Moving an entry from `excluded_weights` to `owned_weights` requires it to actually become owned (trained/built from owned material) plus a promotion-gate pass — relabeling alone is never sufficient.

## Hashes

Every owned checkpoint is identified by a SHA-256 hash recorded in this manifest at promotion time. A checkpoint without a recorded hash is a candidate, not a release.

| ID | SHA-256 | Recorded |
| --- | --- | --- |
| `text-epoch12` | _to be recorded at promotion — not yet published in this manifest_ | Pending |
| `audio-concatenative` | _to be recorded at promotion_ | Pending |
| `image-sdf-phenogram` | _to be recorded at promotion_ | Pending |
| `video-framevae` | _to be recorded at promotion_ | Pending |

Honest-label note: hashes are deliberately **not** invented here. Where a hash has not been published, this manifest says so. Any hash recorded elsewhere in this repository belongs to the checkpoint it names there and must not be attributed to a different checkpoint (for example, an earlier text checkpoint's hash is not the epoch 12 hash). Verify any hash against the file it names before trusting it; if a published hash and a file disagree, the entry fails its promotion gate until resolved.

Hash procedure:

1. Freeze the exact checkpoint file(s) to be promoted.
2. Compute SHA-256 over the file bytes (`sha256sum <file>` or equivalent).
3. Record hash, file name, size, date, and training run identifier in the table above in the same commit that announces the promotion.
4. Re-verify the hash on download/release; a mismatch blocks release.

## Self-refinement loop setup

The system improves through a closed loop in which owned bases generate, score, and refine their own outputs — without importing excluded weights into the loop.

1. **Generate** — the current promoted base for a modality produces candidate outputs (text continuations, audio renders, images, video frames) from owned prompts/corpus material.
2. **Score** — candidates are scored against owned criteria: held-out owned data, consistency with the corpus/voice/visual identity, and human review by Aries for anything that will train the next round.
3. **Select** — only candidates passing the scoring threshold enter the refinement set; failures are logged with reasons, not silently dropped.
4. **Refine** — the next checkpoint trains/fine-tunes from the current owned base on owned data plus the selected refinement set. Excluded weights (Piper, Qwen, or any future `excluded_weights` entry) are not teachers, filters, or data sources in this loop.
5. **Evaluate** — the refined candidate is compared against the current promoted base on the same held-out owned evaluation set.
6. **Promote or roll back** — promotion only through the gates below; otherwise the candidate is archived with its scores and the promoted base is unchanged.

Loop hygiene:

- Every loop iteration records: base checkpoint ID + hash, refinement-set size and source, scoring criteria version, and evaluation results.
- Self-generated data is labeled as self-generated; it never masquerades as new human/owned source material.
- If scores regress for two consecutive iterations, the loop pauses for human review instead of compounding its own errors.

## Promotion gates

A candidate checkpoint is promoted to primary base for its modality only when **all** gates pass:

1. **Provenance gate** — training/build lineage traces only to owned material and owned bases; no `excluded_weights` entry (Piper, Qwen, etc.) in the lineage.
2. **Hash gate** — SHA-256 recorded in this manifest and re-verified against the frozen file.
3. **Evaluation gate** — meets or beats the current promoted base on the held-out owned evaluation set for its modality, with results recorded.
4. **Regression gate** — no material regression on identity/consistency checks (voice, style, visual identity) as judged in human review.
5. **Ledger gate** — `owned_weights` / `excluded_weights` tables updated in the same commit; the previous primary base is demoted to archived status, not deleted from the record.
6. **Honest-label gate** — public descriptions match reality: prototypes are called prototypes, limitations (for example, formants shifting in the current MIDI TTS prototype) are stated, and no excluded weight is implied to be owned.

If any gate fails, the candidate stays a candidate. There is no partial promotion.

## Change log

- **2026-12-21** — Manifest first published: primary bases declared (text epoch 12, audio concatenative, image SDF/phenogram, video FrameVAE), Piper and Qwen recorded as excluded, hash procedure, self-refinement loop, and promotion gates established. Checkpoint hashes pending recording at promotion.
