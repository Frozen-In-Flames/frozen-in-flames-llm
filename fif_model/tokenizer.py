"""Own byte-level BPE tokenizer for the Frozen In Flames
owned-architecture language model. No third-party tokenizer,
vocabulary, or merges:
the vocabulary is learned from Aries Hilton's own corpus only.
"""
import json
import re
from collections import Counter

# Pre-tokenization split: words, numbers, punctuation runs, whitespace.
SPLIT_RE = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")

SPECIALS = ["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


class BPETokenizer:
    def __init__(self):
        self.merges = {}          # (id, id) -> new id
        self.vocab = {}           # id -> bytes
        self.special_ids = {}

    # ---- training -------------------------------------------------
    def train(self, text, vocab_size):
        assert vocab_size >= 256 + len(SPECIALS)
        chunks = SPLIT_RE.findall(text)
        counts = Counter(chunks)
        # word -> list of byte ids
        words = {w: list(w.encode("utf-8")) for w in counts}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}
        num_merges = vocab_size - 256 - len(SPECIALS)
        # Incremental pair index: pair -> set of words containing it.
        from collections import defaultdict
        pair_words = defaultdict(set)
        pair_counts = Counter()
        for w, ids in words.items():
            for a, b in zip(ids, ids[1:]):
                pair_words[(a, b)].add(w)
                pair_counts[(a, b)] += counts[w]
        for m in range(num_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            if pair_counts[best] < 2:
                break
            new_id = 256 + m
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            affected = list(pair_words.pop(best, ()))
            del pair_counts[best]
            for w in affected:
                ids = words[w]
                # remove old pair contributions
                for a, b in zip(ids, ids[1:]):
                    if (a, b) != best and (a, b) in pair_counts:
                        pair_counts[(a, b)] -= counts[w]
                        pair_words[(a, b)].discard(w)
                out, i = [], 0
                while i < len(ids):
                    if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(ids[i])
                        i += 1
                words[w] = out
                for a, b in zip(out, out[1:]):
                    pair_words[(a, b)].add(w)
                    pair_counts[(a, b)] += counts[w]
        base = 256 + len(self.merges)
        self.special_ids = {s: base + i for i, s in enumerate(SPECIALS)}
        return self

    # ---- encode / decode ------------------------------------------
    def _encode_chunk(self, chunk):
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pairs = [(self.merges.get((a, b), 10 ** 9), i)
                     for i, (a, b) in enumerate(zip(ids, ids[1:]))]
            rank, i = min(pairs)
            if rank == 10 ** 9:
                break
            ids = ids[:i] + [rank] + ids[i + 2:]
        return ids

    def encode(self, text, allowed_specials=True):
        if allowed_specials:
            parts = re.split("(" + "|".join(re.escape(s) for s in SPECIALS) + ")", text)
        else:
            parts = [text]
        out = []
        for part in parts:
            if part in self.special_ids:
                out.append(self.special_ids[part])
            elif part:
                for chunk in SPLIT_RE.findall(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids):
        inv_special = {v: k for k, v in self.special_ids.items()}
        buf = bytearray()
        pieces = []
        for i in ids:
            if i in inv_special:
                if buf:
                    pieces.append(bytes(buf).decode("utf-8", errors="replace"))
                    buf = bytearray()
                pieces.append(inv_special[i])
            else:
                buf.extend(self.vocab[i])
        if buf:
            pieces.append(bytes(buf).decode("utf-8", errors="replace"))
        return "".join(pieces)

    @property
    def vocab_size(self):
        return 256 + len(self.merges) + len(SPECIALS)

    # ---- persistence ----------------------------------------------
    def save(self, path):
        data = {
            "merges": [[a, b, new] for (a, b), new in
                       sorted(self.merges.items(), key=lambda kv: kv[1])],
            "specials": SPECIALS,
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        tok = cls()
        tok.vocab = {i: bytes([i]) for i in range(256)}
        tok.merges = {}
        for a, b, new in data["merges"]:
            tok.merges[(a, b)] = new
            tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
        base = 256 + len(tok.merges)
        tok.special_ids = {s: base + i for i, s in enumerate(data["specials"])}
        return tok
