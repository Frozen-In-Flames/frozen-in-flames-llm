import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fif_model.tokenizer import BPETokenizer


def test_bpe_roundtrip_and_specials():
    tok = BPETokenizer().train(
        "The porch light burned all winter. The porch light burned. " * 50, 512)
    text = "The porch light burned<|endoftext|>winter."
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.special_ids["<|endoftext|>"] in ids


def test_bpe_save_load(tmp_path=None):
    tok = BPETokenizer().train("alpha beta gamma alpha beta " * 100, 400)
    path = "/tmp/fif-tokenizer-test.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode("alpha beta") == tok.encode("alpha beta")
    assert loaded.vocab_size == tok.vocab_size


def test_model_forward_and_generate():
    import torch
    from fif_model.model import FIFModel, ModelConfig
    cfg = ModelConfig(vocab_size=512, block_size=64, n_layer=2, n_head=4, n_embd=128)
    model = FIFModel(cfg)
    x = torch.randint(0, 512, (2, 32))
    logits, loss = model(x, x)
    assert logits.shape == (2, 32, 512)
    assert loss.item() > 0
    out = model.generate(x[:1, :4], 8)
    assert out.shape == (1, 12)


if __name__ == "__main__":
    test_bpe_roundtrip_and_specials()
    test_bpe_save_load()
    test_model_forward_and_generate()
    print("3 tests passed")
