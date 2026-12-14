"""Optional, offline integration check. No pretrained weights or datasets required."""
import json
import sys

import numpy as np
import pytest


def test_tiny_qwen_training_and_merge(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import PeftModel
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (AutoModelForCausalLM, PreTrainedTokenizerFast,
                              Qwen3Config, Qwen3ForCausalLM)
    from rg import losses, router
    from scripts import merge, train

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(7)
    base = str(tmp_path / "tiny")
    encoder = Tokenizer(models.WordLevel(
        {"<unk>": 0, "solve": 1, "one": 2, "two": 3, "<|im_end|>": 4}, unk_token="<unk>"))
    encoder.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=encoder, unk_token="<unk>", eos_token="<|im_end|>")
    tok.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    tok.save_pretrained(base)
    cfg = Qwen3Config(vocab_size=5, hidden_size=16, intermediate_size=32, head_dim=8,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      tie_word_embeddings=False)
    model = Qwen3ForCausalLM(cfg).eval()
    model.save_pretrained(base)
    ref = model(input_ids=torch.tensor([[1, 2, 3]]), labels=torch.tensor([[-100, 2, 3]])).loss
    assert losses.mean_loss(model, tok, "solve", "one two") == pytest.approx(ref.item(), abs=1e-5)
    scores = losses.compute(base, [{"id": "p", "question": "solve", "solution": "1\n#### 1", "gold": 1}])
    assert np.isfinite([scores[0]["clean"], scores[0]["wrong"]]).all()
    assert router.features(base, {"p": "solve one"})["p"].shape == (16,)
    paths = []
    for i, word in enumerate(["one", "two"]):
        path = str(tmp_path / word)
        records = tmp_path / f"{word}.jsonl"
        records.write_text(json.dumps({"prompt": "solve", "target": word}) + "\n", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["train", "--model", base, "--data", str(records),
                                         "--out", path, "--seed", str(i), "--rank", "2"])
        train.main()
        paths.append(path)
        assert json.loads((tmp_path / word / "train_summary.json").read_text())["steps"] == 1
    out = tmp_path / "mix"
    mix = merge.soup(base, paths, [0.7, 0.7], str(out))
    for layer in mix.modules():
        if hasattr(layer, "get_delta_weight"):
            expected = 0.7 * (layer.get_delta_weight("a0") + layer.get_delta_weight("a1"))
            torch.testing.assert_close(layer.get_delta_weight("soup"), expected, atol=1e-7, rtol=1e-5)
    assert (out / "soup" / "adapter_config.json").exists()
    reloaded = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), out / "soup")
    x = torch.tensor([[1, 2]])
    torch.testing.assert_close(mix.eval()(x).logits, reloaded.eval()(x).logits)
    merge.bake(base, str(out / "soup"), str(tmp_path / "baked"))
    baked = AutoModelForCausalLM.from_pretrained(tmp_path / "baked")
    torch.testing.assert_close(baked(x).logits, mix(x).logits, atol=0.005, rtol=0.01)
