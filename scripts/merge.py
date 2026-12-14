"""soup: weighted sum of LoRA deltas, kept as one adapter.  bake: write base + adapter as a full model."""
import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def soup(base, paths, weights, out):
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    m = PeftModel.from_pretrained(m, paths[0], adapter_name="a0")
    for i, p in enumerate(paths[1:], 1): m.load_adapter(p, adapter_name=f"a{i}")
    # "cat" is the exact weighted sum of the deltas. "linear" mixes A and B factors and is not.
    m.add_weighted_adapter([f"a{i}" for i in range(len(paths))], weights, "soup", combination_type="cat")
    m.set_adapter("soup"); m.save_pretrained(out, selected_adapters=["soup"]); return m


def bake(base, path, out):
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    m = PeftModel.from_pretrained(m, path).merge_and_unload().to(torch.bfloat16)
    m.save_pretrained(out); AutoTokenizer.from_pretrained(base).save_pretrained(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["soup", "bake"]); a.add_argument("--base", required=True)
    a.add_argument("--adapters", nargs="+", required=True); a.add_argument("--weights", nargs="+", type=float); a.add_argument("--out", required=True)
    a = a.parse_args()
    soup(a.base, a.adapters, a.weights, a.out) if a.cmd == "soup" else bake(a.base, a.adapters[0], a.out)
