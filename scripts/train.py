"""LoRA SFT on (prompt, target) pairs. Batch 1 + gradient accumulation. Loss on target tokens only."""
import argparse, json, math, random, time
from pathlib import Path
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, row, max_len):
    p = tok(row["prompt"], add_special_tokens=False).input_ids
    t = tok(row["target"], add_special_tokens=False).input_ids + [tok.convert_tokens_to_ids("<|im_end|>")]
    return (p, t) if len(p) + len(t) <= max_len else None      # never truncate: a cut target teaches bad endings


def step_loss(model, p, t, device, chunk=1024):
    """Forward the body once, then the LM head on target positions in chunks, so logits never fill the GPU."""
    ids = torch.tensor([p + t], device=device)
    lm = model.get_base_model()
    h = lm.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(p) - 1:-1]
    y = torch.tensor(t, device=device)
    f = lambda a, b: F.cross_entropy(lm.lm_head(a).float(), b, reduction="sum")
    return sum(torch.utils.checkpoint.checkpoint(f, h[i:i + chunk], y[i:i + chunk], use_reentrant=False) for i in range(0, len(t), chunk)) / len(t)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True); a.add_argument("--data", required=True); a.add_argument("--out", required=True)
    a.add_argument("--lr", type=float, default=1e-4); a.add_argument("--accum", type=int, default=8); a.add_argument("--rank", type=int, default=16)
    a.add_argument("--max-len", type=int, default=5120); a.add_argument("--seed", type=int, default=0); a.add_argument("--limit", type=int, default=0)
    a = a.parse_args(); torch.manual_seed(a.seed); dev = "cuda" if torch.cuda.is_available() else "cpu"; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    enc = [e for r in rows if (e := encode(tok, r, a.max_len))]; dropped = len(rows) - len(enc)
    random.Random(a.seed).shuffle(enc); enc = enc[:a.limit] if a.limit else enc
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt, low_cpu_mem_usage=True).to(dev)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.enable_input_require_grads()
    m = get_peft_model(m, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"))
    ps = [p for p in m.parameters() if p.requires_grad]
    for p in ps: p.data = p.data.float()
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.0); total = math.ceil(len(enc) / a.accum); log, t0 = [], time.time(); m.train()
    for s in range(total):
        for g in opt.param_groups: g["lr"] = a.lr * min(1, (s + 1) / max(1, total // 10)) * max(0.1, 1 - s / total)
        batch, tot = enc[s * a.accum:(s + 1) * a.accum], 0.0
        for p, t in batch:
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"): loss = step_loss(m, p, t, dev) / len(batch)
            loss.backward(); tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(ps, 1.0).item(); bad = not math.isfinite(tot) or not math.isfinite(gn)
        if not bad: opt.step()
        opt.zero_grad(set_to_none=True)
        log.append({"step": s + 1, "total": total, "loss": tot, "grad": gn, "sec": round(time.time() - t0), "vram_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if dev == "cuda" else 0})
        print(json.dumps(log[-1]), flush=True)
        if bad: break
        if (s + 1) % 50 == 0: m.save_pretrained(out)
    if not bad: m.save_pretrained(out)
    k = max(1, len(log) // 10); mean = lambda x: sum(r["loss"] for r in x) / len(x)
    json.dump({"steps": len(log), "planned": total, "dropped_too_long": dropped, "nan": bad, "first_loss": mean(log[:k]), "last_loss": mean(log[-k:]),
               "vram_gb": log[-1]["vram_gb"]}, open(out / "train_summary.json", "w"), indent=1)


if __name__ == "__main__": main()
