"""Generate traces with vLLM. Resumable: finished (id, sample) pairs are skipped."""
import argparse, json, time
from pathlib import Path
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from rg import boxnet, gsm8k


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--task", choices=["boxnet", "gsm8k"], required=True); a.add_argument("--problems", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default="Qwen/Qwen3-1.7B"); a.add_argument("--adapter"); a.add_argument("--k", type=int, required=True); a.add_argument("--seed", type=int, required=True)
    a.add_argument("--max-tokens", type=int, default=4096); a.add_argument("--max-num-seqs", type=int, default=24); a.add_argument("--gpu-mem", type=float, default=0.88)
    a = a.parse_args(); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    ps = [json.loads(l) for l in open(a.problems, encoding="utf-8")]
    done = set()
    if out.exists():
        good = [l for l in open(out, encoding="utf-8") if l.endswith("\n")]        # drop a half-written last line
        done = {(r["id"], r["sample"]) for r in map(json.loads, good)}
        out.write_text("".join(good), encoding="utf-8")
    todo = [(p, s) for s in range(a.k) for p in ps if (p["id"], s) not in done]
    print(f"todo {len(todo)} done {len(done)}", flush=True)
    if not todo: return
    tok = AutoTokenizer.from_pretrained(a.model)
    ask = boxnet.prompt if a.task == "boxnet" else (lambda p: gsm8k.prompt(p["question"]))
    chat = lambda p: tok.apply_chat_template([{"role": "user", "content": ask(p)}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_tokens + 1024, max_num_seqs=a.max_num_seqs,
              enable_prefix_caching=True, enable_lora=bool(a.adapter), max_lora_rank=32)
    lora = LoRARequest("adapter", 1, str(Path(a.adapter).resolve())) if a.adapter else None
    size, t0, toks = a.max_num_seqs * 4, time.time(), 0
    for i in range(0, len(todo), size):
        part = todo[i:i + size]
        sp = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.max_tokens, skip_special_tokens=True,
                             seed=a.seed * 1_000_003 + s * 10_007 + j + i) for j, (_, s) in enumerate(part)]
        prompts = [chat(p) for p, _ in part]
        res = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
        with open(out, "a", encoding="utf-8") as f:
            for (p, s), pr, r in zip(part, prompts, res):
                o = r.outputs[0]; toks += len(o.token_ids)
                f.write(json.dumps({"id": p["id"], "sample": s, "prompt": pr, "text": o.text, "finish_reason": o.finish_reason, "n_tokens": len(o.token_ids)}, ensure_ascii=False) + "\n")
        n, sec = min(i + size, len(todo)), time.time() - t0
        json.dump({"file": str(out), "done": n + len(done), "total": len(todo) + len(done), "tok_s": round(toks / sec), "eta_min": round(sec / n * (len(todo) - n) / 60), "time": time.strftime("%F %T")}, open("runs/heartbeat.json", "w"))
        print(open("runs/heartbeat.json").read(), flush=True)


if __name__ == "__main__": main()
