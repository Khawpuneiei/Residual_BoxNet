"""A6 only. Force an answer at four token boundaries in the same reasoning trace."""
import random
from collections import defaultdict

from . import label
from .io import RUNS, key, write, write_rows, rows


def generate(model, prompts, options):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", max_model_len=6144,
              gpu_memory_utilization=options["gpu_mem"], max_num_seqs=options["max_num_seqs"],
              enable_prefix_caching=True)
    sampling = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=800,
                               seed=i // 4 + 17) for i in range(len(prompts))]
    return [r.outputs[0].text for r in llm.generate(prompts, sampling, use_tqdm=False)]


def early_exit(model, problems, traces, labels, tokenizer, options):
    path = RUNS / "S3" / "probe.jsonl"
    if not path.exists():
        unsolved = sorted([t for t in labels if t["label"] != "solved"], key=key)
        if len(unsolved) < 100:
            raise ValueError("A6 needs 100 unsolved traces")
        sample = random.Random(7).sample(unsolved, 100)
        ps = {p["id"]: p for p in problems}
        originals = {key(t): t for t in traces}
        prompts = []
        for t in sample:
            thought = t["text"].rsplit(label.END, 1)[0]
            ids = tokenizer.encode(thought, add_special_tokens=False)
            for quarter in range(1, 5):
                part = tokenizer.decode(ids[:len(ids) * quarter // 4])
                prompts.append(originals[key(t)]["prompt"] + part + "\n</think>\n\n")
        outputs = generate(model, prompts, options)
        records = []
        for i, answer in enumerate(outputs):
            t = sample[i // 4]
            info = label.label_trace("boxnet", ps[t["id"]], "</think>\n\n" + answer, "stop")
            records.append({"id": t["id"], "sample": t["sample"], "cut": (i % 4 + 1) * 25,
                            "answer": answer, "ok": info["label"] == "solved"})
        if len(records) != 400:
            raise ValueError("incomplete early-exit probe")
        write_rows(path, records)
    outcomes = defaultdict(dict)
    for r in rows(path):
        outcomes[key(r)][r["cut"]] = r["ok"]
    count = sum(any(d[x] for x in (25, 50, 75)) and not d[100] for d in outcomes.values())
    result = {"earlier_only": count, "n": len(outcomes), "threshold_met": count >= 15}
    write(RUNS / "S3" / "probe.json", result)
    return result
