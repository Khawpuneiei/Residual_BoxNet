"""Teacher-forced, target-only mean negative log likelihood for the H1 control."""
import random
import re
from collections import defaultdict

from . import gsm8k, planted
from .io import key


def number(x):
    return str(int(x)) if x == int(x) else str(x)


def targets(problem, i):
    body = problem["solution"].rsplit("####", 1)[0].rstrip()
    gold = problem["gold"]
    wrong = gsm8k.wrong_answer(gold, random.Random(i))
    changed = body
    for match in reversed(list(re.finditer(gsm8k.NUM, body))):
        if gsm8k.norm(match.group()) == gold:
            replacement = ("$" if "$" in match.group() else "") + number(wrong)
            if match.group().endswith(","):
                replacement += ","
            changed = body[:match.start()] + replacement + body[match.end():]
            break
    return tuple(f"{s}\n\\boxed{{{number(x)}}}" for s, x in [(body, gold), (changed, wrong)])


def mean_loss(model, tokenizer, prompt, answer):
    import torch
    from torch.nn.functional import cross_entropy

    p = tokenizer.encode(prompt, add_special_tokens=False)
    t = tokenizer.encode(answer, add_special_tokens=False)
    x = torch.tensor([p + t], device=model.device)
    with torch.inference_mode():
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p) - 1:-1]
        y = x[0, len(p):]
        loss = sum(cross_entropy(model.lm_head(h[j:j + 256]).float(), y[j:j + 256], reduction="sum")
                   for j in range(0, len(t), 256))
    return loss.item() / len(t)


def compute(base, problems):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device).eval()
    result = []
    for i, p in enumerate(problems):
        prompt = tok.apply_chat_template([{"role": "user", "content": gsm8k.prompt(p["question"])}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        clean, wrong = (mean_loss(model, tok, prompt, a) for a in targets(p, i))
        result.append({"id": p["id"], "clean": clean, "wrong": wrong})
    return result


def simulate(problems, labels, scores):
    grouped = defaultdict(list)
    for row in sorted(labels, key=key):
        grouped[row["id"]].append(row)
    if [p["id"] for p in problems] != [s["id"] for s in scores]:
        raise ValueError("loss order must match planting indices")
    by_problem = [grouped[p["id"]] for p in problems]
    return planted.simulate(
        [p["gold"] for p in problems],
        [[r["candidate_values"] for r in sample] for sample in by_problem],
        [[r["final_value"] for r in sample] for sample in by_problem],
        [s["clean"] for s in scores], [s["wrong"] for s in scores],
    )
