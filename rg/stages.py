"""Experiment definitions. All choices use the pool and validation set until S9."""
from collections import Counter

from . import audit, backend, boxnet, data, gates, losses, metrics, probe, router, schedule, training
from .io import DATA, RUNS, artifacts, key, read, rows, write, write_rows
from .workflow import GateFailure, Workflow, prompts, saved


def pool():
    parts = read(RUNS / "S3" / "diagnosis.json")["parts"]
    ps, traces, labels, groups = [], [], [], {}
    for split in parts:
        ps.extend(rows(DATA / f"box_{split}.jsonl"))
        t, l, g, _ = saved("S3", "base", split)
        traces.extend(t)
        labels.extend(l)
        groups.update(g)
    return ps, traces, labels, groups


class Experiment(Workflow):
    def S0(self):
        backend.preflight(self.cfg)
        return "PASS", "environment, tests and initial splits ready"

    def smoke(self, model, prefix):
        limit = self.cfg["max_tokens"]
        attempts = [(2, limit), (2, 6144), (1, 6144)]
        for level, n in attempts:
            split = f"smoke{level}"
            ps = rows(DATA / f"box_{split}.jsonl")
            arm = prefix if n == limit else f"{prefix}_long"
            labels = self.roll(arm, split, ps, 2, model=model, limit=n)[1]
            finished = [r for r in labels if not r["truncated"]]
            result = gates.g1_smoke(len(finished), sum(r["has_final"] for r in finished))
            self.log(f"G1 {arm} {split}", result)
            if not result[1].startswith("A1:"):
                break
        return result

    def S1(self):
        return self.smoke(self.base, "base")

    def S2(self):
        for arm, model in [("base", self.base), ("small", "Qwen/Qwen3-0.6B")]:
            if arm == "small":
                decision = self.smoke(model, arm)
                if decision[0] != "PASS":
                    return decision
            accuracy = {}
            for level in boxnet.LEVELS:
                split = f"calib{level}"
                ps = rows(DATA / f"box_{split}.jsonl")
                accuracy[level] = self.roll(arm, split, ps, self.cfg["k"]["calib"], model=model)[3]["acc"]
            decision = self.log(f"G2 {arm}", gates.g2_level(accuracy))
            if decision[0] == "PASS":
                level = int(decision[1].split()[2])
                resolved = dict(self.cfg, level=level, model=model)
                write(RUNS / "config.json", resolved)
                for split in ("pool", "val"):
                    data.box_split(split, level, self.cfg["splits"][split])
                return decision
            if not decision[1].startswith("A3:"):
                break
        return decision

    def S3(self):
        parts, labels, groups, speeds = [], [], {}, []
        for split in ("pool", "extra"):
            ps = data.box_split(split, self.cfg["level"], self.cfg["splits"][split])
            _, labs, gs, m = self.roll("base", split, ps, self.cfg["k"]["pool"])
            parts.append(split)
            labels.extend(labs)
            groups.update(gs)
            if m["tok_s"]:
                speeds.append((sum(r["n_tokens"] for r in labs), m["tok_s"]))
            counts = Counter(groups.values())
            decision = self.log(f"G3 {split}", gates.g3_phenomenon(counts, len(groups)))
            if decision[0] != "EXTEND":
                break
        summary = metrics.describe(labels)
        speed = sum(n for n, s in speeds) / sum(n / s for n, s in speeds) if speeds else None
        write(self.dir / "diagnosis.json", dict(summary, parts=parts, counts=counts, tok_s=speed))
        plan = schedule.plan(self.cfg, len(groups), counts["nearly"] + counts["sometimes"],
                             summary["tokens_per_trace"], speed)
        write(self.dir / "schedule.json", plan)
        print("Remaining work", plan, flush=True)
        if decision[1].startswith("A6:"):
            ps, traces, labels, _ = pool()
            result = probe.early_exit(self.base, ps, traces, labels,
                                      backend.tokenizer(self.base), self.options)
            return "FAIL", f"A6: early-exit probe {result}, escalate"
        return decision

    def S4(self):
        ps, _, labels, _ = pool()
        decision = self.log("G4", audit.review(ps, labels))
        if decision[1].startswith("A8:"):
            return "FAIL", "A8: inspect disagreements in runs/S4/summary.json and escalate"
        return decision

    def S5(self):
        problems = rows(DATA / "gsm_planted.jsonl")
        if "planted_150" in self.cuts:
            problems = problems[:150]
        labels = self.roll("base", "planted", problems, self.cfg["k"]["planted"], task="gsm8k")[1]
        path = self.dir / "losses.jsonl"
        if not path.exists():
            write_rows(path, losses.compute(self.base, problems))
        write(self.dir / "planted.json", losses.simulate(problems, labels, rows(path)))
        return "PASS", "planted-label simulation complete"

    def S6(self):
        _, traces, labels, groups = pool()
        lookup = prompts(traces)
        small = []
        for name in ("A", "B", "R"):
            info = training.build(name, labels, groups, lookup, self.cfg["budget_tokens"][name])
            print(name, info, flush=True)
            if info["traces"] < 60:
                small.append(name)
        if small:
            return "FAIL", "under 60 distinct training traces for " + ", ".join(small)
        return "PASS", "training files ready"

    def S7(self):
        paths = {name: str(self.train(name)) for name in ("A", "B", "R")}
        write(self.dir / "adapters.json", paths)
        return "PASS", "G5 passed for A, B and Random"

    def S8(self):
        ps = rows(DATA / "box_val.jsonl")
        reference = self.roll("base", "val", ps, self.cfg["k"]["val"])[3]
        paths = read(RUNS / "S7" / "adapters.json")
        half = set()
        # If a source adapter changes, rebuild and revalidate every affected soup.
        while True:
            retry = set()
            for name in ("A", "B", "R"):
                if name in half:
                    paths[name] = str(self.train(name, half=True))
                tag = name + ("_half" if name in half else "")
                _, (gate, action) = self.val(tag, ps, reference, adapter=paths[name])
                if gate == "FAIL":
                    if name in half:
                        raise GateFailure(f"{name} {action}")
                    retry.add(name)
            if retry:
                half.update(retry)
                continue
            scores, soups = {}, {}
            suffix = "".join(sorted(half & {"A", "B"}))
            for w in self.cfg["soup_weights"]:
                tag = f"soup_{w}" + (f"_half{suffix}" if suffix else "")
                soup = backend.merge(self.base, [paths["A"], paths["B"]], self.dir / tag, w)
                score, (gate, action) = self.val(tag, ps, reference, adapter=soup)
                if gate == "FAIL":
                    retry = {"A", "B"} - half
                    if not retry:
                        raise GateFailure(f"{tag} {action}")
                    break
                soups[w] = str(soup)
                scores[w] = score
            if not retry:
                break
            half.update(retry)
        choice = metrics.choose_soup(scores)
        paths["soup"] = soups[choice]
        write(self.dir / "choice.json", {"weight": choice, "scores": scores, "adapters": paths})
        return "PASS", f"G6 complete, validation selected weight {choice}"

    def S9(self):
        cfg = self.cfg
        ps = data.box_split("test", cfg["level"], cfg["splits"]["test"])
        data.gsm_split("retention", cfg["gsm8k"]["retention"])
        paths = read(RUNS / "S8" / "choice.json")["adapters"]
        for arm in ("base", "base2", "A", "B", "R", "soup"):
            self.test(arm, adapter=paths.get(arm))
        long = self.roll("base", "long", ps[:30], cfg["k"]["test"], limit=8192)[1]
        original = {key(r): r for r in rows(artifacts("S9", "base", "test")[1])}
        lost = [r for r in long if original[key(r)]["label"] == "lost_truncated"]
        write(self.dir / "long.json", {"puzzles": min(30, len(ps)), "lost": len(lost),
                                        "recovered": sum(r["label"] == "solved" for r in lost)})
        return "PASS", "held-out evaluation and length sensitivity complete"

    def S10(self):
        _, traces, _, groups = pool()
        inputs = prompts(traces)
        arms, ids = {}, []
        splits = ["test"] if "retention_A_B" in self.cuts else ["test", "retention"]
        for split in splits:
            test_prompts = prompts(rows(artifacts("S9", "base", split)[0]))
            inputs.update(test_prompts)
            ids.extend(test_prompts)
            arms[split] = {a: rows(artifacts("S9", a, split)[1]) for a in router.ARMS}
        choices, result = router.fit_predict(groups, router.features(self.base, inputs), ids)
        write(self.dir / "router.json", dict(result, choices=choices))
        for split, source in arms.items():
            for name, take in [("router", choices), ("oracle", router.oracle(source))]:
                selected = router.reuse(source, take)
                _, labeled, _, summary = artifacts("S10", name, split)
                write_rows(labeled, selected)
                write(summary, metrics.describe(selected))
                if name == "oracle":
                    write(self.dir / f"oracle_{split}.json", take)
        return "PASS", "router and oracle reuse S9 draws"

    def finish_variant(self, arm, name, model=None):
        ps = rows(DATA / "box_val.jsonl")
        reference = read(artifacts("S8", "base", "val")[3])
        for half in (False, True):
            adapter = self.train(name, model=model, half=half)
            tag = arm + ("_half" if half else "")
            if model:
                baked = backend.merge(model, [adapter], self.dir / f"baked_{tag}")
                args = {"model": baked}
            else:
                args = {"adapter": adapter}
            _, (gate, action) = self.val(tag, ps, reference, **args)
            if gate != "FAIL":
                self.test(arm, **args)
                return gate, action
        raise GateFailure(f"{arm} {action}")

    def S11(self):
        if "S11" in self.cuts:
            return "PASS", "skipped per 30-hour rule"
        ps, _, _, groups = pool()
        paths = read(RUNS / "S8" / "choice.json")["adapters"]
        labels, lookup = [], {}
        for arm, group in [("A", "nearly"), ("B", "sometimes")]:
            subset = [p for p in ps if groups[p["id"]] == group]
            traces, labs, _, _ = self.roll(arm, f"teacher_{arm}", subset, self.cfg["k"]["teacher"],
                                          adapter=paths[arm])
            labels.extend(labs)
            lookup.update(prompts(traces))
        training.build("D", labels, groups, lookup, self.cfg["budget_tokens"]["D"])
        return self.finish_variant("D", "D")

    def S12(self):
        if "S12" in self.cuts:
            return "PASS", "skipped per 30-hour rule"
        ps, _, _, initial = pool()
        adapter = read(RUNS / "S8" / "choice.json")["adapters"]["A"]
        baked = backend.merge(self.base, [adapter], self.dir / "baked_A")
        traces, labs, groups, _ = self.roll("baked_A", "rediagnose", ps,
                                           self.cfg["k"]["rediagnose"], model=baked)
        eligible = [r for r in labs if initial[r["id"]] != "never"]
        training.build("B2", eligible, groups, prompts(traces), self.cfg["budget_tokens"]["B2"])
        return self.finish_variant("sequential", "B2", model=baked)

    def S13(self):
        from .report import generate
        generate()
        return "PASS", "runs/REPORT.md ready for human review"
