#!/usr/bin/env python3
"""Second run: carry on from the first run's model, with human letters and emails added, then compare three versions.

It needs the first run's folder: it reads work/, results/ and downloads/ and writes
only to work2/ and results2/, so the first run's results stay as they are. Nothing is uploaded.
"""
import collections, html, importlib.util, json, platform, random, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("train", HERE / "train.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
import numpy as np
import torch

W1, OUT1 = HERE / "work", HERE / "results"
T.WORK, T.OUT, T.PEAK_LR = HERE / "work2", HERE / "results2", 1e-5
FIRST = OUT1 / "new-model" / T.WEIGHTS
FIRST_SHA = "b66c779cbdb5110b72d0f5a01f4cdc7823db69518f54cca173c7fcd05c097cde"
SEED = 4051
POOL_KINDS = {"qa": .19, "wikipedia": .18, "web_prose": .18, "scientific": .16, "news": .08, "books": .06, "creative": .06, "tech_qa": .04, "academic_body": .03, "reviews": .02}
N = {"pool": 14000, "hard_letters": 1500, "random_letters": 1500, "hard_other": 1500, "plain_human": 900, "new_ai": 3000, "ai_letters": 900, "edit_pairs": 1200, "other_pairs": 1350}
COURTESY = re.compile(r"\b(thank you for|thanks for|i hope (?:this|that|you|all)|hope (?:this|you|all)|i would (?:love|appreciate|like)|please (?:let me know|feel free|join|welcome)|looking forward|look forward|"
                      r"i am (?:excited|pleased|glad|writing)|i'm (?:excited|glad|hoping)|at your (?:convenience|earliest)|do not hesitate|don't hesitate|dear (?:mr|ms|mrs|dr))", re.I)
LETTER = re.compile(r"\b(dear |sincerely|best regards|kind regards|warm regards|yours truly|i hope this (?:message|email|letter|note) finds)", re.I)


def prepare(eng, scale=1.0):
    """The second run's training text. The first run's model picks the human passages it is most suspicious of."""
    path = T.WORK / "train.jsonl"
    if (T.WORK / "prepared.json").exists():
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f], json.loads((T.WORK / "prepared.json").read_text())
    T.say("Putting the second run's training text together.")
    n = {k: max(1, int(v * scale)) for k, v in N.items()}
    rng = random.Random(SEED)
    human, spare = {}, collections.defaultdict(list)
    for name in ("splits_v2/train", "splits_v2/pes2o_abs_train", "mirrors_v2/round1_mined_human", "mirrors_v2/round2_mined_human", "mirrors_v2/v3_r1_mined_human"):
        for r in T.rd(name):
            human[r["id"]] = (r["domain"], r["text"])
            if name == "splits_v2/train":
                spare[r["domain"]].append(r["id"])
    pairs, seen = {"edit": [], "other": []}, set()
    for name in ("round0_fresh", "round0_cont", "round0_edit", "round1_mined_mirrors", "round2_mined_mirrors", "round2_pes2o_abs_fresh",
                 "round2_pes2o_abs_edit", "v3_scholarly_train", "v3_r1_mined_acad_mirrors", "v3_r1_mined_other_mirrors"):
        for m in T.rd("mirrors_v2/" + name):
            sl, k = m.get("soft_label"), (m["source_id"], m.get("mode") or "fresh")
            if (1.0 if sl is None else float(sl)) < .55 or k in seen:
                continue
            h = m.get("human_text") or human.get(m["source_id"], (0, None))[1]
            if h:
                seen.add(k)
                pairs["edit" if "edit" in name else "other"].append((h, m["text"]))
    assert sum(map(len, pairs.values())) == 69265
    for v in pairs.values():
        rng.shuffle(v)
    for d in sorted(spare):
        rng.shuffle(spare[d])
    pos = collections.Counter()

    def human_cut(words, from_start):
        while True:
            d = rng.choices(list(POOL_KINDS), weights=list(POOL_KINDS.values()))[0]
            t = T.plain(human[spare[d][pos[d] % len(spare[d])]][1])
            pos[d] += 1
            if t and len(t.split()) >= max(50, words * .8):
                return T.crop(T.norm(t), words, rng, from_start)

    letters = [T.norm(r["text"]) for r in T.read_gz("round2_human_letters.jsonl.gz")]
    letters = letters[: int(len(letters) * min(1, scale * 1.4))] if scale < 1 else letters
    other = [human_cut(rng.choice((55, 60, 80, 110, 160, 250)), .6) for _ in range(n["pool"])]
    p = T.sigmoid(eng.logits(letters + other, "looking for human text the first run's model finds suspicious"))
    pl, po = p[: len(letters)], p[len(letters):]
    T.say(f"The first run's model would flag {int((pl >= .848).sum()):,} of {len(pl):,} human letters and {int((po >= .848).sum()):,} of {len(po):,} other human passages.")
    ol, oo = np.argsort(-pl), np.argsort(-po)
    rest = ol[n["hard_letters"]:].tolist()
    rng.shuffle(rest)

    def short(t, q):
        return T.crop(t, rng.randint(50, 120), rng, .4) if rng.random() < q else t

    docs = [(0, letters[i], "hard_letters") for i in ol[: n["hard_letters"]]] + [(0, letters[i], "random_letters") for i in rest[: n["random_letters"]]]
    docs += [(0, other[i], "hard_other") for i in oo[: n["hard_other"]]] + [(0, human_cut(rng.randint(50, 300), .6), "plain_human") for _ in range(n["plain_human"])]
    new_ai = [T.norm(r["text"]) for r in T.read_gz("new_ai_real_requests.jsonl.gz")]
    held = set(json.loads((W1 / "prepared.json").read_text())["val_new_ai"]) if (W1 / "prepared.json").exists() else set()
    new_ai = [t for t in new_ai if t not in held]
    rng.shuffle(new_ai)
    docs += [(1, short(t, .3), "new_ai") for t in new_ai[: n["new_ai"]]]
    ail = [T.norm(r["text"]) for r in T.read_gz("round2_ai_letters.jsonl.gz")]
    docs += [(1, short(ail[i % len(ail)], .5 if i >= len(ail) else 0), "ai_letters") for i in range(n["ai_letters"])]
    for k, m in (("edit", n["edit_pairs"]), ("other", n["other_pairs"])):
        for pair in pairs[k][-m:]:
            for y, t in enumerate(pair):
                t = T.norm(t)
                docs.append((y, T.pdf_style(t, rng) if k == "other" and rng.random() < .35 else short(t, .15), f"recht_{k}_{'ai' if y else 'human'}"))
    rng.shuffle(docs)
    info = {"kinds": dict(collections.Counter(d[2] for d in docs)), "share_ai": sum(d[0] for d in docs) / len(docs)}
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    T.save_json(T.WORK / "prepared.json", info)
    T.say(f"Training text ready: {len(docs):,} passages.")
    return docs, info


# ---------------------------------------------------------------- tests
def add_fresh_sets(S, sizes):
    """Text that nobody has looked at yet, to confirm what the first run suggested."""
    rng = random.Random(11)
    mail = sorted({r["text"] for r in T.rd("splits_v2/ood")} - set(S["emails"][0]))
    mail = rng.sample(mail, min(len(mail), sizes.get("emails_fresh", len(mail))))
    chat = T.read_gz("test_fresh_chatgpt.jsonl.gz")[: sizes.get("chatgpt_fresh", 10000)]
    S["emails_fresh"] = (mail, "passage", None)
    S["chatgpt_fresh"] = ([r["text"] for r in chat], "tool", [{"edit": r["edit"], "words": len(r["text"].split())} for r in chat])


OLD_SETS = ["requests_2025", "requests_2023_24", "unseen_models", "dev_ai", "holdout", "holdout_60_words", "government", "emails", "small_sets"]
FRESH = ["emails_fresh", "chatgpt_fresh"]
ROWS = [  # key, label, is it AI text?
    ("requests_2025", "Real requests, 2025 chatbots", 1), ("requests_2023_24", "Real requests, ChatGPT 2023–24", 1), ("chatgpt_fresh", "New ChatGPT replies, not seen before", 1),
    ("ai_letters", "AI-written letters and emails (from the three sets above)", 1), ("unseen_models", "Recht's lab test, unseen models", 1),
    ("dev_other", "Recht's development set, written by AI", 1), ("dev_edit", "Recht's development set, human text polished by AI", 1),
    ("holdout", "Recht's human holdout", 0), ("holdout_60_words", "Holdout, first 60 words only", 0), ("government", "Pre-2022 government writing", 0),
    ("emails", "Enron emails", 0), ("emails_fresh", "Enron emails, not seen before", 0), ("polite", "Short, polite Enron emails", 0), ("polite_fresh", "Short, polite Enron emails, not seen before", 0)]


def collect(eng, first, second, released, S):
    Z = {"released": {}, "first": {}, "second": {}}
    eng.load(second)
    Z["second"]["dev_human"] = T.score_set(eng, "second", "dev_human", S)
    for k in FRESH + OLD_SETS:
        Z["second"][k] = T.score_set(eng, "second", k, S)
    T.say("Scored the tests with the second run's version.")
    for tag, folder, w in (("first", "new", first), ("released", "released", released)):
        eng.load(w)
        for k in OLD_SETS:  # already scored in the first run
            f = W1 / "scores" / folder / f"{k}.json"
            v = json.loads(f.read_text()) if f.exists() else []
            Z[tag][k] = np.array(v) if len(v) == len(S[k][0]) else T.score_set(eng, tag, k, S)
        for k in FRESH:
            Z[tag][k] = T.score_set(eng, tag, k, S)
        T.say(f"Scored the new tests with the {'first run' if tag == 'first' else 'released'} version.")
    return Z


def slices(S):
    """name -> (test set, positions) for each row of the results table."""
    short_polite = lambda k: [i for i, t in enumerate(S[k][0]) if COURTESY.search(t) and len(t.split()) < 110]
    out = {k: [(k, range(len(S[k][0])))] for k in S}
    out["ai_letters"] = [(k, [i for i, t in enumerate(S[k][0]) if LETTER.search(t)]) for k in ("requests_2025", "requests_2023_24", "chatgpt_fresh")]
    out["polite"], out["polite_fresh"] = [("emails", short_polite("emails"))], [("emails_fresh", short_polite("emails_fresh"))]
    parts, i = {}, 0
    for n in ("dev_fresh", "dev_cont", "dev_edit", "dev_pes2o_abs", "v3_scholarly_dev"):
        m = len(T.rd("mirrors_v2/" + n))
        parts[n], i = range(i, i + m), i + m
    if i == len(S["dev_ai"][0]):
        out["dev_edit"], out["dev_other"] = [("dev_ai", parts["dev_edit"])], [("dev_ai", [j for n, r in parts.items() if n != "dev_edit" for j in r])]
    else:  # cut-down test run
        out["dev_edit"] = out["dev_other"] = out["dev_ai"]
    return out


def compare(Z, S, cut):
    sl = slices(S)
    flag = lambda tag, op, name: np.concatenate([T.sigmoid(Z[tag][k])[list(ix)] >= cut[tag][op] for k, ix in sl[name]])
    res = {"cutoffs": cut, "tests": {}}
    for name, label, ai in ROWS:
        r = {"label": label, "ai": ai, "n": int(sum(len(ix) for _, ix in sl[name]))}
        for tag in cut:
            for op in cut[tag]:
                r[f"{tag}@{op}"] = int(flag(tag, op, name).sum())
        for a in ("released", "first"):
            x, y = flag(a, "normal", name), flag("second", "normal", name)
            r[f"second_vs_{a}"] = {"only_second": int((y & ~x).sum()), f"only_{a}": int((x & ~y).sum()), "p": T.sign_test(int((y & ~x).sum()), int((x & ~y).sum()))}
        res["tests"][name] = r
    res["small_sets"] = {s: {f"{t}@{op}": int(sum(T.sigmoid(Z[t]["small_sets"][i]) >= cut[t][op] for i, d in enumerate(S["small_sets"][2]) if d["set"] == s)) for t in cut for op in cut[t]} for s in ("casual", "polished", "everyday_ai", "government_ai")}
    return res


def report(res, extra):
    T.OUT.mkdir(exist_ok=True)
    t = res["tests"]
    pc = lambda k, n: "–" if not n else f"{k / n:.1%}" if k / n >= .1 else f"{k / n:.2%}"
    r = lambda k, c: pc(t[k][c], t[k]["n"])
    line = (f"Short, polite emails wrongly flagged: {r('polite_fresh', 'first@normal')} with the first run's version, {r('polite_fresh', 'second@normal')} now. "
            f"New ChatGPT replies caught: {r('chatgpt_fresh', 'first@normal')} then, {r('chatgpt_fresh', 'second@normal')} now.")
    (T.OUT / "summary.json").write_text(json.dumps({"line": line, **extra, **res}, indent=1))
    cols = ("released@normal", "first@normal", "second@normal", "second@1 in 5,000")
    head = "<tr><th>Test</th><th>Texts</th><th>Released</th><th>First run</th><th>Second run</th><th>Second run, 1 in 5,000</th></tr>"
    table = lambda ai: head + "".join(f"<tr><td>{html.escape(x['label'])}</td><td>{x['n']:,}</td>" + "".join(f"<td>{pc(x[c], x['n'])}</td>" for c in cols) + "</tr>" for x in t.values() if x["ai"] == ai)
    page = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Wizard Boxer second run results</title>
<style>body{{font:17px/1.5 -apple-system,system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 20px;color:#1b1b1b;background:#fff}}h1{{font-size:28px;margin:0 0 8px}}h2{{font-size:19px;margin:32px 0 4px}}
.v{{font-size:20px;margin:0 0 20px}}table{{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}}td,th{{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid #ddd;vertical-align:top}}td:nth-child(n+2),th:nth-child(n+2){{text-align:right}}td:nth-child(5){{font-weight:600}}p{{margin:6px 0 10px}}.s{{color:#555;font-size:15px}}</style>
<h1>Wizard Boxer second run results</h1><p class="v">{html.escape(line)}</p>
<h2>AI writing caught (higher is better)</h2><table>{table(1)}</table><h2>Human writing wrongly flagged (lower is better)</h2><table>{table(0)}</table>
<p class="s">The first three columns use each version's normal cutoff, set to flag about 1 in 1,000 of the same {extra['dev_human']:,} human texts. The last column uses a stricter one, about 1 in 5,000.</p>
<h2>What to do next</h2><p>The full results are in <b>results2/summary.json</b>. The new model is in <b>results2/new-model</b>. Nothing has been published or uploaded.</p>
<p class="s">Trained on {extra['trained_passages']:,} passages in {extra['train_minutes']:,.0f} minutes, starting from the first run's version.</p></html>"""
    (T.OUT / "report.html").write_text(page, encoding="utf-8")
    return line


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("hours", nargs="?", type=float, default=8.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--scale", type=float, default=1.0, help="for testing")
    ap.add_argument("--sizes", type=json.loads, default={}, help="for testing")
    args = ap.parse_args()
    if not 1 <= args.hours <= 48:
        sys.exit("Give the number of hours as a figure from 1 to 48, for example: python round2.py 4")
    if not FIRST.exists() or T.sha256(FIRST) != FIRST_SHA:
        sys.exit("This second run starts from the first run's model (results/new-model), and that file is missing or different.")
    T.WORK.mkdir(exist_ok=True)
    T.check_drive()
    T.download()
    T.TOK = T.AutoTokenizer.from_pretrained(T.MODEL)
    weights = lambda path: {k: v.to(torch.float32) for k, v in T.load_file(str(path)).items()}
    if (W1 / "train.jsonl").exists():  # the same passages the first run used to check this computer
        with open(W1 / "train.jsonl", encoding="utf-8") as f:
            probe = [json.loads(next(f)) for _ in range(400)]
    else:
        a, b = T.read_gz("new_ai_real_requests.jsonl.gz")[:200], T.read_gz("round2_human_letters.jsonl.gz")[:200]
        probe = [d for x, y in zip(a, b) for d in ((1, T.norm(x["text"]), ""), (0, T.norm(y["text"]), ""))]
    eng, train_s, score_s = T.choose_engine(weights(T.DL / T.WEIGHTS), probe, args)
    size1 = json.loads((W1 / "plan.json").read_text())["sizes"] if (W1 / "plan.json").exists() else {}
    sizes = {**size1, **args.sizes}
    n_docs = int((sum(N[k] for k in N if k not in ("pool", "edit_pairs", "other_pairs")) + 2 * (N["edit_pairs"] + N["other_pairs"])) * args.scale)
    test_s = 102000 * 1.4 * score_s
    if not (T.WORK / "trained.safetensors").exists():
        left = (N["pool"] + 6400) * .7 * args.scale * score_s + n_docs * train_s * 1.5 + test_s  # it slows down as the Mac warms up
        T.say(f"ALL CHECKS PASSED. It should finish around {T.clock(time.time() + left)}. You can leave it now: plugged in, lid open.")
    if not (T.WORK / "trained.safetensors").exists():
        eng.load(weights(FIRST))
        docs, _ = prepare(eng, args.scale)
        T.train(eng, docs, {"steps": len(docs) // T.BATCH, "mine_at": 10 ** 9, "train_seconds": max(1800, args.hours * 3600 * .92 - test_s), "save_every": 1500})
        del docs
    second = {k: v.to(torch.float16) for k, v in T.load_file(str(T.WORK / "trained.safetensors")).items()}
    T.say("Testing the second run's version.")
    info1 = json.loads((W1 / "prepared.json").read_text()) if (W1 / "prepared.json").exists() else {"val_new_ai": [], "val_gov": []}
    S = T.test_sets(info1, sizes)
    add_fresh_sets(S, args.sizes)
    Z = collect(eng, weights(FIRST), second, weights(T.DL / T.WEIGHTS), S)
    cut, dev = {}, T.sigmoid(Z["second"]["dev_human"])
    full = T.cutoffs(Z["second"]["dev_human"])
    full["fpr_0.0002"] = max(.5, float(np.quantile(dev, 1 - 1 / 5000)))
    cut["second"] = {"normal": full["fpr_0.001"], "1 in 5,000": full["fpr_0.0002"], "strict": full["fpr_0.0001"]}
    f1 = json.loads((OUT1 / "new-model" / T.META).read_text())["thresholds"]
    d1 = W1 / "scores" / "new" / "dev_human.json"
    cut["first"] = {"normal": f1["fpr_0.001"], "strict": f1["fpr_0.0001"], **({"1 in 5,000": float(np.quantile(T.sigmoid(json.loads(d1.read_text())), 1 - 1 / 5000))} if d1.exists() else {})}
    meta = json.loads((T.DL / T.META).read_text())
    cut["released"] = {"normal": meta["thresholds"]["fpr_0.001"], "strict": meta["thresholds"]["fpr_0.0001"]}
    res = compare(Z, S, cut)
    nm = T.OUT / "new-model"
    nm.mkdir(parents=True, exist_ok=True)
    T.save_file({k: v.contiguous() for k, v in second.items()}, str(nm / T.WEIGHTS), metadata={"format": "pt"})
    m2 = {**meta, "device": eng.dev, "thresholds": full, "note": "Second local run on a wider mix of writing, with human letters and emails. Not a release."}
    for k in ("dev_auc", "train_seconds", "n_train_pairs", "trainable_params", "dev_metrics"):
        m2.pop(k, None)
    (nm / T.META).write_text(json.dumps(m2, indent=2))
    done, prep = json.loads((T.WORK / "trained.json").read_text()), json.loads((T.WORK / "prepared.json").read_text())
    line = report(res, {"date": time.strftime("%Y-%m-%d %H:%M"), "engine": f"{eng.dev}, {eng.attn}, {eng.fmt}", "computer": platform.platform(), "trained_passages": done["passages"], "train_minutes": done["minutes"], "mix": prep["kinds"], "peak_lr": T.PEAK_LR, "dev_human": len(S["dev_human"][0])})
    T.say("DONE. " + line)
    T.say("Results: results2/report.html")
    if sys.platform == "darwin":
        subprocess.run(["open", str(T.OUT / "report.html")])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command to carry on where it left off.")
