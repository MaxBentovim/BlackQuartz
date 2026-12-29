#!/usr/bin/env python3
"""Retrain Wizard Boxer's main model on a wider mix of writing, then compare it with the released one.

Everything it makes stays in this folder and nothing is uploaded. Stop it with Control-C and run it
again to carry on. Text clean-up, the PDF-style augmentation, the training pairs and the way cutoffs
are set follow Benjamin Recht's Wizard Boxer v0.3.1 (MIT License).
"""
import argparse, collections, gzip, hashlib, html, json, math, os, platform, random, re, subprocess, sys, time, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

DATA, MODEL, DL, WORK, OUT = (HERE / d for d in ("data", "model", "downloads", "work", "results"))
REV = "596ac5a976ba90e55f71e1e59148da84e8df738b"
HF = f"https://huggingface.co/datasets/brecht18/wizard-boxer-data/resolve/{REV}/"
GH = "https://github.com/benjamin-recht/wizard-boxer/releases/download/v0.3.1/"
FILES = json.loads((DATA / "downloads.json").read_text())  # path -> [bytes, sha256, base]
WEIGHTS, META = "v3_r1_ft.safetensors", "v3_r1_ft_meta.json"
BUCKETS = (64, 96, 128, 160, 192, 256, 320, 384, 448, 512)
MAXLEN, BATCH, PEAK_LR, SEED = 512, 16, 2e-5, 2027


# ---------------------------------------------------------------- small helpers
def say(*a):
    line = " ".join(str(x) for x in a)
    print("\r" + line + " " * max(0, 78 - len(line)), flush=True)
    WORK.mkdir(exist_ok=True)
    with open(WORK / "log.txt", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")


def tick(line):
    print("\r" + line[:110].ljust(110), end="", flush=True)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def read_gz(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ram_gb():
    if sys.platform == "darwin":
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout or 0) / 2 ** 30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def clock(t):
    return time.strftime("%I:%M %p", time.localtime(t)).lstrip("0")


def check_drive():
    """Before anything long starts, write, replace and read back small files the way the training does."""
    a, b, tmp = WORK / "test.safetensors", WORK / "test.pt", WORK / "test.tmp"
    try:
        for i in (1, 2):
            save_file({"x": torch.full((1000,), float(i))}, str(a))
            torch.save({"x": torch.full((1000,), float(i))}, tmp)
            tmp.replace(b)
        ok = float(load_file(str(a))["x"][0]) == 2 and float(torch.load(b, map_location="cpu", weights_only=True)["x"][0]) == 2
    except Exception as e:
        ok = False
        say(f"  {type(e).__name__}: {str(e)[:200]}")
    for f in (a, b, tmp):
        f.unlink(missing_ok=True)
    if not ok:
        sys.exit("This drive can't store the files the training needs. Move the folder to the Mac's own drive and start again there.")


# ---------------------------------------------------------------- downloads
def download():
    todo = [(p, v) for p, v in FILES.items() if not ((DL / p).exists() and (DL / p).stat().st_size == v[0])]
    if todo:
        say(f"Downloading {len(todo)} files ({sum(v[0] for _, v in todo) / 1e6:,.0f} MB): Recht's published data and released model.")
    for i, (p, (size, sha, base)) in enumerate(todo, 1):
        dest = DL / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        for attempt in range(12):
            tick(f"  {i}/{len(todo)}  {dest.name}  ({size / 1e6:,.0f} MB)")
            subprocess.run(["curl", "-fsSL", "--connect-timeout", "30", "-C", "-", "-o", str(part), (GH if base == "gh" else HF) + (dest.name if base == "gh" else p)])
            if part.exists() and part.stat().st_size == size:
                if sha256(part) == sha:
                    part.replace(dest)
                    break
                part.unlink()
            elif part.exists() and part.stat().st_size > size:
                part.unlink()
            time.sleep(min(120, 5 * 2 ** attempt))
        else:
            sys.exit(f"\nCould not download {dest.name}. Check the internet connection and run the same command again; it carries on from here.")
    if todo:
        say("Downloads finished and checked.")


# ---------------------------------------------------------------- text clean-up (Recht's rules, unchanged)
_LINK, _URL = re.compile(r"\[([^\]]+)\]\(_URL_\d+_\)"), re.compile(r"_URL_\d+_")
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_RUNON = re.compile(r"([a-z])\.([A-Z][a-z])")
_HYPH = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_FOOT = re.compile(r"(?<=[A-Za-z\)\"'])([.?!,;])(\d{1,3})(?=\s+[A-Z]|\s|$)")


def norm(t):
    t = unicodedata.normalize("NFKC", t).replace("\r\n", "\n").replace("\r", "\n")
    t = _FOOT.sub(r"\1", _HYPH.sub(r"\1\2", t))
    t = _RUNON.sub(r"\1. \2", _URL.sub("", _LINK.sub(r"\1", t)))
    t = t.replace("``", '"').replace("''", '"').replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", _DIGITS.sub("0", t)).strip()


def windows(text, size=300, stride=250, tail=80):
    w = text.split()
    n = len(w)
    if n <= size + tail:
        return [" ".join(w)]
    out, s = [], 0
    while s < n:
        e = min(n, s + size)
        if out and e - s < tail:
            out[-1] = (out[-1][0], n)
            break
        if e == n and e - s < size:
            s = max(0, n - size)
        out.append((s, e))
        if e == n:
            break
        s += stride
    return [" ".join(w[a:b]) for a, b in out]


def k2(v):
    v = sorted(v, reverse=True)
    return v[1] if len(v) >= 3 else v[0]


_SENT = re.compile(r"(?<=[.!?])\s+")
_NAMES = ("Acemoglu Autor Banerjee Bertrand Bloom Card Chetty Currie DellaVigna Duflo Finkelstein Glaeser Goldin Greenstone Hendren "
          "Imbens Kaplan Katz Kleven Krueger List Mankiw Miguel Moll Moretti Nakamura Neumark Olken Oster Piketty Rajan Restrepo "
          "Romer Saez Steinsson Violante Wooldridge Chen Zhang Miller").split()
_TABLES = (" (see Table 0, Column 0)", " (Table 0, Panel A)", " (Figure 0, Panel B)", " (see Section 0.0 and Appendix Table A.0)",
           " (Table 0, Columns 0-0)", " (Figure 0)", " (Appendix Figure A.0)")
_MATH = (" (beta = -0.0, SE = 0.0, p < 0.0)", " (R^0 = 0.0, N = 0)", " using Y_it = alpha_i + gamma_t + beta * X_it + eps_it",
         " (t = 0.0, p < 0.0)", " where y_i = beta_0 + beta_0 * D_i + u_i")


def pdf_style(text, rng):
    """Recht's augmentation: add paper-style citations, tables and broken hyphens to both classes alike."""
    s = _SENT.split(text)
    n = len(s)
    if n < 2:
        return text
    kinds = rng.sample(["cite", "table", "math", "hyphen_crop"], k=rng.randint(1, 3))
    if "cite" in kinds:
        for i in rng.sample(range(n), min(rng.randint(2, 4), n)):
            if s[i].endswith("."):
                a, b = rng.sample(_NAMES, 2)
                c = (f" ({a} and {b}, 0)", f" ({a} et al., 0; {b}, 0)", f" ({a} et al., 0)", " [0, 0]" if rng.random() < .5 else " [0]")[rng.randint(0, 3)]
                s[i] = s[i][:-1] + c + "."
    if "table" in kinds:
        for i in rng.sample(range(n), min(rng.randint(1, 2), n)):
            if s[i].endswith("."):
                s[i] = s[i][:-1] + rng.choice(_TABLES) + "."
    if "math" in kinds:
        i = rng.randrange(n)
        if s[i].endswith("."):
            s[i] = s[i][:-1] + rng.choice(_MATH) + "."
    out = " ".join(s)
    if "hyphen_crop" in kinds:
        w = out.split()
        if len(w) > 120 and rng.random() < .6:
            w = w[rng.randint(5, 18):-rng.randint(5, 18)]
        long = [i for i, x in enumerate(w) if len(x) > 9 and x.isalpha()]
        for i in rng.sample(long, min(2, len(long))):
            w[i] = w[i][:5] + "- " + w[i][5:]
        out = " ".join(w)
    return out


def crop(text, words, rng, from_start=.5):
    """Whole sentences adding up to about `words` words, from the start of the text or from a random sentence."""
    s = _SENT.split(text)
    n = [len(x.split()) for x in s]
    if sum(n) <= words * 1.15:
        return text
    starts = [i for i in range(len(s)) if sum(n[i:]) >= words]
    i = 0 if rng.random() < from_start or not starts else rng.choice(starts)
    out, c = [], 0
    while i < len(s) and c < words:
        out.append(s[i])
        c += n[i]
        i += 1
    if c > words * 1.6:  # one very long sentence
        return " ".join(" ".join(out).split()[:words])
    return " ".join(out)


_BULLET = re.compile(r"^\s*([-*•]|\d+[.)])\s")


def plain(t):
    """The clean-up already applied to the AI replies, applied to human text too, so that it can't be a tell."""
    if "```" in t:
        return None
    out = []
    for p in re.split(r"\n\s*\n", t):
        ls = [l for l in p.split("\n") if l.strip() and not re.match(r"^\s*(#{1,6}\s|\W*subject\W*:|\[[^\]]{1,40}\]\s*$)", l, re.I)]
        if ls and sum(bool(_BULLET.match(l)) for l in ls) > len(ls) / 2:
            return None
        out.append("\n".join(ls))
    t = re.sub(r"(?m)^\s*>\s?", "", "\n\n".join(out))
    t = re.sub(r"\[([^\]]+)\]\([^)\s]*\)", r"\1", t)  # links keep their words
    t = re.sub(r"\[[^\]]{1,40}\]", "", re.sub(r"\*{1,3}([^*\n]+)\*{1,3}", r"\1", t))
    t = re.sub(r"[\w.+-]+@[\w-]+\.\w{2,}|https?://\S+", "", t)
    return re.sub(r"[ \t]+", " ", t).strip()


# ---------------------------------------------------------------- training text
MATCH = {"web_prose": .17, "qa": .14, "wikipedia": .14, "scientific": .11, "news": .10, "tech_qa": .08, "creative": .07, "books": .06, "reviews": .05, "academic_body": .04, "student": .03, "esl": .01}
REPLAY_PAIRS, GOV_PER_EPOCH, SHORT_HUMAN, MAX_EPOCHS = 12000, 1200, 5000, 2
MINE_AT, MINE_POOL, MINED = .45, 40000, 4000  # partway through, look for human passages it still finds suspicious


def rd(name):
    return pq.read_table(DL / (name + ".parquet")).to_pylist()


def prepare(epochs, sizes):
    path = WORK / "train.jsonl"
    if (WORK / "prepared.json").exists():
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f], json.loads((WORK / "prepared.json").read_text())
    say("Putting the training text together (a few minutes).")
    rng = random.Random(SEED)
    human, train_ids = {}, []
    for n in ("splits_v2/train", "splits_v2/pes2o_abs_train", "mirrors_v2/round1_mined_human", "mirrors_v2/round2_mined_human", "mirrors_v2/v3_r1_mined_human"):
        for r in rd(n):
            human[r["id"]] = (r["domain"], r["text"])
            if n == "splits_v2/train":
                train_ids.append(r["id"])
    pairs, seen = [], set()
    for n in ("round0_fresh", "round0_cont", "round0_edit", "round1_mined_mirrors", "round2_mined_mirrors", "round2_pes2o_abs_fresh",
              "round2_pes2o_abs_edit", "v3_scholarly_train", "v3_r1_mined_acad_mirrors", "v3_r1_mined_other_mirrors"):
        for m in rd("mirrors_v2/" + n):
            sl, k = m.get("soft_label"), (m["source_id"], m.get("mode") or "fresh")
            if (1.0 if sl is None else float(sl)) < .55 or k in seen:
                continue
            h = m.get("human_text") or human.get(m["source_id"], (0, None))[1]
            if h:
                seen.add(k)
                pairs.append((h, m["text"]))
    assert len(pairs) == 69265, f"expected Recht's 69,265 training pairs, found {len(pairs):,}"
    used = {k[0] for k in seen}
    spare, rest = collections.defaultdict(list), collections.defaultdict(list)
    for i in train_ids:
        (rest if i in used else spare)[human[i][0]].append(i)
    new_ai, gov = [r["text"] for r in read_gz("new_ai_real_requests.jsonl.gz")], [r["text"] for r in read_gz("new_human_government.jsonl.gz")]
    rng.shuffle(new_ai), rng.shuffle(gov), rng.shuffle(pairs)
    for d in sorted(MATCH):  # human texts he didn't pair first, then the paired ones (needed for student and learner essays)
        rng.shuffle(spare[d]), rng.shuffle(rest[d])
        spare[d] += rest[d]
    hold = {"val_new_ai": [norm(t) for t in new_ai[:600]], "val_gov": [norm(t) for t in gov[:500]]}  # never trained on
    new_ai, gov, pos = [norm(t) for t in new_ai[600:]], gov[500:], collections.Counter()

    def short(t, p):
        return crop(t, rng.randint(50, 120), rng, .4) if rng.random() < p else t

    def human_cut(words, from_start):
        while True:
            d = rng.choices(list(MATCH), weights=list(MATCH.values()))[0]
            t = plain(human[spare[d][pos[d] % len(spare[d])]][1])
            pos[d] += 1
            if t and len(t.split()) >= max(50, words * .8):
                return crop(norm(t), words, rng, from_start)

    docs = []
    for e in range(epochs):
        ep = []
        for t in new_ai:
            ep.append((1, short(t, .25), "new_ai"))
        lens = [len(x[1].split()) for x in ep]
        rng.shuffle(lens)
        for L in lens:  # human text cut to the same lengths as the new AI replies
            ep.append((0, human_cut(L, .6), "matched_human"))
        for _ in range(SHORT_HUMAN):
            ep.append((0, human_cut(rng.randint(50, 130), .5), "short_human"))
        for j in range(e * REPLAY_PAIRS, (e + 1) * REPLAY_PAIRS):
            for y, t in enumerate(pairs[j % len(pairs)]):
                t = norm(t)
                t = pdf_style(t, rng) if rng.random() < .35 else short(t, .2)
                ep.append((y, t, "recht_ai" if y else "recht_human"))
        for j in range(GOV_PER_EPOCH):
            ep.append((0, short(norm(gov[(e * GOV_PER_EPOCH + j) % len(gov)]), .2), "government_human"))
        rng.shuffle(ep)
        docs += ep
        tick(f"  pass {e + 1} of {epochs} ready ({len(ep):,} passages)")
    pool = [norm(t) for t in gov[epochs * GOV_PER_EPOCH :][: sizes.get("pool", MINE_POOL) // 10]]
    while len(pool) < sizes.get("pool", MINE_POOL):
        pool.append(human_cut(rng.choice((60, 60, 90, 120, 200, 300)), .6))
    with open(WORK / "pool.jsonl", "w", encoding="utf-8") as f:
        for t in pool:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    info = {"per_epoch": len(docs) // epochs, "kinds": dict(collections.Counter(d[2] for d in docs[: len(docs) // epochs])), **hold}
    WORK.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    save_json(WORK / "prepared.json", info)
    say(f"Training text ready: {len(docs):,} passages, {info['per_epoch']:,} per pass.")
    return docs, info


# ---------------------------------------------------------------- the model
class Detector(torch.nn.Module):
    def __init__(self, attn):
        super().__init__()
        cfg = AutoConfig.from_pretrained(MODEL)
        self.encoder = AutoModel.from_config(cfg, attn_implementation=attn)
        self.dropout = torch.nn.Dropout(.1)
        self.head = torch.nn.Linear(cfg.hidden_size, 1)

    def forward(self, ids, mask):
        h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).type_as(h)
        return self.head(self.dropout((h * m).sum(1) / m.sum(1).clamp(min=1e-6))).squeeze(-1)


class Engine:
    """One way of running the model on this computer: chip, attention code and number format."""

    def __init__(self, dev, attn, fmt, weights, micro):
        self.dev, self.attn, self.fmt, self.micro = dev, attn, fmt, micro
        self.net = Detector(attn)
        self.load(weights)
        self.net.to(dev)

    def load(self, sd):
        self.net.load_state_dict({k: v.to(torch.float32) for k, v in sd.items()})

    def cast(self):
        return torch.autocast(self.dev, dtype=torch.bfloat16, enabled=self.fmt == "bf16")

    def pad(self, ids, rows=None):
        n = next(b for b in BUCKETS if b >= max(map(len, ids)))
        rows = rows or len(ids)
        a = np.full((rows, n), TOK.pad_token_id, dtype=np.int64)
        m = np.zeros((rows, n), dtype=np.int64)
        for i in range(rows):
            x = ids[i] if i < len(ids) else ids[0]
            a[i, : len(x)], m[i, : len(x)] = x, 1
        return torch.from_numpy(a).to(self.dev), torch.from_numpy(m).to(self.dev)

    def logits(self, texts, progress=None):
        """Scores already-cleaned texts. Batches have a few fixed shapes, which keeps Apple's GPU code fast."""
        self.net.eval()
        ids = encode(texts)
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        out, i, shown = np.zeros(len(ids)), 0, 0
        with torch.inference_mode(), self.cast():
            while i < len(order):
                b = next(b for b in BUCKETS if b >= len(ids[order[i]]))
                rows = max(1, min(64, self.micro * 2 * MAXLEN // b))
                ix = order[i : i + rows]
                x, m = self.pad([ids[j] for j in ix], rows if self.dev == "mps" else None)
                try:
                    out[ix] = self.net(x, m)[: len(ix)].float().cpu().numpy()
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower() or self.micro == 1:
                        raise
                    self.micro //= 2
                    torch.mps.empty_cache()
                    continue
                i += len(ix)
                if progress and time.time() - shown > 5:
                    shown = time.time()
                    tick(f"  {progress}: {i:,} of {len(order):,}")
        if self.dev == "mps":
            torch.mps.empty_cache()
        return out


def encode(texts):
    return TOK(list(texts), truncation=True, max_length=MAXLEN)["input_ids"] if len(texts) else []


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


PICK = lambda n: n.startswith(("head", "encoder.layers.0.", "encoder.layers.11.", "encoder.layers.21."))


def flat(net, grad):
    return torch.cat([(p.grad if grad else p).detach().float().cpu().flatten() for n, p in net.named_parameters() if PICK(n)])


def step_loss(eng, rows, ys, total):
    """Loss and gradient for one group of passages, done in a few smaller pieces."""
    ids = encode(rows)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    done, tot = 0, 0.0
    while done < len(order):
        ix = order[done : done + eng.micro]
        x, m = eng.pad([ids[j] for j in ix])
        with eng.cast():
            z = eng.net(x, m)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), torch.tensor([float(ys[j]) for j in ix], device=eng.dev), reduction="sum") / total
        loss.backward()
        tot += float(loss.detach())
        done += len(ix)
    return tot


def check_math(eng, rows, ys, start):
    """Gradient and one optimiser step on four short passages: returns the gradient, the change made, and whether every weight moved."""
    eng.net.eval()  # no dropout, so that two chips can be compared
    eng.net.zero_grad(set_to_none=True)
    step_loss(eng, rows, ys, len(rows))
    g = flat(eng.net, True)
    torch.optim.AdamW(eng.net.parameters(), lr=1e-4, weight_decay=0.0).step()
    moved, change = [], []
    for n, p in eng.net.named_parameters():
        d = p.detach().float().cpu() - start[n]
        moved.append(bool(d.abs().max() > 0))
        if PICK(n):
            change.append(d.flatten())
    eng.net.zero_grad(set_to_none=True)
    return g, torch.cat(change), sum(moved) / len(moved)


def cosine(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp(min=1e-30))


def choose_engine(weights, docs, args):
    """Check that this computer reproduces the released model's scores and gradients, then take the fastest way that does."""
    ref = read_gz("reference.jsonl.gz")
    texts, want = [r["text"] for r in ref], np.array([r["logit"] for r in ref])
    ram = ram_gb()
    micro = 2 if ram < 12 else 4 if ram < 20 else 8 if ram < 40 else 16
    mps = torch.backends.mps.is_available() and args.device != "cpu"
    say(f"Checking the model on this computer ({ram:.0f} GB memory, {'Apple GPU' if mps else 'no Apple GPU found, so using the processor'}).")
    rows, ys = [crop(d[1], 60, random.Random(1), 1) for d in docs[:4]], [d[0] for d in docs[:4]]
    e = Engine("cpu", "sdpa", "fp32", weights, 4)
    g0, c0, _ = check_math(e, rows, ys, weights)
    del e
    good = []
    for dev, attn in ([("mps", "sdpa"), ("mps", "eager")] if mps else []) + [("cpu", "sdpa")]:
        if good:
            break  # the later ones are only fallbacks
        try:
            e = Engine(dev, attn, "fp32", weights, micro if dev == "mps" else 8)
        except RuntimeError as err:
            say(f"  could not start on {dev}: {str(err).splitlines()[0][:90]}")
            continue
        for fmt in ("fp32", "bf16"):
            name, e.fmt = f"{'Apple GPU' if dev == 'mps' else 'processor'}, {'full' if fmt == 'fp32' else 'half'} precision{', fallback code' if attn == 'eager' else ''}", fmt
            try:
                e.load(weights)
                off = float(np.abs(e.logits(texts) - want).max())
                g, c, moved = check_math(e, rows, ys, weights)
                gc, ratio, cc = cosine(g, g0), float(g.norm() / g0.norm()), cosine(c, c0)
                lim = (.05, .999, .01, .95) if fmt == "fp32" else (.5, .99, .05, .8)
                if not (off < lim[0] and gc > lim[1] and abs(ratio - 1) < lim[2] and cc > lim[3] and moved == 1):
                    say(f"  {name}: not used, it doesn't match the reference (scores off by {off:.3f}, gradient {gc:.4f} and {ratio:.3f}, step {cc:.3f}, weights moved {moved:.0%}).")
                    continue
                e.load(weights)
                train_s, score_s = speed(e, docs)
                say(f"  {name}: matches the reference. Trains on {1 / train_s:.1f} and scores {1 / score_s:.1f} passages a second.")
                good.append((train_s * (1.15 if fmt == "bf16" and mps else 1), fmt, train_s, score_s))  # full precision unless clearly slower
            except RuntimeError as err:
                say(f"  {name}: could not run ({str(err).splitlines()[0][:90]}).")
        if good:
            _, e.fmt, train_s, score_s = min(good)
            e.load(weights)
            e.net.zero_grad(set_to_none=True)
            return e, train_s, score_s
        del e
    sys.exit("The model doesn't run correctly on this computer, so I stopped before training. See work/log.txt.")


def speed(e, docs):
    e.net.train()
    opt = torch.optim.AdamW(e.net.parameters(), lr=0.0, weight_decay=0.0)
    for k in range(6):
        if k == 2:
            sync(e.dev)
            t0 = time.time()
        b = docs[16 + k * BATCH : 16 + (k + 1) * BATCH]
        opt.zero_grad(set_to_none=True)
        step_loss(e, [d[1] for d in b], [d[0] for d in b], BATCH)
        torch.nn.utils.clip_grad_norm_(e.net.parameters(), 1.0)
        opt.step()
    sync(e.dev)
    train_s = (time.time() - t0) / (4 * BATCH)
    e.net.zero_grad(set_to_none=True)
    probe = [d[1] for d in docs[200:296]]
    e.logits(probe[:32])
    t0 = time.time()
    e.logits(probe)
    return train_s, (time.time() - t0) / len(probe)


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------- training
def add_hard_cases(eng, docs, step, total):
    """Recht's hard-negative idea: score unused human passages, and train on the most suspicious ones in place of ordinary human text."""
    path = WORK / "hard_cases.json"
    if not path.exists():
        with open(WORK / "pool.jsonl", encoding="utf-8") as f:
            pool = [json.loads(l) for l in f]
        z = eng.logits(pool, "looking for human passages it still finds suspicious")
        top = np.argsort(-z)[: min(MINED, len(pool) // 10)]
        p = sigmoid(z)
        say(f"Checked {len(pool):,} unused human passages: {int((p >= .5).sum()):,} looked like AI. Training on the {len(top):,} most suspicious.")
        save_json(path, [pool[i] for i in top])
        eng.net.train()
    hard = json.loads(path.read_text())
    rng = random.Random(SEED + 1)
    slots = [i for i in range(step * BATCH, min(len(docs), total * BATCH)) if docs[i][0] == 0 and docs[i][2] in ("matched_human", "recht_human", "short_human")]
    for i, t in zip(rng.sample(slots, min(len(hard), len(slots) // 3)), hard):
        docs[i] = (0, t, "hard_human")


def lr_at(p):
    return PEAK_LR * (p / .03 if p < .03 else .1 + .9 * .5 * (1 + math.cos(math.pi * (p - .03) / .97)))


def train(eng, docs, plan):
    final = WORK / "trained.safetensors"
    if final.exists():
        return
    opt = torch.optim.AdamW(eng.net.parameters(), lr=PEAK_LR, weight_decay=.01)
    ck, step, spent, total = WORK / "checkpoint.pt", 0, 0.0, plan["steps"]
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=True)
        eng.load(c["net"]), opt.load_state_dict(c["opt"])
        step, spent = c["step"], c["spent"]
        say(f"Carrying on from passage {step * BATCH:,} of {total * BATCH:,}.")
        del c
    torch.manual_seed(SEED + step)
    eng.net.train()
    mine_at = plan["mine_at"]
    if step > mine_at:
        add_hard_cases(eng, docs, mine_at, total)

    def snapshot():
        tmp = ck.with_suffix(".tmp")
        torch.save({"net": {k: v.detach().cpu() for k, v in eng.net.state_dict().items()}, "opt": opt.state_dict(), "step": step, "spent": spent}, tmp)
        tmp.replace(ck)
        save_json(WORK / "progress.json", {"step": step, "spent": spent})

    t_mark, saved, shown, run, bad = time.time(), time.time(), 0, collections.deque(maxlen=50), 0
    try:
        while step < total:
            p = max(step / total, spent / plan["train_seconds"])
            if p >= 1:
                say("Reached the time set aside for training; moving on to the tests.")
                break
            if step == mine_at:
                opt.zero_grad(set_to_none=True)
                add_hard_cases(eng, docs, mine_at, total)
                t_mark = time.time()
            b = docs[step * BATCH : (step + 1) * BATCH]
            for g in opt.param_groups:
                g["lr"] = lr_at(max(p, 1e-4))
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    loss = step_loss(eng, [d[1] for d in b], [d[0] for d in b], len(b))
                    break
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower() or eng.micro == 1:
                        raise
                    eng.micro //= 2
                    say(f"Ran short of memory; working in smaller pieces ({eng.micro} passages at a time).")
                    opt.zero_grad(set_to_none=True)
                    torch.mps.empty_cache()
            gn = float(torch.nn.utils.clip_grad_norm_(eng.net.parameters(), 1.0))
            if math.isfinite(loss) and math.isfinite(gn):
                opt.step()
                run.append(loss)
                bad = 0
            else:
                bad += 1
                say(f"Skipped a group of passages with a faulty result (step {step}).")
                if bad >= 5:
                    sys.exit("Training became unstable, so I stopped it. The released model is untouched. See work/log.txt.")
            step += 1
            now = time.time()
            spent, t_mark = spent + min(now - t_mark, 120), now  # a sleeping laptop doesn't use up the time
            if now - shown > 10:
                shown = now
                tick(f"  training: {step * BATCH:,} of {total * BATCH:,} passages, error {np.mean(run) if run else 0:.3f}, about {(total - step) * spent / step / 60:,.0f} min left")
            if now - saved > plan["save_every"]:
                snapshot()
                saved = t_mark = time.time()
                say(f"Saved at passage {step * BATCH:,} of {total * BATCH:,} (error {np.mean(run):.3f}).")
            if eng.dev == "mps" and step % 200 == 0:
                torch.mps.empty_cache()
    except KeyboardInterrupt:
        snapshot()
        say(f"Stopped and saved at passage {step * BATCH:,}. Run the same command to carry on.")
        sys.exit(0)
    eng.net.zero_grad(set_to_none=True)
    save_json(WORK / "trained.json", {"passages": step * BATCH, "minutes": spent / 60})
    save_file({k: v.detach().cpu().contiguous() for k, v in eng.net.state_dict().items()}, str(final))
    say(f"Training finished: {step * BATCH:,} passages in {spent / 60:,.0f} minutes (error {np.mean(run):.3f}).")
    ck.unlink(missing_ok=True)


# ---------------------------------------------------------------- tests
def test_sets(info, sizes):
    """name -> (texts, 'passage' for Recht's one-score-per-passage rule or 'tool' for the scorer's window rule, details)"""
    rng, S = random.Random(7), {}

    def take(rows, n):
        rows = list(rows)
        if n and n < len(rows):
            rows = [rows[i] for i in sorted(rng.sample(range(len(rows)), n))]
        return rows

    dev = take([r["text"] for n in ("splits_v2/dev", "splits_v2/pes2o_abs_dev") for r in rd(n)], sizes.get("dev_human"))
    S["dev_human"] = (dev, "passage", None)
    S["dev_ai"] = (take([r["text"] for n in ("dev_fresh", "dev_cont", "dev_edit", "dev_pes2o_abs", "v3_scholarly_dev") for r in rd("mirrors_v2/" + n)], sizes.get("dev_ai")), "passage", None)
    S["val_new_ai"], S["val_gov"] = ((take(info[k], sizes.get(k)), "passage", None) for k in ("val_new_ai", "val_gov"))
    S["val_short"] = ([" ".join(norm(t).split()[:60]) for t in take(dev, sizes.get("val_short", 1500))], "passage", None)
    for n in ("requests_2025", "requests_2023_24"):
        r = take(read_gz(f"test_{n}.jsonl.gz"), sizes.get(n))
        S[n] = ([x["text"] for x in r], "tool", [{"edit": x["edit"], "words": len(x["text"].split())} for x in r])
    r = take([x for n in ("heldout_fresh", "heldout_cont") for x in rd("mirrors_v2/" + n)], sizes.get("unseen_models"))
    S["unseen_models"] = ([x["text"] for x in r], "passage", [{"model": x["model"]} for x in r])
    r = take(read_gz("test_small_sets.jsonl.gz"), sizes.get("small_sets"))
    S["small_sets"] = ([x["text"] for x in r], "tool", [{"set": x["set"]} for x in r])
    r = take(rd("splits_v2/golden"), sizes.get("holdout"))
    S["holdout"] = ([x["text"] for x in r], "passage", [{"domain": x["domain"]} for x in r])
    S["holdout_60_words"] = ([" ".join(norm(x["text"]).split()[:60]) for x in take(r, sizes.get("holdout_60_words"))], "passage", None)
    r = take(read_gz("test_government.jsonl.gz"), sizes.get("government"))
    S["government"] = ([x["text"] for x in r], "tool", [{"kind": x["kind"]} for x in r])
    S["emails"] = ([x["text"] for x in take(rd("splits_v2/ood"), sizes.get("emails"))], "passage", None)
    return S


def score_set(eng, tag, name, S):
    path = WORK / "scores" / tag / f"{name}.json"
    texts, rule, _ = S[name]
    if path.exists():
        v = json.loads(path.read_text())
        if len(v) == len(texts):
            return np.array(v)
    W = [[norm(w) for w in windows(t)] if rule == "tool" else [norm(t)] for t in texts]
    z = iter(eng.logits([w for ws in W for w in ws], f"{tag}, {name}").tolist())
    v = [k2([next(z) for _ in ws]) for ws in W]
    save_json(path, v)
    return np.array(v)


def cutoffs(z):  # Recht's rule: the score that 1 in 100, 1,000 and 10,000 human passages exceed, and never below 0.5
    p = sigmoid(z)
    return {"thr_0.5": .5, **{f"fpr_{f:.4f}".rstrip("0").rstrip("."): max(.5, float(np.quantile(p, 1 - f))) for f in (.01, .001, .0001)}}


def pick_blend(eng, old, new, S):
    """Try the trained weights and two part-way blends with the released ones; keep the best on text used for neither training nor the final tests."""
    path = WORK / "choice.json"
    if path.exists():
        c = json.loads(path.read_text())
    else:
        rows = []
        for a in (1.0, .75, .5):
            eng.load({k: old[k] + a * (new[k] - old[k]) for k in old})
            z = {n: score_set(eng, f"blend_{int(a * 100)}", n, S) for n in ("select_human", "val_short", "val_gov", "select_ai", "val_new_ai")}
            hum = np.concatenate([z["select_human"], z["val_short"], z["val_gov"]])
            t = float(np.quantile(hum, .998))
            r = {"blend": a, "cutoff": t, "recht_ai": float((z["select_ai"] >= t).mean()), "new_ai": float((z["val_new_ai"] >= t).mean())}
            r["mean"] = (r["recht_ai"] + r["new_ai"]) / 2
            rows.append(r)
            say(f"  {int(a * 100)}% new weights: catches {r['recht_ai']:.1%} of Recht's AI text and {r['new_ai']:.1%} of replies to real requests, at the same rate of human text flagged.")
        c = {"tried": rows, "blend": max(rows, key=lambda r: (round(r["mean"], 3), -r["blend"]))["blend"]}
        save_json(path, c)
    a = c["blend"]
    say(f"Keeping the version with {int(a * 100)}% new weights.")
    return {k: (old[k] + a * (new[k] - old[k])).to(torch.float16) for k in old}, c  # half precision, like Recht's release


def wilson(k, n):
    if not n:
        return 0, 0
    p, z = k / n, 1.96
    m, s = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return max(0, m - s), min(1, m + s)


def sign_test(b, c):
    """Chance of a split at least this uneven if the two versions were equally good."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    lg = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
    return min(1.0, 2 * sum(math.exp(lg(i)) for i in range(k + 1)))


ROWS = [  # key, label, is it AI text?
    ("requests_2025", "Replies to real requests, 2025 chatbots", 1), ("requests_2023_24", "Replies to real requests, ChatGPT 2023–24", 1),
    ("unseen_models", "Recht's lab test, models never trained on", 1), ("dev_ai", "Recht's development set of AI text", 1),
    ("holdout", "Recht's human holdout (all 12 kinds of writing)", 0), ("holdout_60_words", "Same, first 60 words only", 0),
    ("government", "Pre-2022 government writing", 0), ("emails", "Emails from 2000–02 (Enron)", 0)]


def compare(eng, old, new, meta, S):
    Z = {}
    for tag, w in (("new", new), ("released", old)):
        eng.load(w)
        for name in ["dev_human"] * (tag == "new") + [r[0] for r in ROWS] + ["small_sets"]:
            Z[tag, name] = score_set(eng, tag, name, S)
        say(f"Scored the tests with the {'new' if tag == 'new' else 'released'} version.")
    thr = {"released": meta["thresholds"], "new": cutoffs(Z["new", "dev_human"])}
    res = {"cutoffs": thr, "tests": {}, "by": {}}
    for op in ("fpr_0.001", "fpr_0.0001"):
        for name, label, ai in ROWS:
            a, b = (sigmoid(Z[t, name]) >= thr[t][op] for t in ("released", "new"))
            n = len(a)
            res["tests"].setdefault(name, {"label": label, "ai": ai, "n": n})[op] = {
                "released": int(a.sum()), "new": int(b.sum()), "only_new": int((b & ~a).sum()), "only_released": int((a & ~b).sum()),
                "p": sign_test(int((b & ~a).sum()), int((a & ~b).sum())), "ci_released": wilson(int(a.sum()), n), "ci_new": wilson(int(b.sum()), n)}
        for name, key in (("small_sets", "set"), ("holdout", "domain"), ("government", "kind"), ("unseen_models", "model")):
            a, b = (sigmoid(Z[t, name]) >= thr[t][op] for t in ("released", "new"))
            g = collections.defaultdict(lambda: [0, 0, 0])
            for d, x, y in zip(S[name][2], a, b):
                g[d[key]][0] += 1
                g[d[key]][1] += int(x)
                g[d[key]][2] += int(y)
            res["by"][f"{name}@{op}"] = {k: {"n": v[0], "released": v[1], "new": v[2]} for k, v in sorted(g.items())}
        for name in ("requests_2025", "requests_2023_24"):
            a, b = (sigmoid(Z[t, name]) >= thr[t][op] for t in ("released", "new"))
            D = S[name][2]
            for lab, f in (("under 100 words", lambda d: d["words"] < 100), ("100 to 199 words", lambda d: 100 <= d["words"] < 200), ("200 words or more", lambda d: d["words"] >= 200),
                           ("edits of the person's text", lambda d: d["edit"]), ("written from scratch", lambda d: not d["edit"])):
                ix = [i for i, d in enumerate(D) if f(d)]
                res["by"].setdefault(f"{name}@{op}", {})[lab] = {"n": len(ix), "released": int(a[ix].sum()), "new": int(b[ix].sum())}
    res["matched"] = {}  # AI text caught when both versions wrongly flag the same share of Recht's human holdout
    for f in (.002, .001, .0005):
        cut = {t: float(np.quantile(Z[t, "holdout"], 1 - f)) for t in ("released", "new")}
        res["matched"][str(f)] = {name: {t: float((Z[t, name] >= cut[t]).mean()) for t in cut} for name, _, ai in ROWS if ai}
    return res


def verdict(res):
    t = {k: v["fpr_0.001"] for k, v in res["tests"].items()}
    rate = lambda k, w: t[k][w] / res["tests"][k]["n"]
    real = [k for k in ("requests_2025", "requests_2023_24") if rate(k, "new") - rate(k, "released") > .02 and t[k]["p"] < .01]
    lost = [k for k in ("unseen_models", "dev_ai") if rate(k, "released") - rate(k, "new") > .01 and t[k]["p"] < .01]
    worse = [k for k in ("holdout", "holdout_60_words", "government", "emails") if t[k]["new"] > 1.25 * t[k]["released"] and t[k]["p"] < .01]
    names = {r[0]: r[1] for r in ROWS}
    if len(real) == 2 and not lost and not worse:
        return "better", "Better. It catches more AI writing from real requests, and no test shows it doing worse."
    if not real and not lost and not worse:
        return "same", "No clear change. The new version did about as well as the released one."
    bits = (["it catches more on: " + "; ".join(names[k] for k in real)] if real else []) + (["it catches less on: " + "; ".join(names[k] for k in lost)] if lost else []) + (["it wrongly flags more human text on: " + "; ".join(names[k] for k in worse)] if worse else [])
    return "mixed", "Mixed. Compared with the released version, " + ", and ".join(bits) + "."


def report(res, extra):
    OUT.mkdir(exist_ok=True)
    kind, line = verdict(res)
    summary = {"verdict": kind, "line": line, **extra, **res}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    pc = lambda k, n: f"{k / n:.1%}" if k / n >= .1 else f"{k / n:.2%}"

    def table(ai):
        out = []
        for name, label, x in ROWS:
            if x == ai:
                r = res["tests"][name]
                n, d = r["n"], r["fpr_0.001"]
                diff = "no change" if d["new"] == d["released"] else "could be chance" if d["p"] >= .01 else "better" if (d["new"] > d["released"]) == bool(ai) else "worse"
                out.append(f"<tr><td>{html.escape(label)}</td><td>{n:,}</td><td>{pc(d['released'], n)}</td><td><b>{pc(d['new'], n)}</b></td><td>{diff}</td></tr>")
        return "".join(out)

    small = "".join(f"<tr><td>{html.escape({'casual': 'Casual AI texts', 'polished': 'Polished AI texts', 'government_ai': 'AI text in government style', 'everyday_ai': 'AI text, everyday styles'}[k])}</td><td>{v['n']}</td><td>{v['released']}</td><td><b>{v['new']}</b></td></tr>" for k, v in res["by"]["small_sets@fpr_0.001"].items())
    head = "<tr><th>{}</th><th>Texts</th><th>Released</th><th>New</th><th>Difference</th></tr>"
    page = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Wizard Boxer retraining results</title>
<style>body{{font:17px/1.5 -apple-system,system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;color:#1b1b1b;background:#fff}}h1{{font-size:28px;margin:0 0 8px}}h2{{font-size:19px;margin:32px 0 4px}}
.v{{font-size:20px;margin:0 0 20px}}table{{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}}td,th{{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid #ddd;vertical-align:top}}td:nth-child(n+2),th:nth-child(n+2){{text-align:right;white-space:nowrap}}p{{margin:6px 0 10px}}.s{{color:#555;font-size:15px}}</style>
<h1>Wizard Boxer retraining results</h1><p class="v">{html.escape(line)}</p>
<h2>AI writing caught (higher is better)</h2><table>{head.format('Test')}{table(1)}</table>
<h2>Human writing wrongly flagged (lower is better)</h2><table>{head.format('Test')}{table(0)}</table>
<h2>Small checks</h2><p class="s">Number caught. These sets are too small to settle anything by themselves.</p><table>{head.format('Set').replace('<th>Difference</th>', '')}{small}</table>
<p class="s">All at the scorer's default cutoff, which was reset for the new version on the same {extra['dev_human']:,} human texts. “Better” or “worse” means a gap this size would turn up by chance less than 1 time in 100 if the two versions were equally good.</p>
<h2>What to do next</h2><p>The full results are in <b>summary.json</b> (in this folder). The new model is in <b>new-model</b>, in the same format as Recht's release. Nothing has been published or uploaded.</p>
<p class="s">Trained on {extra['trained_passages']:,} passages in {extra['train_minutes']:,.0f} minutes ({html.escape(extra['engine'])}); {int(extra['blend'] * 100)}% new weights.</p></html>"""
    (OUT / "report.html").write_text(page, encoding="utf-8")
    return line


# ---------------------------------------------------------------- main
def main():
    global TOK
    ap = argparse.ArgumentParser()
    ap.add_argument("hours", nargs="?", type=float, default=8.0, help="how long the whole run may take")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-passages", type=int, default=0, help="for testing")
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--sizes", type=json.loads, default={}, help="for testing")
    args = ap.parse_args()
    if not 1 <= args.hours <= 48:
        sys.exit("Give the number of hours as a figure from 1 to 48, for example: python train.py 8")
    t0 = time.time()
    WORK.mkdir(exist_ok=True)
    check_drive()
    download()
    TOK = AutoTokenizer.from_pretrained(MODEL)
    docs, info = prepare(args.epochs, args.sizes)
    old = {k: v.to(torch.float32) for k, v in load_file(str(DL / WEIGHTS)).items()}
    meta = json.loads((DL / META).read_text())
    eng, train_s, score_s = choose_engine(old, docs, args)
    del old  # read again for the tests; frees memory while training

    trained = (WORK / "trained.safetensors").exists()
    prog = json.loads((WORK / "progress.json").read_text()) if (WORK / "progress.json").exists() else {"step": 0, "spent": 0.0}
    plan = json.loads((WORK / "plan.json").read_text()) if (WORK / "plan.json").exists() else None
    if plan is None or (plan["hours"] != args.hours and not trained):
        budget = args.hours * 3600 * .92 - (time.time() - t0)
        fixed = 3 * 8100 + 20477 + 2 * (1520 * 1.3 + 1982 * 1.3 + 977 + 4142 + 2178 * 1.3 + 60)  # passages scored whatever the speed
        spare = max(0, budget * .3 - fixed * score_s)
        hold = int(min(105322, max(12000, spare / score_s / 3)))
        sizes = {"holdout": hold, "holdout_60_words": min(hold, 20000), "emails": min(15000, max(3000, hold // 5)), **args.sizes}
        test_seconds = (fixed + 2 * (sizes["holdout"] + sizes["holdout_60_words"] * .3 + sizes["emails"])) * score_s
        room = max(1800, budget - test_seconds - MINE_POOL * .5 * score_s)
        n = min(len(docs), prog["step"] * BATCH + int(room / train_s / 1.05), args.max_passages or 10 ** 9)
        mine_at = plan["mine_at"] if plan and (WORK / "hard_cases.json").exists() else max(prog["step"], int(n // BATCH * MINE_AT))
        plan = {"steps": n // BATCH, "mine_at": mine_at, "train_seconds": prog["spent"] + room, "test_seconds": test_seconds, "sizes": sizes, "save_every": 1500, "hours": args.hours}
        save_json(WORK / "plan.json", plan)
    n = plan["steps"] * BATCH
    if not trained:
        say(f"Plan: train on {n:,} passages ({n / info['per_epoch']:.1f} passes over the new mix), then test against the released version.")
        left = (n - prog["step"] * BATCH) * train_s * 1.05 + plan["test_seconds"] + MINE_POOL * .5 * score_s
        say(f"ALL CHECKS PASSED. It should finish around {clock(time.time() + left)}. You can leave it now: plugged in, lid open.")
    train(eng, docs, plan)
    del docs
    old = {k: v.to(torch.float32) for k, v in load_file(str(DL / WEIGHTS)).items()}
    new = load_file(str(WORK / "trained.safetensors"))

    say("Testing the new version.")
    S = test_sets(info, plan["sizes"])
    rng = random.Random(99)
    pick = lambda k, m: ([S[k][0][i] for i in sorted(rng.sample(range(len(S[k][0])), min(m, len(S[k][0]))))], "passage", None)
    S["select_human"], S["select_ai"] = pick("dev_human", args.sizes.get("select_human", 5000)), pick("dev_ai", args.sizes.get("select_ai", 1500))
    final, choice = pick_blend(eng, old, new, S)
    res = compare(eng, old, final, meta, S)
    nm = OUT / "new-model"
    nm.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in final.items()}, str(nm / WEIGHTS), metadata={"format": "pt"})
    zh, za = (sigmoid(json.loads((WORK / "scores" / "new" / f"{k}.json").read_text())) for k in ("dev_human", "dev_ai"))
    m2 = {**meta, "device": eng.dev, "thresholds": res["cutoffs"]["new"], "dev_metrics": {k: {"threshold": round(t, 5), "dev_fpr": round(float((zh >= t).mean()), 5), "dev_recall": round(float((za >= t).mean()), 5)} for k, t in res["cutoffs"]["new"].items()},
          "note": "Continued from v0.3.1 on a wider mix of writing. Local experiment, not a release."}
    for k in ("dev_auc", "train_seconds", "n_train_pairs", "trainable_params"):
        m2.pop(k, None)
    (nm / META).write_text(json.dumps(m2, indent=2))
    done = json.loads((WORK / "trained.json").read_text())
    line = report(res, {"date": time.strftime("%Y-%m-%d %H:%M"), "engine": f"{eng.dev}, {eng.attn}, {eng.fmt}", "computer": platform.platform(), "versions": {"torch": torch.__version__, "python": platform.python_version()},
                        "trained_passages": done["passages"], "train_minutes": done["minutes"], "blend": choice["blend"], "blends_tried": choice["tried"], "mix": info["kinds"], "peak_lr": PEAK_LR, "dev_human": len(S["dev_human"][0]), "plan": plan})
    say("DONE. " + line)
    say("Results: results/report.html")
    if sys.platform == "darwin":
        subprocess.run(["open", str(OUT / "report.html")])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command to carry on where it left off.")
