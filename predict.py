#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=1.26",
#     "safetensors>=0.4",
#     "torch>=2.3",
#     "transformers>=4.48",
# ]
# ///
"""Black Quartz: check English text for signs of AI writing, on your own computer.

  uv run predict.py --file essay.txt                  check a text file
  uv run predict.py --file report.txt --show-chunks   show the score of each chunk
  uv run predict.py --file essay.txt --compare        also run Wizard Boxer v0.3.1
  pbpaste | uv run predict.py                         check the clipboard (Mac)

The first run downloads the model (298 MB) from this project's GitHub release and
checks its SHA-256 fingerprint. After that it needs no network connection. Your text
is scored on your computer and isn't sent anywhere.

Adapted from standalone/predict.py in Wizard Boxer (https://github.com/benjamin-recht/wizard-boxer),
Copyright (c) 2026 Benjamin Recht, MIT License. The text clean-up, the chunks, the network and the
rule for long documents are unchanged, because the model depends on them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "model"
CACHE_DIR = Path(os.environ.get("BLACK_QUARTZ_CACHE", Path.home() / ".cache" / "black-quartz"))
CARDS = {"black-quartz": "black-quartz-v1.json", "wizard-boxer": "wizard-boxer-v0.3.1.json"}
CUTOFFS = {"1-in-1000": "1 in 1,000", "1-in-5000": "1 in 5,000", "1-in-10000": "1 in 10,000"}
CHUNK_WORDS, CHUNK_STEP, SHORTEST_TAIL, MAX_TOKENS = 300, 250, 80, 512
TOO_SHORT, SHORT = 50, 100

_ELI5_LINK_RE = re.compile(r"\[([^\]]+)\]\(_URL_\d+_\)")
_ELI5_BARE_URL_RE = re.compile(r"_URL_\d+_")
_DIGITS_RE = re.compile(r"\d+(?:[.,]\d+)*")
_PDF_RUNON_RE = re.compile(r"([a-z])\.([A-Z][a-z])")
_PDF_HYPHEN_NL_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_PDF_FOOTNOTE_RE = re.compile(r"(?<=[A-Za-z\)\"'])([.?!,;])(\d{1,3})(?=\s+[A-Z]|\s|$)")
_COMMON_WORDS = set(
    "a all an and are as at be been but by can for from had has have he her his i if in is it its me more my not of on or "
    "our out she so that the their there they this to was we were what when which who will with would you your".split()
)


# ---------------------------------------------------------------- text

def normalize_text(text: str, mask_digits: bool = True) -> str:
    """The clean-up used in training: plain quotes, one space between words, and every number replaced by 0."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _PDF_HYPHEN_NL_RE.sub(r"\1\2", text)
    text = _PDF_FOOTNOTE_RE.sub(r"\1", text)
    text = _ELI5_LINK_RE.sub(r"\1", text)
    text = _ELI5_BARE_URL_RE.sub("", text)
    text = _PDF_RUNON_RE.sub(r"\1. \2", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    if mask_digits:
        text = _DIGITS_RE.sub("0", text)
    return re.sub(r"\s+", " ", text).strip()


def make_chunks(text: str) -> list[tuple[int, int, str]]:
    """Overlapping 300-word chunks, a new one every 250 words. Up to 380 words stays in one piece."""
    words = text.split()
    n = len(words)
    if n <= CHUNK_WORDS + SHORTEST_TAIL:
        return [(0, n, text)]
    chunks: list[tuple[int, int, str]] = []
    start = 0
    while start < n:
        end = min(n, start + CHUNK_WORDS)
        if chunks and end - start < SHORTEST_TAIL:
            first = chunks[-1][0]  # stretch the last chunk over a short tail instead of dropping it
            chunks[-1] = (first, n, " ".join(words[first:n]))
            break
        if end == n and end - start < CHUNK_WORDS:
            start = max(0, n - CHUNK_WORDS)  # start the final chunk earlier so that it is full length
        chunks.append((start, end, " ".join(words[start:end])))
        if end == n:
            break
        start += CHUNK_STEP
    return chunks


def looks_english(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", text.lower())
    return len(words) < 20 or sum(w in _COMMON_WORDS for w in words) / len(words) >= 0.18


# ---------------------------------------------------------------- the model file

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def find_weights(card: dict, cache: Path) -> Path:
    """Use the copy in model/ or the cache if there is one; otherwise download it. Always check the fingerprint."""
    for path in (MODEL_DIR / card["file"], cache / card["file"]):
        if path.exists():
            if sha256(path) != card["sha256"]:
                raise SystemExit(f"{path} is damaged or isn't the published {card['name']} model. Delete it and run this again.")
            return path
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the {card['name']} {card['version']} model ({card['bytes'] / 1e6:.0f} MB, first run only)...", file=sys.stderr)
    fd, name = tempfile.mkstemp(dir=cache, prefix=".download-")
    tmp = Path(name)
    try:
        request = urllib.request.Request(card["url"], headers={"User-Agent": "black-quartz"})
        with urllib.request.urlopen(request) as reply, os.fdopen(fd, "wb") as out:
            done, shown = 0, 0
            for part in iter(lambda: reply.read(1 << 20), b""):
                out.write(part)
                done += len(part)
                percent = min(100, int(100 * done / card["bytes"]))
                if percent >= shown + 10:
                    shown = percent - percent % 10
                    print(f"  {shown}%", file=sys.stderr, flush=True)
        if sha256(tmp) != card["sha256"]:
            raise SystemExit("The download doesn't match the published fingerprint, so it wasn't used. Please try again.")
        tmp.replace(cache / card["file"])
    except OSError as e:
        raise SystemExit(f"The model couldn't be downloaded ({e}).\nYou can download it yourself from {card['url']}\nand put it in {MODEL_DIR}")
    finally:
        tmp.unlink(missing_ok=True)
    return cache / card["file"]


# ---------------------------------------------------------------- scoring

class Scorer:
    """Runs one model on this computer: on the graphics chip if that gives the right answers, otherwise on the processor."""

    def __init__(self, card: dict, cache: Path = CACHE_DIR, device: str = "auto"):
        weights = find_weights(card, cache)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")  # everything needed is in model/
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        config = AutoConfig.from_pretrained(MODEL_DIR)
        if hasattr(config, "reference_compile"):
            config.reference_compile = False

        class Detector(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = AutoModel.from_config(config, attn_implementation="sdpa")
                self.head = torch.nn.Linear(config.hidden_size, 1)

            def forward(self, ids, mask):
                h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
                m = mask.unsqueeze(-1).type_as(h)
                return self.head((h * m).sum(1) / m.sum(1).clamp(min=1e-6)).squeeze(-1)

        self.torch, self.card = torch, card
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.net = Detector()
        self.net.load_state_dict({k: v.float() for k, v in load_file(str(weights)).items()})
        self.net.eval()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        if device != "cpu" and not self._works():
            print(f"The graphics chip ({device}) doesn't give the expected scores here, so this uses the processor instead.", file=sys.stderr)
            self.device = "cpu"
        self.net.to(self.device)

    def _works(self) -> bool:
        try:
            self.net.to(self.device)
            return abs(self.logits([self.card["check"]["text"]])[0] - self.card["check"]["logit"]) < 0.05
        except Exception:
            return False

    def logits(self, texts: list[str], batch: int = 16) -> list[float]:
        out: list[float] = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self.tokenizer(texts[i : i + batch], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
                out += self.net(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)).float().cpu().tolist()
        return out

    def scores(self, texts: list[str]) -> list[float]:
        return self.torch.sigmoid(self.torch.tensor(self.logits(texts), dtype=self.torch.float64)).tolist()


def document_score(scores: list[float]) -> float:
    """The highest chunk, or the second highest when there are three or more, so that one odd chunk can't flag a long text."""
    ranked = sorted(scores, reverse=True)
    return ranked[1] if len(ranked) >= 3 else ranked[0]


def judge(chunks: list[tuple[int, int, str]], scores: list[float], cutoff: float, n_words: int) -> dict:
    score = document_score(scores)
    ranked = sorted(scores, reverse=True)
    flagged = score >= cutoff
    return {
        "flagged": flagged and n_words >= TOO_SHORT,
        "verdict": "TOO SHORT TO JUDGE" if n_words < TOO_SHORT else "FLAGGED" if flagged else "NOT FLAGGED",
        "p_ai": round(score, 5),
        "threshold": round(cutoff, 5),
        "flagged_windows": sum(s >= cutoff for s in scores),
        "n_windows": len(scores),
        "p_max": round(ranked[0], 5),
        "p_k2": round(ranked[min(1, len(ranked) - 1)], 5),
        "p_mean": round(sum(scores) / len(scores), 5),
        "windows": [{"start_word": a, "end_word": b, "p_ai": round(s, 5), "flagged": s >= cutoff} for (a, b, _), s in zip(chunks, scores)],
    }


# ---------------------------------------------------------------- command line

def read_input(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    if args.file is not None:
        try:
            return args.file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise SystemExit(f"{args.file.name} isn't a plain text file. Save it as plain text (UTF-8), or copy the text and pipe it in.")
        except OSError as e:
            raise SystemExit(f"Can't read {args.file}: {e.strerror}.")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Give it some text: --file essay.txt, --text \"...\", or pipe it in.")


def spans(windows: list[dict]) -> str:
    """The parts over the cutoff, with overlapping chunks joined up."""
    out: list[list[int]] = []
    for w in windows:
        if w["flagged"]:
            if out and w["start_word"] <= out[-1][1]:
                out[-1][1] = w["end_word"]
            else:
                out.append([w["start_word"], w["end_word"]])
    return ", ".join(f"{a + 1:,} to {b:,}" for a, b in out)


def report(name: str, r: dict, cutoff_name: str, show_chunks: bool) -> None:
    n, k = r["n_windows"], r["flagged_windows"]
    print(f"\n{name}: {r['verdict']}")
    print(f"  Score {r['p_ai']:.5f}, cutoff {r['threshold']:.5f} ({cutoff_name})")
    if n > 1:
        print(f"  {k} of {n} chunks over the cutoff" + (f": words {spans(r['windows'])}" if 0 < k < n else ""))
        if k and not r["flagged"]:
            print("  One chunk isn't enough to flag a text this long.")
    if show_chunks:
        for w in r["windows"]:
            print(f"    words {w['start_word'] + 1:>6,} to {w['end_word']:>6,}   {w['p_ai']:.5f}{'   over the cutoff' if w['flagged'] else ''}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Black Quartz: check English text for signs of AI writing, on your own computer.")
    ap.add_argument("--file", type=Path, help="a plain text file to check")
    ap.add_argument("--text", help="text to check, in quotation marks")
    ap.add_argument("--cutoff", choices=list(CUTOFFS), default="1-in-5000",
                    help="how rarely it should wrongly flag human writing (default: 1-in-5000)")
    ap.add_argument("--compare", action="store_true", help="also run Wizard Boxer v0.3.1, the model this one was built from")
    ap.add_argument("--show-chunks", action="store_true", help="show the score of each chunk")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    ap.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR, help="where to keep the downloaded model")
    args = ap.parse_args()
    if not (MODEL_DIR / CARDS["black-quartz"]).exists():
        raise SystemExit("The model folder is missing. Download the whole repository, not just predict.py.")

    text = normalize_text(read_input(args), mask_digits=False)
    n_words = len(text.split())
    if n_words == 0:
        raise SystemExit("There's no text to check.")
    chunks = make_chunks(text)
    ready = [normalize_text(c[2]) for c in chunks]

    warnings = []
    if n_words < TOO_SHORT:
        warnings.append(f"This is {n_words} words. The model needs at least {TOO_SHORT}, so don't rely on the score.")
    elif n_words < SHORT:
        warnings.append(f"This is a short text. Under {SHORT} words, it misses about four in ten AI replies.")
    if not looks_english(text):
        warnings.append("This doesn't look like English. The model was trained only on English, so don't rely on the score.")

    results, names = {}, {}
    for key in ["black-quartz"] + (["wizard-boxer"] if args.compare else []):
        card = json.loads((MODEL_DIR / CARDS[key]).read_text(encoding="utf-8"))
        cutoff = args.cutoff if args.cutoff in card["cutoffs"] else card["default_cutoff"]
        results[key] = judge(chunks, Scorer(card, args.cache_dir, args.device).scores(ready), card["cutoffs"][cutoff], n_words)
        names[key] = (f"{card['name']} {card['version']}", CUTOFFS[cutoff])

    if args.json:
        print(json.dumps({"tool": "black-quartz", "n_words": n_words, "n_windows": len(chunks), "warnings": warnings,
                          "predictions": {k: {"model": names[k][0], "cutoff": names[k][1], **r} for k, r in results.items()}}, indent=2))
        return
    print(f"{n_words:,} words" + (f" in {len(chunks)} chunks" if len(chunks) > 1 else ""))
    for w in warnings:
        print(f"Warning: {w}")
    for key, r in results.items():
        report(*names[key][:1], r, names[key][1], args.show_chunks)
    print("\nA flag is a reason to look closer, not proof. A text that isn't flagged can still be AI-written.")


if __name__ == "__main__":
    main()
