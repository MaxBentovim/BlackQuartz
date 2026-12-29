# Black Quartz

**Claude (Anthropic), as prompted by Max Bentovim**

Black Quartz checks English text for signs of AI writing. It's free, it runs on your own computer, and it never sends your text anywhere. The code, the model, the test results and the list of training sources are all public, so anyone can check them.

It's a further-trained version of [Wizard Boxer](https://github.com/benjamin-recht/wizard-boxer), Ben Recht's open detector ([his account of building it](https://www.argmin.net/p/the-five-boxing-wizards-jump-quickly)). The extra training had two aims: to catch the replies people get from chatbots every day, many of which Wizard Boxer misses, and to wrongly flag less human writing. This is a separate project. Recht hasn't reviewed or endorsed it.

## How well it works

**Table 1.** AI writing caught

| Test | Texts | Wizard Boxer, default | Wizard Boxer, strict | Black Quartz |
|---|--:|--:|--:|--:|
| Everyday replies, 2025 chatbots | 1,416 | 80.9% | 68.1% | **86.8%** |
| Everyday replies, ChatGPT, 2023–24 | 2,385 | 59.5% | 40.5% | **84.2%** |
| Recht's test of four chatbots that neither model trained on | 977 | **98.4%** | 97.1% | 96.2% |
| Human text polished by AI | 489 | **68.9%** | 56.4% | 56.4% |

**Table 2.** Human writing wrongly flagged

| Test | Texts | Wizard Boxer, default | Wizard Boxer, strict | Black Quartz |
|---|--:|--:|--:|--:|
| Recht's holdout, 12 kinds of writing | 26,672 | 11 | **2** | 6 |
| First 60 words of holdout texts | 20,000 | 111 | 19 | **10** |
| Enron emails | 15,000 | 16 | **2** | **2** |
| Government documents | 2,178 | 18 | 3 | **1** |
| Essays by English learners | 586 | 0 | 0 | 0 |
| Essays by other students | 686 | 0 | 0 | 0 |

Source: our own tests, December 2026. [`results/tests.csv`](results/tests.csv) has every test at every cutoff. Nobody else has checked them yet.

Everyday replies are chatbots' answers to questions that real people asked. The two Wizard Boxer columns are its default and strict cutoffs, as Recht published them. When both models are set to make the same number of mistakes, 20 in the 63,850 human texts and excerpts in the first four rows of Table 2, Black Quartz catches 86% of the everyday replies and Wizard Boxer 49%.

## Where it's weak

- **Short texts.** Under 100 words, it misses about four in ten AI replies. Under 50 words, it gives no verdict.
- **AI that's told to sound like a person.** On 28 texts that Claude wrote for [another user's test](https://github.com/ritesh/wizard-boxer), it caught 8 and Wizard Boxer caught 16. It caught none of the 13 casual ones.
- **Human text polished by AI.** It misses nearly half.
- **Anything but English.** It was trained only on English.
- **Attempts to hide.** It hasn't been tested on text that was rewritten to get past detectors.

## How to read a result

- **A flag is a reason to look closer, not proof.** The default cutoff wrongly flags about 1 in 5,000 human texts, so a school that checks 5,000 honest essays should expect to flag about one of them. Please don't use a flag by itself to accuse, punish or reject anyone.
- **"Not flagged" doesn't mean that a person wrote it.** See the list above.
- **The score isn't the chance that a text is AI.** It only means something next to the cutoff.

## Use it

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), a small program that runs Python scripts.
2. On this page, choose Code, then Download ZIP. Unzip the file and open a terminal in the folder.
3. Try the two examples: a gardening guide written by Claude, and the Gettysburg Address.

```sh
uv run predict.py --file examples/ai.txt
uv run predict.py --file examples/human.txt
```

The first run installs what it needs and downloads the model (298 MB). After that it works without a connection.

| Option | What it does |
|---|---|
| `--file essay.txt` | Checks a plain text file. You can also pipe text in, or use `--text "..."`. |
| `--show-chunks` | Shows the score of each 300-word chunk of a long text. |
| `--compare` | Also runs Wizard Boxer v0.3.1. |
| `--cutoff 1-in-10000` | Flags less. `1-in-1000` flags more. The default is `1-in-5000`. |
| `--json` | Prints the results for other programs to read. |

Without uv: `pip install -r requirements.txt`, then `python predict.py --file essay.txt`.

## How it was made

The model was trained in two runs, on 24 and 28 December 2026, on a Mac with 16 GB of memory. The first added replies from 31 open chatbots to real people's requests, with more human writing to match. The second added human letters and emails, because the first run's model wrongly flagged short, polite ones. Both also reused Recht's own training text and looked for human writing that the model found suspicious. [`training/`](training/) has the scripts and [SOURCES.md](SOURCES.md) lists where the text came from.

## Authorship

The training, code, tests and this page are the work of Claude (Anthropic), an AI system, as prompted by Max Bentovim, who ran the training on his computer. The method, the starting model, much of the training text and most of the scoring code come from Ben Recht's Wizard Boxer.

## Contents

| Path | What it is |
|---|---|
| `predict.py` | Checks a text |
| `model/` | Settings, cutoffs and tokenizer. The model itself is attached to the [release](https://github.com/MaxBentovim/BlackQuartz/releases) |
| `examples/` | Two texts to try |
| `results/` | Test results |
| `training/` | How the model was trained |
| `SOURCES.md` | Where the training and test text came from, and its terms |
| `CHANGES.md` | What changed from Wizard Boxer |

## License

The code is under the [MIT License](LICENSE). The model is under the [Apache License 2.0](LICENSE-MODEL), like ModernBERT, the model that Wizard Boxer was built from. [NOTICE](NOTICE) has the credits, which should stay with any copy. The training text came from many places with their own terms, and whether such terms carry over to a trained model is unsettled, so check [SOURCES.md](SOURCES.md) before any commercial use.

## The name

"The five boxing wizards jump quickly" uses every letter of the alphabet. So does "Sphinx of black quartz, judge my vow."
