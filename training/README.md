# How the model was trained

These are the two scripts as they were run, with a few on-screen messages reworded. They're here to be read. They won't run from this repository alone, because the text they were trained on isn't in it ([SOURCES.md](../SOURCES.md) says why).

| | First run, `train.py` | Second run, `round2.py` |
|---|---|---|
| Date | 24 to 25 December 2026 | 28 December 2026 |
| Started from | Wizard Boxer v0.3.1 | The first run's model |
| Passages | 59,920 | 14,400 |
| Training time | 293 minutes | 41 minutes |
| Highest learning rate | 0.00002 | 0.00001 |

Both ran on a Mac with 16 GB of memory, on its graphics chip.

**First run.** About half the passages were Recht's own training pairs, so that the model kept what it knew. A fifth were new chatbot replies, with human writing cut to the same lengths so that length couldn't be a clue. The rest were short human passages and government documents. Partway through, the model read 40,000 human passages that it hadn't trained on, and the 4,000 it found most suspicious were added.

**Second run.** The first run's model wrongly flagged short, polite emails. The second run added human letters and emails, half of them the ones the first run's model found most suspicious, along with AI-written letters and more of the first run's mix.

**Cutoffs.** They were set on the 20,477 human texts in Recht's development data. The default, 0.99830, is the score that 1 in 5,000 of those texts reach.

`requirements.txt` lists the exact package versions.
