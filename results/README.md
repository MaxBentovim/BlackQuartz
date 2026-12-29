# Test results

`tests.csv` counts the texts that each model flagged, at each cutoff. In the "AI writing" rows, higher is better. In the "Human writing" rows, every flag is a mistake.

| Column | What it is |
|---|---|
| `texts` | How many texts are in the test |
| `wizard_boxer_default`, `wizard_boxer_strict` | Wizard Boxer v0.3.1 at its default and strict cutoffs, 0.87391 and 0.99909 |
| `black_quartz_1_in_1000` | Black Quartz with `--cutoff 1-in-1000` (0.98733) |
| `black_quartz_default` | Black Quartz as it runs by default, 1 in 5,000 (0.99830) |
| `black_quartz_1_in_10000` | Black Quartz with `--cutoff 1-in-10000` (0.99868) |

The tests were run from 24 to 29 December 2026 by the people who made the model, and nobody else has checked them yet. The cutoffs were set on other texts. [SOURCES.md](../SOURCES.md) says where the tests come from.
