# Where the text came from

The training text isn't in this repository, because much of it belongs to the people who wrote it. This page lists what was used and what each source says about its terms, so that anyone can judge it. It's a record, not legal advice.

The human writing added here dates from before 2022. Recht's is from before November 2022, when ChatGPT was released.

## Added for Black Quartz

| Source | What was used | Terms the source states |
|---|---|---|
| LMArena's human-preference conversations: the [55k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k), [100k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-100k) and [140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) sets | 10,180 chatbot replies and 228 AI-written letters and emails | 55k set: Apache 2.0. The other two: questions CC BY 4.0, replies under each model provider's terms |
| Federal Register, Weekly Compilation of Presidential Documents and Congressional Record, from the [Common Pile](https://huggingface.co/common-pile) | 8,965 government documents | Public domain |
| Public comments printed in the Federal Register in 2002, from the Common Pile | 1,500 emails | Public domain |
| Congressional hearings and the Congressional Record, from the Common Pile | 499 letters | Public domain |
| [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) | 1,200 complaints from 2015 to 2021, which people agreed to have published | Public domain |
| R mailing lists: r-sig-geo, r-sig-mac, r-package-devel and r-announce | 3,200 emails from 1998 to 2021 | The [archive](https://archives.rstats.dev/terms/) offers them for information and research, and says that each message belongs to its author |

- **The chatbot replies** come from 31 models released under Apache 2.0, MIT or a modified MIT license. Replies from Llama, Gemma and closed models were left out of training. One of the 31, Starling-LM-7B-alpha (305 replies), is tagged Apache 2.0, but [its page](https://huggingface.co/berkeley-nest/Starling-LM-7B-alpha) also says that it's for non-commercial use.
- **The letters and emails** had the names and addresses after the last sentence cut, and every number replaced by 0. Email addresses were removed, except for 68 written in the "name at example.com" style that the lists use. Most mentions of Microsoft in the 2002 comments were changed to made-up company names, so that the model couldn't learn the name as a clue.
- **The R emails** can all be found in the [archive's data](https://github.com/r-mailing-lists/data). They were taken from another copy of the same lists.

## Carried over from Wizard Boxer

Black Quartz started from Wizard Boxer v0.3.1 and was trained again on part of the [data that Ben Recht published](https://huggingface.co/datasets/brecht18/wizard-boxer-data): 69,265 pairs of human texts and AI versions of them. His page lists seven chatbots and 13 public collections of human writing, each under its own terms. Some of those terms may limit commercial use.

## Used only for testing

| Source | What was used | Terms the source states |
|---|---|---|
| LMArena's 140k set | 1,416 replies from 2025 chatbots, including GPT, Claude and Gemini | As above |
| [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), Allen Institute for AI | 2,385 ChatGPT replies from 2023 and 2024 | ODC-BY 1.0 |
| Wizard Boxer's published test data | 26,672 human texts, 586 essays by English learners, 977 AI texts from four chatbots, 4,142 AI texts from the development set and 15,000 Enron emails | As above |
| Federal Register, presidential documents and Congressional Record | 2,178 documents | Public domain |
| [ritesh's copy of Wizard Boxer](https://github.com/ritesh/wizard-boxer) | 28 texts written by Claude | MIT |

No conversation appears in both training and testing.
