# Changes

## 1.0

The first release. These are the changes from Wizard Boxer v0.3.1.

**The model**

- Trained further on replies from 31 open chatbots to real people's everyday requests, and on AI-written letters and emails.
- Trained on more human writing: government documents, letters, emails and consumer complaints, all from before 2022, and short excerpts from the text Recht published.
- Two more rounds of looking for human writing that the model finds suspicious, and training on it.
- New cutoffs, set on the same 20,477 human texts that Recht used for his.

**The script**

- The default cutoff wrongly flags about 1 in 5,000 of those texts. Wizard Boxer's default is about 1 in 1,000.
- It says "flagged" or "not flagged" instead of "AI" or "human", because a text that isn't flagged can still be AI-written.
- It gives no verdict on texts under 50 words, and it warns about short texts and text that isn't in English.
- For a long text, it says which part is over the cutoff.
- It checks the model file every time it runs, and checks that the graphics chip gives the expected scores before using it.
- Everything except the model file is in this repository, so nothing is downloaded from Hugging Face.
- `--compare` also runs Wizard Boxer v0.3.1. The bag-of-words model and the older versions were left out.
