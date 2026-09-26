# Laya zero-shot tag questions (experiment, not plugin code)

Asks [Laya](https://laya.convaiinnovations.com/) (a 421M ModernBERT-large
decision encoder, Apache 2.0) one boolean question per scene x tag - "does this
description indicate the tag X?" - and scores the calibrated P(true) as extra
evidence on the plugin's held-out folds. Needs a GPU (each question re-encodes
the full description: ~380 tokens per question, ~375 questions/s on an RTX
4090) and a `node build/index.mjs --text` pull.

```
python -m venv venv && venv/Scripts/pip install -r requirements.txt   # + a CUDA torch wheel
node export-cases.mjs --seed=1 --n=1000                      # description fold
node export-cases.mjs --seed=1 --n=1000 --strip=tags,performers   # cold start
python run-laya.py laya-cases-seed1.json out.json --mode rerank --topk 100 [--prompt explicit]
node score.mjs laya-cases-seed1.json out.json --mode=rerank
```

Result (2026-09-21): no usable signal. Among the plugin's top-100 candidates
the AUC of Laya's probability for hidden-vs-absent tags is 0.54 (prior alone
0.77, plugin 0.91) and it answers yes to most tags regardless of the text; ranking by Laya alone scores 2% recall@15 (popularity 36%),
and adding it to the plugin at any weight is flat to strongly negative. See
PRD section 8.
