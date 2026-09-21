# PRD - Stash Tag Recommender

Status: implemented and verified · Date: 2026-09-19 · Repo: `claude_stash_tag_rec` (local git only, no remote)

## 1. Goals and principles

A Stash plugin that recommends tags in the scene edit view from what the library already knows - the scene's existing tags, performers (and their attributes), studio, director and date - using association statistics only. Hard constraints: **read-only against the running Stash instance** (queries only, ever; staging a tag into the unsaved edit form is UI, saving is the user's click), **no generative AI**, **self-contained install with nothing to run on the Stash host or elsewhere**, **git local only, no push**.

Design principles, each of which the rest of this document makes concrete:

1. **Sparse counts are shrunk, never ranked raw.** A tag seen once on a 2-scene performer is not an association; every conditional is a Beta-shrunk count ratio and every table is selected by shrunk shift.
2. **One score scale, one output.** Evidence combines as log-odds shifts (naive Bayes) and the output is a calibrated probability, so a number means the same thing on every scene and the confidence colours are measured, not decorative.
3. **Nothing ships unmeasured.** A held-out evaluation with a popularity baseline, per-evidence ablations, a calibration table and a contradiction rate decides weights, thresholds and whether a feature stays.
4. **Structure is learned from counts, not hand-listed.** Cast composition, attribute exclusivity, studio conventions and tag interactions all come from conditional tables; there are no curated tag families, synonym lists or rules.
5. **Correction, not double counting.** Every joint table (performer combinations, performer x studio, sub-studio under network, conditioned co-occurrence) contributes only what it adds beyond its parts, measured against the raw naive-Bayes estimate - and whether something *is* a part of something else is checked against the data (directors turned out to span studios, so they are independent evidence).

## 2. Method

### 2.1 Estimator - shrunk conditionals

For evidence `e` (an existing tag, a performer, a studio, ...) and candidate tag `c`, the model stores `n(e)` = tagged scenes carrying `e` and `count(c,e)` = those also carrying `c`. The conditional is the Beta-posterior mean

```
P^(c | e) = (count(c,e) + m * p0) / (n(e) + m)
```

shrunk toward a parent estimate `p0` with `m` pseudo-scenes. With `n(e) = 2, count = 1` and a 0.06% tag, raw `P = 0.5` becomes `P^ ~ 0.08` at `m = 10`; with `n = 500, count = 250` it stays ~0.49. Sparse evidence is damped, well-supported evidence is not. Each `m` is a scoring-time hyper-parameter (tuned in 2.4), not baked into the tables.

### 2.2 Combination - naive Bayes in log-odds space

```
logit P(c | scene) ~= logit P(c) + sum_e  w_e * D_e(c)
D_e(c) = logit P^(c | e) - logit P(c)
```

`D_e` is the log-odds shift evidence `e` gives tag `c` (its shrunk log-lift). Summing shifts across independent evidence is exactly binary naive Bayes; weights `w_e` dampen the independence assumption for correlated evidence (e.g. several near-synonym tags on the scene). The output `p = sigmoid(logit)` is an over-confident but *monotone and cross-scene comparable* probability - the quantity the confidence tiers are cut on, and the quantity the calibration table in 2.4 measures.

### 2.3 Evidence and its hierarchy

| Evidence | Conditional | Shrinks toward (`p0`) |
|---|---|---|
| tag co-occurrence | `P^(c \| t)` for each existing tag `t` | global prior |
| studio | `P^(c \| s)` | **the parent network's `P^(c \| network)`** when the studio is a small sub-studio (its stored table is complete), else the global prior. Networks are aggregated over their children at build time; studio x tag and performer x studio fall back to the network's tables when the sub-studio has none. 438 sub-studios hold 36% of studio-attributed scenes here (median 3 scenes). Measured neutral on recall even on small sub-studio scenes (36.7% vs 36.8%); kept because it costs nothing and gives those scenes network-based reasons. |
| director | `P^(c \| director)` (free-text scene field, normalised; >= 5 scenes) | global prior: an independent scene attribute. It was first built as a level under the studio (measured against the studio estimate) on the assumption that directors work within one studio; the data says otherwise here - only 49.7% of a director's scenes are at their most common studio and 43 of 79 directors spread across studios (Ricky Greenwood 22, Jim Powers 20) - and on director scenes the independent form scores no worse (68.7% vs 68.4% recall, precision/MRR within noise). `scoring.directorBase = 'studio'` keeps the other form available. ~9% of tagged scenes have a director (growing); weight 0.5. |
| cast composition | `P^(c \| sorted gender codes)` e.g. `F,F`, `F,TF`, `TF,TF` | global prior |
| year | `P^(c \| scene year)` - taxonomy / library drift | global prior |
| performer attributes | `P^(c \| g:F)`, `P^(c \| hair:red)`, `P^(c \| eth:asian)`, `P^(c \| age:22-25)`, `P^(c \| ptag:<id>)` - per performer on the scene | global prior |
| performer (all-time) | `P^(c \| p)` | **the attribute prediction for p** |
| performer @ date | `P^(c \| p, ~Y)` from year bins with kernel `w(y) = 2^(-\|Y-y\|/halfLife)` | **the performer's all-time estimate** |
| performer combinations, order 2..5 | `P^(c \| p1..pk)` | **what the members and every smaller sub-combination already predict** |
| performer x studio | `P^(c \| p, s)` | **what p and s already predict** |
| tag hierarchy | parents of existing tags | fixed log-odds bonus (structural, not statistical) |
| negative: tag co-occurrence, studio | tags an existing tag / the studio strongly *suppresses*, e.g. `Threesome (BBG)` vs `Lesbian` (0.6% vs 10% prior) | global prior; shift capped at `-negCap` |

| cast-conditioned co-occurrence | `P^(c \| t, cast)` for each existing tag `t`, e.g. `Blonde` given `Brown Hair (Female)` in a one-female scene (212 / 6,408) vs given `Brown Hair (Female)` overall | **the plain co-occurrence shift already applied**; capped at `-negCapComp` |
| studio-conditioned co-occurrence | `P^(c \| t, s)` for each existing tag `t` at the scene's studio, e.g. `Twosome (Straight)` given `Threesome (BBG)` at Asshole Fever (0 / 167) although 69% of that studio's scenes are twosomes | **prior + studio shift + tag shift** (the naive-Bayes parts); capped at `-negCapComp` |
| tag-pair co-occurrence | `P^(c \| a, b)` for each pair of existing tags with >= 10 shared scenes, the 24,000 highest-impact pairs kept: the tag-combination interaction, uplift or suppression beyond the two single-tag shifts. Per candidate only the strongest pair correction is applied (pairs sharing a tag re-explain the same interaction; summing them costs ~2 recall points) | **prior + shift(a) + shift(b)**; capped at `-negCapComp` |

The pair support floor and table cap were swept rather than picked (`eval.mjs --set=build.minTagPairN=... --set=build.maxTagPairTables=...`, seed 2, default and >= 8-tag folds). Floors 10-50 at a 6,000 cap are indistinguishable (the impact-ranked cap keeps the same tables); raising the cap helps monotonically (2k: 72.5 / 67.2, 6k: 72.7 / 67.5, 12k: 72.8 / 67.5, 24k: 72.8 / 67.5 with MRR 0.858 -> 0.864), and floor 10 with cap 24k is best (73.0 / 67.7, MRR 0.866 on >= 8 tags). Cost: model 4.25 -> 6.50 MB in the browser's IndexedDB, build 5 -> 7 s. Only ~34k pairs exist at floor 10, so nothing remains above 24k.
| scene text | naive-Bayes text evidence over the title + details: words (lower-cased, stop-words removed) and their bigrams (`build.textNgramOrder = 2`), mined Apriori-style at build time (an order-k gram is only counted where both of its (k-1)-gram halves survived the floor, so order 10 costs about the same as order 2), vocabulary of grams in >= 10 scenes (`minTextDf`), the 24,000 highest-impact tables kept (`maxTextTokens`; here 10.6k words + 13.4k bigrams, 3.2 MB); per candidate the strongest gram shift (`textAgg = max`, `mText = 3`, weight 0.25) | global prior. 64% of tagged scenes have details (median ~600 chars). Swept on the description-only fold (seed 1, `scripts/text-ngrams.mjs`): the n-gram order barely matters (orders 1, 2, 3, 5 and 10 land within 0.1 of each other at a given vocabulary; 222 trigrams and 8 ten-grams survive the floor, all studio boilerplate), the vocabulary does. Text alone: 36.2% recall@15 with the original floor 20 / cap 6k (popularity 35.7%) -> 41.0% (cap 24k) -> 45.7% (floor 10) -> 50.8% (+ bigrams) -> 54.8% (floor 5, uncapped: 61k tables, 7 MB). Combined with the rest of the evidence the gain on already-tagged scenes is small (+0.5 recall on scenes with a description, +0.3 pooled, +0.2 on >= 8-tag scenes: what the words say, the studio, performers and existing tags mostly already say) and large where those are missing - on a cold-start fold (studio + date + description only, every tag hidden) 55.0 -> 60.8% recall@15 on seed 2 (+6.3 on seed 1), and with performers but no tags 59.7 -> 62.3%. Redundancy pruning (`textSubRatio` < 1) and seeding each tag's tables with its own name and aliases (`textAliasSeed`) change nothing. Cost: ~26 MB of description text in the pull, +4 s build, +3.2 MB model. `build.text = false` turns it off and skips the text fetch. |
| tag-triple co-occurrence (built, **off**) | `P^(c \| a, b, c3)` for triples with >= 30 shared scenes, on top of the three singles and the three pair corrections (`build.tagComboMaxOrder = 3` to enable). Measured at zero gain at every weight/shrinkage tried, including on scenes with >= 8 tags (best case identical to no triples), at +0.8 MB and 6x build time: what survives the support floor is already explained by the pairs. Re-test after the library gets denser. | prior + singles + pair corrections |

All conditioned corrections are measured against the **raw** naive-Bayes estimate (unweighted, uncapped shifts). Weights and caps are ranking policy, not probability; a correction computed against the weighted base turns every strong negative into a spurious uplift (found when the tag-pair table first tripled the contradiction rate).

The cast-conditioned table is what makes per-performer attribute tags mutually exclusive *without hand-coding families*: with one female performer, a second hair-colour tag is a several-nat negative correction because the two colours only ever co-occur in two-female scenes; with two females the correction vanishes. Positive corrections carry exceptions in principle (a tag marking an untracked extra performer shows the opposite pattern), but in this library such tags have too little support (~50 scenes) to override; pair-conditioned tables are the next step (section 8).

Negative tables keep the top-K suppressions by *expected impact* `prior(c) * min(|shift|, cap)` among tags whose expected co-occurrence `n * P(c)` is at least `minExpectedNeg` (absence is only informative where presence was expected). Without them a common tag rides into the list on its prior even when a present tag all but rules it out.

The bold rows are *corrections*: their contribution is `logit P^ - logit(parent prediction)`, so a joint table only adds what the joint data says beyond its parts. This removes double counting (a performer's own history is not counted again on top of "she is a redhead"), makes the date kernel *replace* rather than augment the all-time estimate (early-career tags stop firing on late scenes when the later bins lack them), and lets combination tables of any order coexist: a triple is a correction on top of its three pairs, which are corrections on top of the three performers, which are corrections on top of their attributes.

Age at scene = `birthdate` vs scene date, bucketed `18-21, 22-25, 26-29, 30-34, 35-39, 40-49, 50+`, computed identically at build time (per scene) and at scoring time (from the edit form's Date field). Combination members for casts larger than 5 are the 5 performers with the most library history, same rule at build and scoring time.

Population: only scenes with at least one tag (50,660 of 87,606). An untagged scene says nothing about which tags apply.

### 2.4 Measurement

`eval.mjs` holds out a fold of tagged scenes (default 4,000 with >= 2 tags, seeded), rebuilds the model on the remaining scenes, hides a random half of each test scene's tags (>= 1 hidden, >= 1 kept) and scores from the kept tags + performers + studio + date. Metrics over the hidden tags: **recall@15**, hit@15, precision@5, MRR@15, **contradiction@15** (share of top-15 suggestions that a kept tag strongly contradicts in the training fold: co-occurrence below a quarter of the prior where at least 5 co-occurrences were expected - the "obviously wrong suggestion" rate, which recall alone cannot see because such rows sit harmlessly at rank 10-15), plus a **calibration table** (hidden-tag rate per predicted-probability bucket; a lower bound because a suggested tag absent from the scene may simply be untagged). Reported against a popularity baseline and with one-group-at-a-time ablations. `--tune` runs coordinate descent over the weights, the `m`s, the caps and the kernel half-life on one seed; results are reported on a different seed. The objective is `recall@15 - contraPenalty * contradiction@15` (default penalty 1): with recall alone the sweep set the negative-evidence weight and cap on noise-level differences, because recall is flat to them.

### 2.5 Model format, efficiency and where the model is built

Tables store **counts only** (`n` + flat `[tag, count, ...]` top-K lists selected by shrunk shift at build time with a fixed `mSelect`), tag ids are dense indices. Combination tables are bounded per order (`comboCaps`), performer x studio, studio x tag and tag pairs globally by impact. The indexer and the scorer are pure and shared verbatim between Node (build, eval, check, server) and the browser.

**The installed plugin builds its own model in the browser.** Rationale (user requirement: self-contained, no separate machine): a stock Stash host runs plugins only via `exec` (Python by convention, no Node) or an embedded JS runtime with `gql`/`log`/`util` and no filesystem, so nothing server-side can produce or persist a model without a second implementation. The browser can: the plugin pulls the library through same-origin `/graphql` (~88 read-only page queries, 20-30 s) in a Web Worker (created from a `blob:` URL of its own script, which is what Stash's CSP allows), builds with the same `indexer.mjs`, and stores the model in IndexedDB (~4 MB). It rebuilds when older than the `rebuildCadenceHours` plugin setting (default 24) and the fingerprint changed (checked at most hourly), or on the rebuild control (panel header, Settings > Plugins card). Cost: each browser builds its own copy; a private window rebuilds every load. Stash v0.31 has no scheduler of its own, so the cadence is evaluated by the plugin while Stash is open. The dev build (`build/index.mjs`) keeps a local `data/model.json` only for the eval and checks; `check.mjs` asserts the bundle's inlined indexer reproduces it exactly.

## 3. Requirements

- **R1** Shrunk conditionals everywhere; no raw lift is stored or shown. Reason strings show the odds multiplier `x k` of the evidence's shrunk shift.
- **R2** One scoring scale (log-odds), one output (`p`), confidence tiers cut on `p` (`confidence.high` / `.medium`).
- **R3** Evidence set of 2.3, with the hierarchical corrections; performer combinations up to order 5; birthdate as age-at-scene.
- **R4** Held-out evaluation with baseline, ablations, calibration and tuning; the adopted `scoring` block is the tuned one and the README reports the numbers on an unseen seed.
- **R5** Read-only by construction: the GraphQL client refuses any operation that is not a query; `check.mjs` statically asserts no mutation operation exists in the sources; the panel's single request is `findScene`; staging only manipulates the unsaved form.
- **R6** Editor UI: panel directly under the Tags field of the in-page Edit tab (fixed top-right fallback only if the field cannot be found for several seconds), click-to-stage into the unsaved form, confidence tiers, per-row reasons for and against, hide/toggle control; suggestions follow the form (tags, performers, studio, director, date) with the ranking held while the pointer is in the panel.
- **R7** Scoring < 5 ms per scene; bundle is code only (<= 512 KB); the browser build completes in well under a minute on an 88k-scene library.
- **R8** Self-contained install: nothing to run or install on the Stash host or elsewhere; rebuild button and cadence setting inside Stash's Settings.

## 4. Non-goals (this iteration)

- No generative AI; no LLM tag generation.
- No mutations, scrape triggers or background tasks in Stash.
- No learned (fitted) model: weights come from coordinate descent on a held-out fold, not gradient training. A logistic re-ranker over the same shift features is the natural next step if the naive-Bayes weights plateau.
- No image / cover signals.
- No negative evidence for performers / attributes / combinations (only tag co-occurrence and studio carry suppression tables). Elsewhere missing = independence.

## 5. Configuration reference

`build`: `requireTags`, `minCount` (2), `mSelect` (10), `perfMinScenes` (1), `perfYearMinScenes` (2), `comboMaxOrder` (5), `comboMinScenes` (3), `comboCaps` (`{2: 8000, 3: 3000, 4: 1000, 5: 500}`), `perfStudioMinScenes` (3), `maxPerfStudios` (10000), `topK` per table; text: `text` (on), `textNgramOrder` (2), `minTextDf` (10), `maxTextTokens` (24000), `textSubRatio` (1 = keep grams that co-occur with a shorter one), `textAliasSeed` (0).

`scoring`: `mTag, mPerf, mYear, mStudio, mAttr, mComp, mYearBase, mCombo, mPerfStudio` (pseudo-scene counts), `attrAgg` (`sum` | `mean` | `max`), `negCap`, `halfLifeYears`, `maxLookbackYears`, `hierarchyBonus`, `mText`, `textAgg` (`max` | `top3` | `sum`), `rankBy` (`posterior` | `evidence`), `topN`, `weights.{tag, tagNeg, performer, attr, studio, studioNeg, comp, year, combo, perfStudio, hierarchy, text}`, `calibration.{a, b}` (Platt, fitted by `eval.mjs`), `confidence.{high, medium}`. `build` additionally: `minExpectedNeg`, `negCapSelect`, `topK.coocNeg`, `topK.studioNeg`.

`eval`: `seed`, `test`, `holdout`.

## 6. Acceptance criteria

1. `node build/index.mjs` pulls (queries only), caches, builds and emits the bundle; `--no-pull` rebuilds offline.
2. `node eval.mjs --ablate` reports recall@15 well above the popularity baseline; every kept evidence group has a non-negative ablation delta or is zero-weighted.
3. `node check.mjs` passes: static read-only guard, live counts, known associations (co-occurrence, composition, attribute), no leakage of existing tags, determinism, speed, bundle VM smoke test, eval beats baseline.
4. Live browser: the panel renders under the Tags field of the Edit tab with tier colours and per-row `p`.

## 7. Results

Unseen fold (seed 2, 4,000 scenes with >= 2 tags, half of tags hidden, 3.4.0 with text evidence): **recall@15 73.6%** (popularity baseline 35.5%, untuned defaults 65.7%, without text 72.8%), hit@15 96.2%, prec@5 46.1%, MRR 0.819, **contradiction@15 5.2%** (baseline 33.9%). By kept tags: 1 -> 86.8%, 2-3 -> 76.5%, 4-6 -> 71.7%, 7+ -> 64.2% (more hidden tags compete for 15 slots; precision rises with context). Tuned on `recall@15 - contradiction@15`: negative tag 2.0, negative studio 1.5, tag pair 1.0, performer 1.0, studio 1.0, performer x studio 1.0, hierarchy 1.0, tag 0.5, combo 0.5, cast-conditioned 0.5, studio-conditioned 0.5, director 0.5, text 0.25, attributes 0.25, composition 0.25, year 0; `negCap = 8`, `negCapComp = 10`, `mTag = mTagComp = mStudioTag = mTagPair = 3`, half-life 2 years; display floor `minP = 0.08`. Tag pairs: neutral on the full fold at first sight (+0.6), +0.9 recall / +1.2 prec@5 / +0.010 MRR on scenes with >= 8 tags - value grows with tagging density. Calibrated `p` tracks the hidden-tag hit rate within a few points across all buckets (see README). What the eval taught us, in order of size: ranking by posterior (prior included) is worth +17 points over evidence-only ranking; studio is the dominant single group (-9 points without); summing a performer's attribute shifts over-counts (aggregating them fixed a 5-point loss); year bins must be selected by count, not by shift, or the date kernel hurts; scoring-time shrinkage matters much less than build-time selection (the tuner drove most `m`s down). Full tables in README and `data/eval.json`.

## 8. Future work

- **Support-hungry tables grow with tagging density.** Tag pairs (30 shared scenes to exist; +0.9 recall / +1.2 prec@5 on >= 8-tag scenes today), tag triples (built and off: zero gain today), performer combinations (3 shared scenes) and the exception patterns (an "untracked extra performer" tag re-admitting a second hair colour: currently under the pair floor at 116 scenes) are the first to benefit as the library gets better tagged; re-run `eval.mjs --ablate` after a tagging push or an import to see them earn weight. The StashDB import below is the fastest way to feed them.
- **Tag descriptions from an external database (user note).** The local catalogue has descriptions for 1 of 1,538 tags and aliases for 274; a source that supplies descriptions would give the text evidence a per-tag vocabulary to seed from (`textAliasSeed` already does this with names and aliases, to no effect - there is too little of them), which is the missing piece for rare tags. Re-run `scripts/text-ngrams.mjs --onlyDetails` and the cold-start fold (`--strip=tags,performers`) once that exists. Bigrams are in; orders above 2 measured nothing on this library.
- **Sentence-embedding kNN as text evidence (explored 2026-09-21, not adopted).** `scripts/embed-knn/`: descriptions embedded with small BERT-class sentence encoders via transformers.js (all-MiniLM-L6-v2, bge-small-en-v1.5, gte-small; ONNX, q8), then per test scene the 20-50 nearest training descriptions by cosine (softmax-weighted, tau 0.05) give `P^(c | reads like this)` shrunk toward the prior; the shift is added to the plugin's log-odds like any other group. Description-only fold, seed 1 (seed 2 in brackets): kNN alone 61-63% recall@15 vs 51% for n-gram text alone and 36% popularity, so embeddings are the stronger standalone text signal; stacked on the full plugin they add +1.5 (+1.6) without n-grams and +1.2 (+1.2) on top of the shipped n-grams (69.3 -> 70.5); on the cold-start fold +0.9 (+1.2) alone and +0.7 (+1.5) on top of n-grams, well under the n-grams' own +4.5 there (description neighbours are mostly same-studio scenes, so against the prior the kNN largely re-states studio evidence; measuring it against the studio rate instead was worse). Models are interchangeable (gte-small 70.8, bge-small 70.6, MiniLM 70.5; alone 62.8 / 63.0 / 61.4). Cost of shipping it: Stash's CSP (`connect-src 'self'`) means the model and ONNX runtime would have to live in the plugin folder (~25 MB model + ~15 MB runtime), and embedding 44k descriptions in the browser measured 3.9 docs/s on WASM (single-threaded: Stash sends no COOP/COEP headers) and 5.4 docs/s on an integrated GPU via WebGPU, i.e. hours for a first build versus 30 s today, plus ~17-68 MB of vectors in IndexedDB and a 45k-vector kNN per keystroke. Verdict: +1.2 recall does not buy that; revisit as an opt-in for WebGPU machines, or if a host-side embedding step ever becomes acceptable. The only public "domain" embedders found are tiny fine-tunes (NSFW-GIST-small: 1,244 pairs on a BERT-small; nsfw-bge-m3: 170 pairs on a 568M model) - the honest domain option is a contrastive fine-tune on the user's own library (scenes sharing tags as positives), which would sharpen kNN-alone but is bounded by the same overlap with the structured evidence when combined.
- **Performer names in descriptions.** Some surviving text grams are performer first names ("tina" x1.4 on a Tina Hot scene): a proxy for performer evidence the model already has. Net effect is inside the measured gain, but masking cast names out of the text at build and scoring time would make the text tables purely about content; measure before adopting.
- **Text vocabulary vs model size.** Text alone keeps improving with vocabulary (54.8% at floor 5 / uncapped vs 50.8% at the shipped floor 10 / cap 24k) but the combined gain flattens and the tables double the model; if IndexedDB size stops mattering, sweep `minTextDf` and `maxTextTokens` again.
- **StashDB import (user request).** Pull scenes from StashDB for the studios/performers present locally, match tags and studios to local ones as closely as possible (name / alias), match performers strictly by `stash_id`, and add the rows to `raw.json` with a source flag. The count-table model needs no change; the eval should report local-only vs local+remote.
- **Tagger-view suggestions (user idea, undecided).** Show suggestions in the tagger for scrape results, treating green (matched) entries as accepted. Risk: it may encourage accepting wrong tags; if built, show-only, never pre-accept.
- Learned re-ranker (logistic regression over the per-evidence shifts) if coordinate-descent weights plateau.
- Negative evidence with a bounded penalty, once tables store enough of each performer's/studio's distribution to make "absent" meaningful.
- Performer-conditioned co-occurrence (`P^(c | t, p)`), the remaining member of the family (cast, studio, performer); bounded like performer x studio.
- Tag-pair-conditioned tables (`P^(c | t1, t2, cast)`) as corrections on top of the single-tag and cast-conditioned shifts, the same way performer combinations work. This is what would let an "untracked extra performer" tag re-admit a second hair colour in a one-female scene; the cast-conditioned single-tag table sees the signal but at ~50 scenes it cannot outweigh the exclusion.
- Rejected on the way here (user review): a hand-coded "attribute family" exclusion (hair / ethnicity value lists, synonym folding). The cast-conditioned co-occurrence learns the same constraint from counts and generalises to families nobody listed. Attribute value normalisation (splitting "brown/blond", folding "blond"/"blonde") would still help the attribute *evidence* tables and is worth doing as plain data cleaning.
