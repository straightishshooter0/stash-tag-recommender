# Stash Tag Recommender (Iteration 3)

A [Stash](https://github.com/stashapp/stash) plugin that suggests tags while you edit a scene, from association statistics mined **read-only** from your own library. No generative AI: the model is naive Bayes over shrunk conditional frequencies, precomputed once and scored in the browser.

## How it works

Open a scene, click **Edit**: a panel appears directly under the Tags field with ranked suggestions, each with a probability and a one-line "why". Chips are tinted by confidence (green >= 50%, amber >= 20%, grey below). Clicking a chip stages the tag into the Tags selector exactly as typing it and picking it from the dropdown would; nothing is saved until you click Save. Suggestions follow the form as you edit it (tags added or removed, performers, studio, date), but the ranking is held while your pointer is in the panel so accepting several in a row does not reshuffle the list; it refreshes when you move away. A floating tag button re-shows the panel or opens the Edit tab.

Scoring, in one line: `logit P(tag | scene) = logit P(tag) + sum over evidence of w * (logit P^(tag | evidence) - logit P(tag))`, where every conditional `P^` is a count ratio shrunk toward its parent estimate with `m` pseudo-scenes. Evidence: existing tags (co-occurrence), studio, cast composition (gender mix), scene year, each performer's attributes (gender, hair, ethnicity, age at the scene date, performer tags), each performer's own history (date-weighted, as a correction on top of their attributes), performer combinations of order 2-5 and performer x studio (as corrections on top of their parts), tag parents, *negative* evidence (the tags an existing tag or the studio strongly suppresses, capped), and *conditioned* co-occurrence: how an existing tag's co-occurrence with a candidate changes given the gender mix of the cast (keeps a second hair-colour tag off a one-female scene without hand-coded tag families) or given the studio (a studio that shoots twosomes but never tags one on its threesome scenes). Each suggestion's "why" lists its strongest evidence for and, when present, the strongest evidence against. Full method and rationale: [PRD.md](PRD.md).

## Layout

```
src/graphql.mjs    read-only GraphQL client (refuses non-query operations), paginated fetchers
src/indexer.mjs    raw pull -> count tables (pure; eval rebuilds it on a training fold)
src/recommend.mjs  scoring core, shared verbatim by Node and the browser bundle
src/ui.js          scene-editor panel (inlined into the bundle)
build/index.mjs    pull (cached by fingerprint) -> data/raw.json -> data/model.json -> dist/recommender.js
eval.mjs           held-out evaluation, ablations, calibration, tuning (offline, from data/raw.json)
check.mjs          sanity suite (static read-only guard, live counts, associations, speed, bundle smoke test)
server.mjs         companion API + page for manual verification (port 8791)
tag-recommender.yml         Stash plugin manifest (UI injection only)
```

## Build, evaluate, check

Node 18+, no dependencies.

```bash
node build/index.mjs            # pull (queries only) if the DB changed, build model + bundle
node build/index.mjs --no-pull  # rebuild from the cached pull (after changing config)
node eval.mjs --ablate          # held-out metrics vs popularity baseline + ablations
node eval.mjs --tune --seed=1   # coordinate descent -> data/tuned.json (copy into config "scoring")
node eval.mjs --seed=2          # report on an unseen fold
node check.mjs                  # sanity suite
node server.mjs                 # http://localhost:8791 manual lookups
```

## Results

Library: 87,606 scenes (50,660 tagged), 1,542 tags, 10,440 performers, 1,649 studios. Held-out fold of 4,000 tagged scenes, half of each scene's tags hidden, model rebuilt on the rest. Tuned by coordinate descent on seed 1, reported on unseen seed 2.

| | recall@15 | hit@15 | prec@5 | MRR@15 | contradiction@15 |
|---|---|---|---|---|---|
| popularity baseline | 35.3% | 75.5% | 16.8% | 0.412 | 34.3% |
| **tuned model** | **73.3%** | **95.9%** | **47.3%** | **0.830** | **5.1%** |
| untuned defaults (no negative / conditioned evidence) | 65.7% | 95.2% | 37.7% | 0.746 | - |
| rank by evidence only (no prior) | 59.0% | 91.5% | 37.2% | 0.728 | 4.7% |

contradiction@15 = share of top-15 suggestions that a tag already on the scene strongly contradicts (co-occurrence under a quarter of the prior, >= 5 expected). It is the "obviously wrong row" rate; recall cannot see it because such rows sit at ranks 10-15, so the sweep optimises `recall@15 - contradiction@15`. That trade costs ~1.3 recall points against a recall-only sweep and buys the negative-evidence settings that remove them.

Ablations on seed 2 (recall@15 / contradiction@15 without the group): studio 67.7 / 7.5, cast-conditioned co-occurrence 72.8 / 6.7, performer history 73.0 / 6.3, studio-conditioned co-occurrence 73.2 / 6.2, tag co-occurrence 73.4 / 7.9, date kernel off 73.5 / 6.2, performer x studio 73.6 / 6.2, negative studio evidence 73.7 / 6.1, negative tag evidence 74.3 / **9.7**; attributes, composition, year, combos and hierarchy within 0.2 points (combos are rare in this library - 744 pairs, 79 triples, 23 quads, 4 quintuples with >= 3 shared scenes). The conditioned and negative tables earn their place on specific cases: with "Threesome (BBG)" on a scene, "Lesbian" (0.6% co-occurrence vs 10% prior) drops out; with one female performer and "Brown Hair (Female)", the other hair-colour tags drop out (they only co-occur in two-female scenes) and return with a second female; at a studio that shoots twosomes but never tags one on its BBG scenes (Asshole Fever, 0 / 167), "Twosome (Straight)" drops out although both the studio and the prior favour it.

Calibration (Platt-scaled `p` vs hidden-tag hit rate, seed 2): `p` 0.05-0.10 -> 2%, 0.10-0.20 -> 14%, 0.20-0.35 -> 33%, 0.35-0.50 -> 49%, 0.50-0.70 -> 60%, 0.70-0.85 -> 70%, 0.85-1.00 -> 83%. The hit rate is a lower bound (a suggestion absent from the scene may just be untagged), so the displayed percentage is conservative. Tiers: green >= 40%, amber >= 15%. Rows under `p` = 10% are not shown (`scoring.minP`; at least `minRows` = 5 are always kept): that tail is ~21% of rows at a ~2% hit rate, and it is where soft-but-not-impossible contradictions such as a second hair colour that 2% of one-female scenes really do carry would otherwise appear.

Bundle 3.11 MB, scoring 0.3 ms per scene. `check.mjs`: 19/19. Live: panel verified under the Tags field of the Edit tab on scene 86265, click-to-stage verified through the installed plugin.

## Install (you do this; nothing here touches your running instance)

1. `node build/index.mjs`
2. Copy this directory into your Stash config directory's `plugins/` folder (it must contain `tag-recommender.yml`, `style.css`, `dist/recommender.js`).
3. Restart Stash, open a scene, click Edit.

The plugin issues one `findScene` query per scene (at most every 2.5 s while the editor is open) and no mutations. Staging a tag only manipulates the unsaved form.

## Configuration

See [PRD.md](PRD.md) section 5. After changing `build.*` run `node build/index.mjs --no-pull`; after changing `scoring.*` the same command refreshes the inlined browser config (no pull needed).
