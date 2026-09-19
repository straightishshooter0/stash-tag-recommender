# Stash Tag Recommender (Iteration 3)

A [Stash](https://github.com/stashapp/stash) plugin that suggests tags while you edit a scene, from association statistics mined **read-only** from your own library. No generative AI: the model is naive Bayes over shrunk conditional frequencies, precomputed once and scored in the browser.

## How it works

Open a scene, click **Edit**: a panel appears directly under the Tags field with ranked suggestions, each with a probability and a one-line "why". Chips are tinted by confidence (green >= 50%, amber >= 20%, grey below). Clicking a chip stages the tag into the Tags selector exactly as typing it and picking it from the dropdown would; nothing is saved until you click Save. A floating tag button re-shows the panel or opens the Edit tab.

Scoring, in one line: `logit P(tag | scene) = logit P(tag) + sum over evidence of w * (logit P^(tag | evidence) - logit P(tag))`, where every conditional `P^` is a count ratio shrunk toward its parent estimate with `m` pseudo-scenes. Evidence: existing tags (co-occurrence), studio, cast composition (gender mix), scene year, each performer's attributes (gender, hair, ethnicity, age at the scene date, performer tags), each performer's own history (date-weighted, as a correction on top of their attributes), performer combinations of order 2-5 and performer x studio (as corrections on top of their parts), tag parents, and *negative* evidence: the tags an existing tag or the studio strongly suppresses (capped, so no single table can veto). Full method and rationale: [PRD.md](PRD.md).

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
plugin.yml         Stash plugin manifest (UI injection only)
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

| | recall@15 | hit@15 | prec@5 | MRR@15 |
|---|---|---|---|---|
| popularity baseline | 35.5% | 75.3% | 16.3% | 0.401 |
| **tuned model** | **73.3%** | **96.1%** | **44.7%** | **0.811** |
| untuned defaults (no negative evidence) | 65.7% | 95.2% | 37.7% | 0.746 |
| rank by evidence only (no prior) | 52.9% | 88.1% | 28.2% | 0.626 |

Ablations on seed 2 (recall@15 without the group): studio 64.5%, tag co-occurrence 71.3%, performer history 72.2%, negative tag evidence 72.8%, date kernel off 72.8%, negative studio evidence 73.0%, attributes 73.0%, performer x studio 73.1%; composition, year, combos and hierarchy within 0.1 points (kept at low weight; combos are rare in this library - 744 pairs, 79 triples, 23 quads, 4 quintuples with >= 3 shared scenes). Negative evidence matters less in aggregate than in specific cases: with "Threesome (BBG)" on a scene, "Lesbian" (0.6% co-occurrence vs 10% prior) now drops out of the list instead of riding in on its prior.

Calibration (Platt-scaled `p` vs hidden-tag hit rate, seed 2): `p` 0.10-0.20 -> 14%, 0.20-0.35 -> 32%, 0.35-0.50 -> 47%, 0.50-0.70 -> 61%, 0.70-0.85 -> 69%, 0.85-1.00 -> 78%. The hit rate is a lower bound (a suggestion absent from the scene may just be untagged), so the displayed percentage is conservative. Tiers: green >= 40%, amber >= 15%.

Bundle 2.52 MB, scoring 0.23 ms per scene. `check.mjs`: 16/16. Live: panel verified under the Tags field of the Edit tab on scene 86265.

## Install (you do this; nothing here touches your running instance)

1. `node build/index.mjs`
2. Copy this directory into your Stash config directory's `plugins/` folder (it must contain `plugin.yml`, `style.css`, `dist/recommender.js`).
3. Restart Stash, open a scene, click Edit.

The plugin issues one `findScene` query per scene (at most every 2.5 s while the editor is open) and no mutations. Staging a tag only manipulates the unsaved form.

## Configuration

See [PRD.md](PRD.md) section 5. After changing `build.*` run `node build/index.mjs --no-pull`; after changing `scoring.*` the same command refreshes the inlined browser config (no pull needed).
