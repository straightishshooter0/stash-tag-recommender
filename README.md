# Stash Tag Recommender

A [Stash](https://github.com/stashapp/stash) plugin that suggests tags while you edit a scene, from association statistics mined **read-only** from your own library. No generative AI: the model is naive Bayes over shrunk conditional frequencies. **Self-contained:** the plugin pulls the library through Stash's own `/graphql` endpoint and builds its model in your browser (in a Web Worker, ~20-30 s for 88k scenes), keeps it in IndexedDB, and rebuilds on a cadence. Nothing runs on the Stash host, nothing is written to it, no other machine is involved. Install = copy the folder.

## How it works

Open a scene, click **Edit**: a panel appears directly under the Tags field with ranked suggestions, each with a probability and a one-line "why". The first time a browser opens the editor it builds the model (progress shown in the panel); afterwards the model loads from IndexedDB instantly. It rebuilds when it is older than the cadence in Settings > Plugins > tag-recommender (default 24 h) **and** the library fingerprint changed (4 small queries, checked at most hourly), or when you click the rebuild control - the ↻ in the panel header or "Rebuild tag model now" on the plugin's card in Settings > Plugins. Chips are tinted by confidence (green >= 50%, amber >= 20%, grey below). Clicking a chip stages the tag into the Tags selector exactly as typing it and picking it from the dropdown would; nothing is saved until you click Save. Suggestions follow the form as you edit it (tags added or removed, performers, studio, date), but the ranking is held while your pointer is in the panel so accepting several in a row does not reshuffle the list; it refreshes when you move away. A floating tag button re-shows the panel or opens the Edit tab.

Scoring, in one line: `logit P(tag | scene) = logit P(tag) + sum over evidence of w * (logit P^(tag | evidence) - logit P(tag))`, where every conditional `P^` is a count ratio shrunk toward its parent estimate with `m` pseudo-scenes. Evidence: existing tags (co-occurrence), studio (a small sub-studio shrinks toward its parent network), director (an independent scene attribute - directors here span studios), cast composition (gender mix), scene year, each performer's attributes (gender, hair, ethnicity, age at the scene date, performer tags), each performer's own history (date-weighted, as a correction on top of their attributes), performer combinations of order 2-5 and performer x studio (as corrections on top of their parts), tag parents, *negative* evidence (the tags an existing tag or the studio strongly suppresses, capped), and *conditioned* co-occurrence: how an existing tag's co-occurrence with a candidate changes given the gender mix of the cast (keeps a second hair-colour tag off a one-female scene without hand-coded tag families), given the studio (a studio whose usual tag is never applied on scenes carrying some other tag), or given a second existing tag (tag-pair interactions, uplift or suppression beyond the two single-tag shifts). Each suggestion's "why" lists its strongest evidence for and, when present, the strongest evidence against. Full method and rationale: [PRD.md](PRD.md).

## Layout

```
src/pull.mjs       library pull (queries only) + fingerprint; shared by Node and the browser worker
src/indexer.mjs    raw pull -> count tables (pure; the browser builds with this exact code, the eval too)
src/recommend.mjs  scoring core, shared verbatim by Node and the browser
src/worker.js      Web Worker branch of the bundle: pull + build off the main thread
src/store.js       IndexedDB key-value store for the built model (per browser)
src/ui.js          scene-editor panel, model lifecycle (load / rebuild / cadence), settings-page button
src/graphql.mjs    Node-side read-only client (refuses non-query operations)
build/index.mjs    dev build: pull (cached) -> data/raw.json -> data/model.json (for eval/check) -> dist/recommender.js (code only, ~100 KB)
eval.mjs           held-out evaluation, ablations, calibration, tuning (offline, from data/raw.json)
check.mjs          sanity suite (static read-only guard, live counts, associations, speed, bundle == eval indexer)
server.mjs         companion API + page for manual verification (port 8791)
scripts/           one-off experiments; not part of the plugin and not referenced by it
plugins/tag-recommender/  Stash plugin package (manifest, CSS, bundle)
build_site.sh      script to build plugin index for Stash plugin manager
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

Library: 87,610 scenes (50,661 tagged), 1,537 tags, 10,440 performers, 1,649 studios. Held-out fold of 4,000 scenes with >= 2 tags (`--minTags` restricts to richer scenes), half of each scene's tags hidden (>= 1 hidden, >= 1 kept), model rebuilt on the rest. Tuned by coordinate descent on seed 1, reported on unseen seed 2.

| | recall@15 | hit@15 | prec@5 | MRR@15 | contradiction@15 |
|---|---|---|---|---|---|
| popularity baseline | 35.3% | 75.5% | 16.8% | 0.412 | 34.3% |
| **tuned model** | **73.0%** | **96.1%** | **46.7%** | **0.818** | **4.9%** |
| untuned defaults (before the sweep, no negative / conditioned evidence) | 65.7% | 95.2% | 37.7% | 0.746 | - |
| rank by evidence only (no prior) | 59.0% | 91.5% | 37.2% | 0.728 | 4.7% |

contradiction@15 = share of top-15 suggestions that a tag already on the scene strongly contradicts (co-occurrence under a quarter of the prior, >= 5 expected). It is the "obviously wrong row" rate; recall cannot see it because such rows sit at ranks 10-15, so the sweep optimises `recall@15 - contradiction@15`. That trade costs ~1.3 recall points against a recall-only sweep and buys the negative-evidence settings that remove them.

Population-specific folds (`--minTags`, `--studioMaxN`, `--subStudioOnly`, `--onlyDirector`) exist because some evidence only touches part of the library: scenes from small studios (<= 20 scenes) score 38.9% recall@15 (popularity 24.8%) and the studio hierarchy does not move them (38.8% without); scenes with a director score 68.7% with director evidence vs 68.3% without (as independent evidence; measuring it against the studio instead was no better, and directors here span studios). Both stay in as structure that costs nothing; neither is claimed as a gain.

By how many tags the scorer could see (kept tags): 1 kept -> recall@15 86.8% (755 scenes, 1.5 hidden each), 2-3 -> 76.5%, 4-6 -> 71.7%, 7+ -> 64.2% (1,162 scenes, 10.2 hidden each - recall falls because more tags compete for 15 slots; precision rises: on scenes with >= 8 tags prec@5 is 58.6% and hit@15 99.4%).

Ablations on seed 2 (recall@15 / contradiction@15 without the group; full model 71.6 / 4.7 at the strict 10% floor used for this run): studio 64.6 / 4.7, cast-conditioned co-occurrence 70.3 / 5.2, tag co-occurrence 70.3 / 5.7, performer history 70.2 / 4.5, studio-conditioned co-occurrence 70.8 / 4.8, date kernel off 70.8 / 4.6, tag pairs 71.0 / 4.8, performer x studio 71.3 / 4.6, negative tag evidence 71.8 / **9.6**; attributes, composition, combos and hierarchy within 0.2 points, year tuned to 0 (combos are rare in this library - 744 pairs, 79 triples, 23 quads, 4 quintuples with >= 3 shared scenes). Tag pairs earn more on richer scenes: on scenes with >= 8 tags they add +0.9 recall@15, +1.2 prec@5 and +0.010 MRR - the most support-hungry table, and the first to gain from denser tagging. Their support floor (10 shared scenes) and table cap (24,000) come from a sweep, not a guess: floors 10-50 are indistinguishable under the cap, and the cap helps monotonically up to the point where no more pairs exist (details in PRD section 2.3). Scene text (title + details, naive-Bayes over words and bigrams, `build.text`) is on since 3.4.0: on seed 2 it adds +0.8 recall@15 pooled (72.8 -> 73.6) and +0.7 on scenes with a description (68.8 -> 69.5), concentrated where tags are few (1 kept tag: 71.9 -> 74.7; 7+ kept: unchanged), and +5.8 on a cold-start fold with every tag hidden (55.0 -> 60.8, studio + date + description only). The order of the n-grams hardly matters (1 through 10 measure alike; the survivors above bigrams are boilerplate) but the vocabulary does: text alone climbs from 36% to 55% recall@15 as the floor drops and the cap rises, and the shipped floor 10 / cap 24,000 (3.2 MB) is the size/gain knee (sweep in PRD section 2, `scripts/text-ngrams.mjs`). Tag triples are implemented (`build.tagComboMaxOrder = 3`) but off: at every weight and shrinkage tried they measured identical to or slightly below no triples, even on >= 8-tag scenes, for +0.8 MB and 6x build time; re-test after the library gets denser. The conditioned and negative tables earn their place on specific cases: with "Threesome (BBG)" on a scene, "Lesbian" (0.6% co-occurrence vs 10% prior) drops out; with one female performer and "Brown Hair (Female)", the other hair-colour tags drop out (they only co-occur in two-female scenes) and return with a second female; at a studio that shoots twosomes but never tags one on its "Threesome (BBG)" scenes (0 of 167), "Twosome (Straight)" drops out although both the studio and the prior favour it.

Calibration (Platt-scaled `p` vs hidden-tag hit rate, seed 2, fitted on all rows before the display floor): `p` 0.05-0.10 -> 3.4%, 0.10-0.20 -> 14.0%, 0.20-0.35 -> 33%, 0.35-0.50 -> 48%, 0.50-0.70 -> 59%, 0.70-0.85 -> 70%, 0.85-1.00 -> 83%. The hit rate is a lower bound (a suggestion absent from the scene may just be untagged), so the displayed percentage is conservative. Tiers: green >= 40%, amber >= 15%. Rows under `p` = 8% are not shown (`scoring.minP`; at least `minRows` = 5 are always kept): floor 0 -> 73.6% recall / 6.0% contradictions, 0.08 -> 73.0 / 4.9, 0.10 -> 71.6 / 4.7, so 0.08 is where the soft-but-not-impossible rows (a second hair colour that 2% of one-female scenes really do carry) drop out at little cost.

Bundle ~100 KB (code only; the model lives in the browser's IndexedDB, ~10 MB with text), scoring ~1 ms per scene. `check.mjs`: 19/19. Live: panel verified under the Tags field of the Edit tab on scene 86265, click-to-stage verified through the installed plugin.

## Install

### Option 1: Manual Installation

1. Download the latest release or clone this repo
2. Copy the `plugins/tag-recommender/` folder into your Stash config directory's `plugins/` folder:
   - **Windows:** `%USERPROFILE%\.stash\plugins\tag-recommender\`
   - **Linux/macOS:** `~/.stash/plugins/tag-recommender/`
3. The folder should contain:
   - `tag-recommender.yml`
   - `style.css`
   - `dist/recommender.js`
4. Settings > Plugins > Reload plugins
5. Open a scene, click Edit. The first time, the panel shows "Building tag model..." for ~20-30 s (88k scenes; it scales with library size), then suggestions appear. Every browser you use builds its own copy once.

### Option 2: Plugin Manager (once GitHub Pages is enabled)

Once this repo is made public and GitHub Pages is enabled:

1. Settings > Plugins > Add Source
2. URL: `https://straightishshooter0.github.io/stash-tag-recommender/main/index.yml`
3. Find "tag-recommender" in Available Plugins and click Install

Requirements on the Stash host: none. Traffic from the plugin: read-only queries (the pull, the fingerprint, one `findScene` per scene at most every 2.5 s while the editor is open) and no mutations. Staging a tag only manipulates the unsaved form.

## Configuration

See [PRD.md](PRD.md) section 5. After changing `build.*` run `node build/index.mjs --no-pull`; after changing `scoring.*` the same command refreshes the inlined browser config (no pull needed).
