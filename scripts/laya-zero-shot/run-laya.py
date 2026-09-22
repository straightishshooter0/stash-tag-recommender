"""Ask Laya one boolean question per (scene, tag): does this description
indicate the tag? Writes {caseId: {tagId: P(true)}}.

  python run-laya.py laya-cases-seed1.json out.json --mode rerank --topk 100 [--n 1000] [--chunk 96]
  python run-laya.py laya-cases-seed1.json out.json --mode all [--n 200]
"""
import argparse, json, sys, time
import torch
from laya import Router

ap = argparse.ArgumentParser()
ap.add_argument("cases"); ap.add_argument("out")
ap.add_argument("--mode", default="rerank", choices=["rerank", "all"])
ap.add_argument("--topk", type=int, default=100)
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--chunk", type=int, default=96)
ap.add_argument("--maxchars", type=int, default=1500)
ap.add_argument("--candidates", default="withText", choices=["withText", "noText"])
ap.add_argument("--prompt", default="indicate", choices=["indicate", "explicit"])
args = ap.parse_args()

data = json.load(open(args.cases, encoding="utf-8"))
tags = {t["id"]: t for t in data["tags"]}
cases = data["cases"][: args.n] if args.n else data["cases"]
print(f"{len(cases)} cases, {len(tags)} tags, mode={args.mode}, cuda={torch.cuda.is_available()}", flush=True)

router = Router(device="cuda" if torch.cuda.is_available() else "cpu", default="english", preload=False)

def question(t):
    name = t["name"]
    al = [a for a in t.get("aliases", []) if a and a.lower() != name.lower()][:4]
    also = f" (also called: {', '.join(al)})" if al else ""
    if args.prompt == "explicit":
        return {"type": "noul", "instructions": f"Does the text itself explicitly state or describe \"{name}\"{also}? Answer no if the text does not mention it."}
    return {"type": "noul", "instructions": f"Does this adult video scene description indicate the tag \"{name}\"{also}?"}

out = {}
t0 = time.time(); nq = 0
for i, cs in enumerate(cases):
    state = (cs["details"] or "")[: args.maxchars]
    if args.mode == "rerank":
        tids = [tid for tid, _ in cs[args.candidates][: args.topk]]
    else:
        tids = [tid for tid in tags if tid not in set(cs["kept"])]
    probs = {}
    for j in range(0, len(tids), args.chunk):
        chunk = tids[j : j + args.chunk]
        qs = {tid: question(tags[tid]) for tid in chunk}
        res = router.predict(state, qs, model="english")
        for tid in chunk:
            probs[tid] = res["answers"][tid]["noul"]
        nq += len(chunk)
    out[cs["id"]] = probs
    if i % 25 == 0:
        el = time.time() - t0
        print(f"  {i}/{len(cases)}  {nq} questions  {el:.0f}s  {nq / max(el, 1e-9):.0f} q/s", flush=True)
json.dump(out, open(args.out, "w"))
print(f"done: {nq} questions in {time.time() - t0:.0f}s -> {args.out}", flush=True)
