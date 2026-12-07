"""Follow-up 15b (Paper 1) - candidate texts, features and frozen policy choices.

Candidates (the four best-balance candidates, original order):
  noop@1.0, llmlingua2@0.7, llmlingua2@0.5, llmlingua2@0.3
  - stability sample: the stored Exp 11 exam compressions, reused unchanged
  - fresh set: LLMLingua-2 (same model and call as Exp 11) at the same rates

Features (fresh set) use the Exp 11 definitions (apcs.features + Farasa
density + length-instruction flag + category flags); the stability sample uses
the stored exam features. Policies, all fixed before any call:
  APCS-v2         frozen tree, 11_fresh_exam/results/selectors/apcs_v2.json
  fixed 0.5       always llmlingua2@0.5
  category lookup the development-derived per-category rule from Exp 13 (Q):
                  instruction 0.3, summarisation 0.3, qa 0.5, creative 0.7
  no compression  always noop@1.0

Outputs: data/candidates.csv, data/decisions.csv, data/fresh_features.csv
"""

import json
import sys
from pathlib import Path

import pandas as pd
import tiktoken
import torch

ROOT = Path(__file__).resolve().parent
EXP11 = ROOT.parent / "11_fresh_exam"
sys.path.insert(0, str(EXP11))
sys.path.insert(0, str(ROOT.parent / "10_final_benchmark"))
from protect import has_length_instruction  # noqa: E402

ENC = tiktoken.get_encoding("cl100k_base")
CANDS = ["noop@1.0", "llmlingua2@0.7", "llmlingua2@0.5", "llmlingua2@0.3"]
CATS = ["instruction", "summarisation", "qa", "creative"]
LOOKUP = json.loads((ROOT.parent / "13_supplementary_analyses" / "results" / "review_checks.json")
                    .read_text(encoding="utf-8"))["Q_per_category_lookup_exploratory"]["rule_from_dev"]
V2 = json.loads((EXP11 / "results" / "selectors" / "apcs_v2.json").read_text(encoding="utf-8"))


def walk(tree, row):
    while "leaf" not in tree:
        tree = tree["le"] if row[tree["feature"]] <= tree["threshold"] else tree["gt"]
    return tree["leaf"]


def main():
    assert LOOKUP == {"instruction": "llmlingua2@0.3", "summarisation": "llmlingua2@0.3",
                      "qa": "llmlingua2@0.5", "creative": "llmlingua2@0.7"}, LOOKUP
    stab_ids = json.loads((ROOT / "data" / "stability_sample.json").read_text(encoding="utf-8"))["prompt_ids"]
    fresh = json.loads((ROOT / "data" / "fresh_set.json").read_text(encoding="utf-8"))["prompts"]

    # ---- stability: stored exam compressions and features
    loc = pd.read_csv(EXP11 / "results" / "exam_local.csv")
    loc["cand"] = loc.method + "@" + loc.target_rate.astype(str)
    loc = loc[loc.prompt_id.isin(stab_ids) & loc.cand.isin(CANDS)]
    assert len(loc) == 4 * len(stab_ids)
    rows = [dict(sample="stability", split="final", prompt_id=r.prompt_id, category=r.category,
                 cand=r.cand, text=r.compressed, orig_tokens=r.orig_tokens, tcr=r.tcr)
            for r in loc.itertuples()]
    ef = pd.read_csv(EXP11 / "results" / "exam_features.csv").set_index("prompt_id").loc[stab_ids]
    ef["sample"], ef["split"] = "stability", "final"

    # ---- fresh: compress and extract features
    from llmlingua import PromptCompressor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ll2 = PromptCompressor(model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                           use_llmlingua2=True, device_map=device)
    for i, p in enumerate(fresh):
        t, ot = p["prompt"], len(ENC.encode(p["prompt"]))
        rows.append(dict(sample="fresh", split=p["split"], prompt_id=p["id"], category=p["category"],
                         cand="noop@1.0", text=t, orig_tokens=ot, tcr=0.0))
        for r in (0.7, 0.5, 0.3):
            comp = ll2.compress_prompt(t, rate=r)["compressed_prompt"]
            rows.append(dict(sample="fresh", split=p["split"], prompt_id=p["id"], category=p["category"],
                             cand=f"llmlingua2@{r}", text=comp, orig_tokens=ot,
                             tcr=round(1 - len(ENC.encode(comp)) / ot, 4)))
        if (i + 1) % 50 == 0:
            print(f"  compressed {i + 1}/{len(fresh)}", flush=True)
    del ll2
    torch.cuda.empty_cache()

    from apcs.features import extract_features
    from features_final import farasa_density
    fr = []
    for p in fresh:
        f = extract_features(p["prompt"]).as_dict()
        fr.append(dict(prompt_id=p["id"], task_category=p["category"], **f))
    ff = pd.DataFrame(fr).drop(columns=["morphological_density"])
    ff["morphological_density"] = farasa_density([p["prompt"] for p in fresh])
    ff["has_length_instruction"] = [int(has_length_instruction(p["prompt"])) for p in fresh]
    for c in CATS:
        ff[f"cat_{c}"] = (ff.task_category == c).astype(int)
    ff.to_csv(ROOT / "data" / "fresh_features.csv", index=False, encoding="utf-8-sig")
    ff = ff.set_index("prompt_id")
    ff["sample"] = "fresh"
    ff["split"] = [p["split"] for p in fresh]

    cand = pd.DataFrame(rows)
    cand.to_csv(ROOT / "data" / "candidates.csv", index=False, encoding="utf-8-sig")

    dec = []
    for feats in (ef, ff):
        for pid, row in feats.iterrows():
            dec.append(dict(sample=row["sample"], split=row["split"], prompt_id=pid,
                            category=row["task_category"], **{
                                "APCS-v2": walk(V2["tree"], row), "fixed 0.5": "llmlingua2@0.5",
                                "category lookup": LOOKUP[row["task_category"]],
                                "no compression": "noop@1.0"}))
    dec = pd.DataFrame(dec)
    dec.to_csv(ROOT / "data" / "decisions.csv", index=False, encoding="utf-8-sig")
    summary = {s: {p: g[p].value_counts().to_dict() for p in ["APCS-v2", "category lookup"]}
               for s, g in dec[dec.split == "final"].groupby("sample")}
    ident = cand.groupby(["sample", "prompt_id"]).text.nunique()
    summary["prompts_with_identical_candidate_texts"] = int((ident < 4).sum())
    summary["fresh_mean_tcr_final"] = cand[(cand["sample"] == "fresh") & (cand.split == "final")] \
        .groupby("cand").tcr.mean().round(3).to_dict()
    (ROOT / "results" / "prepare_report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
