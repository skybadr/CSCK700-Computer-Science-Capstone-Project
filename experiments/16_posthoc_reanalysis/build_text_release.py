"""Exp 16c - build the benchmark text release.

An ID-only archive is not usable as a language resource. This script
packages prompt text for every record whose source licence permits
redistribution, and keeps the 267 EASC and ARCD records ID-only (terms
unresolved; see DATA_PROVENANCE.md), rebuildable with withheld_text.py.

Released with text (1,133 of 1,400 benchmark records):
  CIDAR (Apache 2.0; research-purpose wording) 334, TyDi QA (Apache 2.0) 223,
  XL-Sum (CC BY-NC-SA 4.0) 210, synthetic briefs (CC BY 4.0) 210, Aya (Apache 2.0) 156.
Also: TyDi QA gold answers for all 223 TyDi records, and the prompt sets of the
two follow-up studies (Exp 14, Exp 15), which use only permitted sources.
Not included: generated answers, compressed prompts, and any EASC/ARCD text.

Source: release_id_only/AraPromptBench_v3.json (already withholds EASC/ARCD),
experiments/10_final_benchmark/results/qa_gold_v2.json, Exp 14/15 data files.
Nothing is uploaded. Output: release_text/ and release_text.zip at project root.
"""

import collections
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release_text"
PERMITTED = {"CIDAR", "Aya", "TyDi-QA", "XL-Sum", "synthetic-claude"}
WITHHELD = {"EASC", "ARCD"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    v3 = json.loads((ROOT / "release_id_only" / "AraPromptBench_v3.json").read_text(encoding="utf-8"))
    rows = v3["prompts"]
    # integrity: permitted records carry text, withheld records do not
    for r in rows:
        if r["source"] in PERMITTED:
            assert r.get("prompt") and not r.get("text_withheld"), r["id"]
        else:
            assert r["source"] in WITHHELD and r.get("text_withheld") and r.get("prompt") is None, r["id"]
            assert not r.get("gold_answers"), r["id"]
    # add TyDi QA gold answers for v2 records (exam records already carry them)
    gold_v2 = json.loads((ROOT / "experiments/10_final_benchmark/results/qa_gold_v2.json")
                         .read_text(encoding="utf-8"))
    added = 0
    for r in rows:
        if r["source"] == "TyDi-QA" and not r.get("gold_answers"):
            r["gold_answers"] = gold_v2[r["id"]]
            added += 1
    assert all(r.get("gold_answers") for r in rows if r["source"] == "TyDi-QA")
    meta = dict(v3["metadata"])
    meta["release_kind"] = ("Text release: prompt text for records whose source licence permits "
                            "redistribution; EASC and ARCD records are ID-only")
    meta["text_release"] = {
        "records_with_text": sum(r["source"] in PERMITTED for r in rows),
        "records_id_only": sum(r["source"] in WITHHELD for r in rows),
        "gold_answers_included_for": "TyDi QA (all splits)",
        "not_included": ["generated answers", "compressed prompts", "EASC and ARCD text and gold answers"],
        "rebuild_withheld": "tools/withheld_text.py restore (run from the repository root)"}
    dump(OUT / "data" / "AraPromptBench_v3_text.json", {"metadata": meta, "prompts": rows})

    # follow-up prompt sets (permitted sources only)
    e14 = json.loads((ROOT / "experiments/14_followup_paper2_length_cue/data/length_cue_set.json")
                     .read_text(encoding="utf-8"))
    e15f = json.loads((ROOT / "experiments/15_followup_paper1_label_stability/data/fresh_set.json")
                      .read_text(encoding="utf-8"))
    e15s = json.loads((ROOT / "experiments/15_followup_paper1_label_stability/data/stability_sample.json")
                      .read_text(encoding="utf-8"))
    for name, d in [("exp14", e14), ("exp15", e15f)]:
        ps = d["prompts"] if isinstance(d, dict) and "prompts" in d else d
        bad = [p["id"] for p in ps if p["source"] not in PERMITTED]
        assert not bad, (name, bad[:5])
    shutil.copy(ROOT / "experiments/14_followup_paper2_length_cue/data/length_cue_set.json",
                OUT / "data" / "followup_exp14_length_cue_set.json")
    shutil.copy(ROOT / "experiments/14_followup_paper2_length_cue/data/conditions.jsonl",
                OUT / "data" / "followup_exp14_conditions.jsonl")
    shutil.copy(ROOT / "experiments/15_followup_paper1_label_stability/data/fresh_set.json",
                OUT / "data" / "followup_exp15_transfer_set.json")
    dump(OUT / "data" / "followup_exp15_exam_subsample_ids.json", e15s)
    # the conditions file holds compressed payloads of permitted records only
    for line in (OUT / "data" / "followup_exp14_conditions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            src = rec.get("source")
            assert src is None or src in PERMITTED, rec.get("prompt_id")
    (OUT / "tools").mkdir(exist_ok=True)
    shutil.copy(ROOT / "release_id_only/experiments/08_dataset_construction/withheld_text.py",
                OUT / "tools" / "withheld_text.py")

    counts = collections.Counter((r["source"], r["license"], r["split"]) for r in rows)
    by_src = collections.Counter((r["source"], r["license"]) for r in rows)
    lic_rows = "\n".join(
        f"| {s} | {l} | {n} | {'text' if s in PERMITTED else 'ID only (text withheld)'} |"
        for (s, l), n in sorted(by_src.items(), key=lambda x: -x[1]))
    (OUT / "LICENCES.md").write_text(f"""# Licences and attribution

Each record carries its source, source ID and licence label. Text is included only
where the source licence permits redistribution. Using a record means accepting
the terms of its source.

| Source | Licence label | Records | Distributed as |
|---|---|--:|---|
{lic_rows}

- **CIDAR** (Alyafeai et al., 2024), Apache 2.0. Its dataset card also describes the data as
  intended for research purposes; that wording is recorded with each record.
- **Aya dataset, Arabic subset** (Singh et al., 2024), Apache 2.0.
- **TyDi QA GoldP, Arabic** (Clark et al., 2020), Apache 2.0. Gold answers are included.
- **XL-Sum, Arabic** (Hasan et al., 2021), CC BY-NC-SA 4.0. The 210 benchmark records and the
  XL-Sum items of the follow-up sets are redistributed under CC BY-NC-SA 4.0: non-commercial
  use only, with attribution, and adaptations must use the same licence.
- **Synthetic creative briefs**, CC BY 4.0. Generated with Anthropic models (Claude Fable 5 for
  version 2, Claude Opus 5.5 for the exam) and released by the benchmark author.
- **EASC** (El-Haj, Kruschwitz and Fox, 2010) and **ARCD** (Mozannar et al., 2019): text and
  gold answers withheld because the terms of the sampled distributions are unresolved.
  `tools/withheld_text.py restore` rebuilds them from the original corpora and checks each
  record against its stored SHA-256.

There is no blanket dataset licence: per-record source terms apply, as recorded in the
benchmark metadata. Prompt templates wrap source text, and the source licence governs the
wrapped text. The APCS package's MIT licence does not license third-party dataset content.
""", encoding="utf-8", newline="\n")

    (OUT / "README.md").write_text(f"""# Arabic prompt benchmark: text release

Prepared 8 December 2026 from the frozen benchmark
files. Record IDs, splits, categories, templates and token counts are unchanged.

## Contents

| File | Content |
|---|---|
| `data/AraPromptBench_v3_text.json` | All 1,400 records with original partitions (800 dev, 200 initial test, 400 exam). Text for 1,133 records; 267 EASC and ARCD records ID-only with a SHA-256 of the withheld text. TyDi QA gold answers for all 223 TyDi records. |
| `data/followup_exp14_length_cue_set.json` | The 132 prompts of the length-cue follow-up (120 final, 12 pilot), with cue wording and type |
| `data/followup_exp14_conditions.jsonl` | Exact text of every Exp 14 condition (payload, cue, neutral phrase, compressed variants) |
| `data/followup_exp15_transfer_set.json` | The 212 prompts of the transfer sample (200 final, 12 pilot) with gold answers for QA |
| `data/followup_exp15_exam_subsample_ids.json` | IDs of the 200-prompt exam subsample used for label stability |
| `tools/withheld_text.py` | Rebuilds the withheld EASC and ARCD text from the original corpora and verifies it |
| `LICENCES.md` | Per-source licence terms and attribution |
| `MANIFEST.sha256` | SHA-256 of every file |

## Counts

- Records with text: {meta['text_release']['records_with_text']}; ID-only: {meta['text_release']['records_id_only']}.
- TyDi QA gold answers added to {added} version-2 records (the 64 exam TyDi records already carried them).
- Not included: generated answers, compressed prompts, and any EASC or ARCD text.

## Rebuilding the withheld records

From the repository root, `python experiments/08_dataset_construction/withheld_text.py restore`
downloads EASC and ARCD from the Hugging Face Hub, rebuilds each prompt and gold answer, and
checks it against the stored hash. Tested on 13 November 2026: all 267 records rebuilt exactly.
""", encoding="utf-8", newline="\n")

    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    (OUT / "MANIFEST.sha256").write_text(
        "".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files),
        encoding="utf-8", newline="\n")
    zpath = ROOT / "release_text.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, Path("release_text") / p.relative_to(OUT))
    print("records with text:", meta["text_release"]["records_with_text"],
          "| ID-only:", meta["text_release"]["records_id_only"], "| TyDi gold added:", added)
    print("by source:", dict(by_src))
    print("zip:", zpath, round(zpath.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
