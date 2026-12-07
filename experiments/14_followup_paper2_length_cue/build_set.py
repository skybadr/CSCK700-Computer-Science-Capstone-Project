"""Follow-up 14a (Paper 2) - build the fresh length-cue set.

A new Arabic prompt set, distinct from AraPromptBench v3 (and its pilot,
probe and creative pools), for isolating the effect of an explicit length
cue. Each prompt is a task segment followed by ONE separable length-cue
sentence on its own final line, so the cue can be removed and restored
without touching the rest of the prompt.

Sources (cached locally, permitted for this study; EASC and ARCD are NOT
used because their terms are unresolved, see DATA_PROVENANCE.md):
  QA            TyDi QA GoldP Arabic (Apache 2.0), gold answers kept
  summarisation XL-Sum Arabic (CC BY-NC-SA 4.0)
  instruction   CIDAR (Apache 2.0; research-purpose wording) and
                Aya, Arabic MSA records (Apache 2.0)

Exclusions:
  - any record id already used by AraPromptBench v2 or the exam (= v3)
  - any QA passage used in v3, and one question per passage here
  - normalised-text duplicates of any v1 pilot, v2, exam or probe prompt
  - any 12-word content stretch shared with those prompts
  - source text that already contains a length/format cue word (so the
    cue-free condition really has no explicit cue)
  - Arabic-letter share below 0.8; task segment outside 60-600 cl100k tokens
  - instruction records asking to add diacritics (the answer must copy the
    whole input, so a length cue contradicts the task)

Sample: 40 QA, 40 summarisation, 40 instruction (final, n = 120) plus
4 per task for the pilot (n = 12), drawn after the final sample.
Seed 1207. Output: data/length_cue_set.json, results/build_report.json
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT.parent / "08_dataset_construction"))
from build_sourced import (QA_TEMPLATES, SUMM_TEMPLATES, arabic_ratio,  # noqa: E402
                           norm, ntok, truncate_sentences)

SEED = 1207
HUB = Path.home() / ".cache/huggingface/hub"
N_FINAL, N_PILOT = 40, 4
MIN_TOK, MAX_TOK = 60, 600

# any word that could act as a length or format cue
CUE_LIKE = re.compile(
    r"إيجاز|باختصار|اختصار|موجز|مختصر|جملة|جمل|جملتين|فقرة|فقرات|يتجاوز|تتجاوز"
    r"|يزيد|تزيد|كلمة|كلمات|نقاط|نقطة|سطر|أسطر|سطرين|حرف|أحرف|قصير|طويل|مفصل"
    r"|بالتفصيل|تفصيل|نقاط|قائمة|عدد")

DIACRITISE = re.compile(r"تشكيل|بتشكيل|شكّل|شكل النص|اضبط النص")

# task segments (new wording, not used in v1-v3)
QA_TASK = "اقرأ الفقرة التالية ثم أجب عن السؤال الذي يليها.\n\nالفقرة: {c}\n\nالسؤال: {q}"
SUMM_TASK = "فيما يلي مقال إخباري. لخّص محتواه.\n\n{t}"

# length cues by task: (cue_type, text, measurable constraint)
CUES = {
    "qa": [("brevity", "أجب بإيجاز.", None),
           ("sentences", "أجب في جملة واحدة.", {"max_sentences": 1}),
           ("words", "أجب بما لا يتجاوز عشرين كلمة.", {"max_words": 20})],
    "summarisation": [("brevity", "اكتب الملخص بإيجاز.", None),
                      ("sentences", "اكتب الملخص في جملتين.", {"max_sentences": 2}),
                      ("words", "اكتب الملخص بما لا يتجاوز أربعين كلمة.", {"max_words": 40}),
                      ("bullets", "اكتب الملخص في ثلاث نقاط.", {"bullets": 3})],
    "instruction": [("brevity", "أجب بإيجاز.", None),
                    ("sentences", "أجب في ثلاث جمل.", {"max_sentences": 3}),
                    ("words", "أجب بما لا يتجاوز خمسين كلمة.", {"max_words": 50}),
                    ("bullets", "أجب في ثلاث نقاط.", {"bullets": 3})],
}


def parquet(*parts):
    hits = sorted((HUB / parts[0]).glob(parts[1]))
    if not hits:
        raise SystemExit(f"missing cached parquet: {parts}")
    return pd.concat([pd.read_parquet(h) for h in hits], ignore_index=True)


def shingles(text, k=12):
    w = norm(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


TEMPLATE_SH = set()
for _t in SUMM_TEMPLATES + QA_TEMPLATES + [QA_TASK, SUMM_TASK]:
    for _p in re.split(r"\{[a-z]\}", _t):
        TEMPLATE_SH |= shingles(_p)


class Exclusions:
    def __init__(self):
        self.seen, self.sh, self.ids, self.ctx = set(), set(), {}, set()
        files = [PROJECT / "AraPromptBench_dataset.json", PROJECT / "AraPromptBench_v2.json",
                 PROJECT / "AraPromptBench_exam.json",
                 ROOT.parent / "09_synthetic_sensitivity" / "probe_pool.json"]
        for f in files:
            for p in json.loads(f.read_text(encoding="utf-8"))["prompts"]:
                self.seen.add(norm(p["prompt"]))
                self.sh |= shingles(p["prompt"])
                if p.get("source_id") is not None:
                    self.ids.setdefault(p["source"], set()).add(str(p["source_id"]))
        self.sh -= TEMPLATE_SH

    def ok(self, source, sid, content, ctx=None):
        if str(sid) in self.ids.get(source, set()):
            return False
        if ctx is not None and norm(ctx)[:200] in self.ctx:
            return False
        if norm(content) in self.seen or (shingles(content) - TEMPLATE_SH) & self.sh:
            return False
        return True

    def take(self, content, ctx=None):
        self.seen.add(norm(content))
        self.sh |= shingles(content) - TEMPLATE_SH
        if ctx is not None:
            self.ctx.add(norm(ctx)[:200])


def main():
    rng = random.Random(SEED)
    ex = Exclusions()
    pools = {"qa": [], "summarisation": [], "instruction": []}
    rejects = Counter()

    # ---- QA: TyDi GoldP Arabic; block every passage v3 used
    tydi = parquet("datasets--google-research-datasets--tydiqa", "snapshots/*/secondary_task/*/*.parquet")
    tydi = tydi[tydi.id.str.startswith("arabic")]
    used = ex.ids.get("TyDi-QA", set())
    ex.ctx |= {norm(c)[:200] for i, c in zip(tydi.id, tydi.context) if i in used}
    rows = tydi.sample(frac=1, random_state=SEED).to_dict("records")
    for r in rows:
        gold = list(r["answers"]["text"])
        q, c = r["question"].strip(), r["context"].strip()
        task = QA_TASK.format(c=c, q=q)
        n = ntok(task)
        if not gold or not (MIN_TOK <= n <= MAX_TOK):
            rejects["qa_length_or_gold"] += 1
            continue
        if CUE_LIKE.search(q + " " + c):
            rejects["qa_cue_like"] += 1
            continue
        if arabic_ratio(task) < 0.8 or not ex.ok("TyDi-QA", r["id"], c + " " + q, ctx=c):
            rejects["qa_overlap_or_script"] += 1
            continue
        ex.take(c + " " + q, ctx=c)
        pools["qa"].append(dict(source="TyDi-QA", source_id=r["id"], licence="Apache 2.0",
                                task_segment=task, gold_answers=gold))
        if len(pools["qa"]) >= N_FINAL + N_PILOT:
            break

    # ---- summarisation: XL-Sum Arabic, sentence-truncated to a random target
    xl = parquet("datasets--csebuetnlp--xlsum", "snapshots/*/arabic/*/*.parquet")
    for r in xl.sample(frac=1, random_state=SEED).to_dict("records"):
        text = r["text"].strip()
        if CUE_LIKE.search(text):
            rejects["summ_cue_like"] += 1
            continue
        body, trunc = truncate_sentences(text, rng.randint(120, 560))
        task = SUMM_TASK.format(t=body)
        n = ntok(task)
        if not (MIN_TOK <= n <= MAX_TOK) or arabic_ratio(task) < 0.8:
            rejects["summ_length_or_script"] += 1
            continue
        if not ex.ok("XL-Sum", r["id"], body):
            rejects["summ_overlap"] += 1
            continue
        ex.take(body)
        pools["summarisation"].append(dict(source="XL-Sum", source_id=r["id"],
                                           licence="CC BY-NC-SA 4.0", task_segment=task,
                                           truncated=trunc, gold_answers=None))
        if len(pools["summarisation"]) >= N_FINAL + N_PILOT:
            break

    # ---- instruction: Aya MSA and CIDAR (whole instruction, no template)
    aya = parquet("datasets--CohereForAI--aya_dataset", "snapshots/*/default/train/*.parquet")
    aya = aya[aya.language_code == "arb"].reset_index()
    cid = pd.read_parquet(sorted((HUB / "datasets--arbml--CIDAR").glob("snapshots/*/**/*.parquet"))[0]) \
        if list((HUB / "datasets--arbml--CIDAR").glob("snapshots/*/**/*.parquet")) else None
    if cid is None:
        from datasets import load_dataset
        cid = load_dataset("arbml/CIDAR", split="train").to_pandas()
    cands = [("Aya", f"row{r['index']}", r["inputs"].strip(), "Apache 2.0") for r in aya.to_dict("records")]
    cands += [("CIDAR", str(r["index"]), r["instruction"].strip(), "Apache 2.0; research-purpose wording")
              for r in cid.to_dict("records")]
    rng.shuffle(cands)
    for src, sid, text, lic in cands:
        n = ntok(text)
        if not (MIN_TOK <= n <= MAX_TOK) or arabic_ratio(text) < 0.8:
            rejects["inst_length_or_script"] += 1
            continue
        if CUE_LIKE.search(text):
            rejects["inst_cue_like"] += 1
            continue
        if DIACRITISE.search(text):
            # "add diacritics to this text": the answer must reproduce the
            # whole input, so a length cue contradicts the task
            rejects["inst_diacritisation_task"] += 1
            continue
        if not ex.ok(src, sid, text):
            rejects["inst_overlap"] += 1
            continue
        ex.take(text)
        pools["instruction"].append(dict(source=src, source_id=sid, licence=lic,
                                         task_segment=text, gold_answers=None))
        if len(pools["instruction"]) >= N_FINAL + N_PILOT:
            break

    # ---- cue assignment (balanced over the final 40; pilot cycles all types)
    out = []
    for task, recs in pools.items():
        if len(recs) < N_FINAL + N_PILOT:
            raise SystemExit(f"not enough {task} records: {len(recs)}")
        cues = CUES[task]
        final_types = [cues[i % len(cues)] for i in range(N_FINAL)]
        rng.shuffle(final_types)
        for i, r in enumerate(recs):
            split = "final" if i < N_FINAL else "pilot"
            ctype, ctext, cmeasure = final_types[i] if split == "final" else cues[i % len(cues)]
            out.append(dict(id=f"lc-{task[:4]}-{i:03d}", split=split, task=task, **r,
                            cue_type=ctype, cue_text=ctext, cue_constraint=cmeasure,
                            cue_position="final line",
                            prompt=r["task_segment"] + "\n\n" + ctext,
                            task_tokens_cl100k=ntok(r["task_segment"])))
    data = {"name": "Length-cue follow-up set (Paper 2)", "built": "2026-12-07",
            "seed": SEED, "n_final": sum(o["split"] == "final" for o in out),
            "n_pilot": sum(o["split"] == "pilot" for o in out), "prompts": out}
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "data" / "length_cue_set.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    fin = [o for o in out if o["split"] == "final"]
    report = {"rejects_before_fill": dict(rejects),
              "final_by_task_cue": {f"{t}/{c}": n for (t, c), n in
                                    Counter((o["task"], o["cue_type"]) for o in fin).items()},
              "final_by_source": dict(Counter(o["source"] for o in fin)),
              "task_tokens_cl100k": {t: [min(o["task_tokens_cl100k"] for o in fin if o["task"] == t),
                                         round(sum(o["task_tokens_cl100k"] for o in fin if o["task"] == t) / N_FINAL),
                                         max(o["task_tokens_cl100k"] for o in fin if o["task"] == t)]
                                     for t in pools}}
    (ROOT / "results" / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
