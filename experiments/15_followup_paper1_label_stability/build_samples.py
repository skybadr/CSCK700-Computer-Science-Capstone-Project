"""Follow-up 15a (Paper 1) - fix both samples before any model call.

(1) Stability sample: a stratified sample of the original 400-prompt exam
    (the final set): 50 prompts per category, allocated across length bands in
    proportion to the exam's own band mix (largest remainders), seed 1508.
    The stored exam compressions (Exp 11, exam_local.csv) are reused unchanged.

(2) Fresh transfer set: 200 final + 12 pilot prompts built with TEMPLATE
    FAMILIES ABSENT FROM SELECTOR DEVELOPMENT over unused, permitted, locally
    cached records:
      qa            TyDi QA GoldP Arabic passages (Apache 2.0), 3 new QA templates
      summarisation XL-Sum Arabic (CC BY-NC-SA 4.0), 3 new summary templates
      instruction   XL-Sum Arabic, 4 new templated text tasks (question writing,
                    entity extraction, simplification, headline writing)
      creative      XL-Sum Arabic, 3 new creative templates seeded by a news excerpt
    No cached source of fresh STANDALONE Arabic user instructions or of
    sourced creative-writing prompts exists (CIDAR and Aya were used in
    development; v1-v3 creative prompts are synthetic), so instruction and
    creative items are templated tasks over news text and differ in form from
    the development prompts in those categories. EASC and ARCD are not used
    (terms unresolved).
    Exclusions: every record id, QA passage, normalised text and 12-word
    content stretch used by v1, v2, the exam, the probe pool or the Paper 2
    follow-up set (Exp 14); one prompt per source record; Arabic-letter share
    below 0.8. Band quotas per category follow the exam's band proportions.

Outputs: data/stability_sample.json, data/fresh_set.json, results/build_report.json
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
from build_sourced import (BANDS, QA_TEMPLATES, SUMM_TEMPLATES, arabic_ratio,  # noqa: E402
                           band_of, norm, ntok, truncate_sentences)

SEED = 1508
HUB = Path.home() / ".cache/huggingface/hub"
CATS = ["instruction", "summarisation", "qa", "creative"]
N_STAB, N_FRESH, N_PILOT = 50, 50, 3

QA_NEW = [
    "السؤال: {q}\n\nاستعن بالمعلومات الواردة في النص أدناه للإجابة.\n\n{c}",
    "{c}\n\nمن خلال ما ورد في النص السابق، ما الإجابة عن السؤال الآتي؟ {q}",
    "أنت مساعد بحثي. اعتمد على المقطع التالي وحده في الإجابة.\n\nالمقطع: {c}\n\nالمطلوب: {q}",
]
SUMM_NEW = [
    "اكتب خلاصة لهذا الخبر توضح ما حدث ومن المعنيون به:\n\n{t}",
    "{t}\n\nما الفكرة الرئيسية لهذا النص؟ قدّمها في صورة خلاصة مكتوبة بلغة واضحة.",
    "حوّل الخبر التالي إلى نشرة يمكن قراءتها في الإذاعة:\n\n{t}",
]
INST_NEW = [
    "اقرأ النص التالي ثم اكتب ثلاثة أسئلة يمكن الإجابة عنها منه:\n\n{t}",
    "استخرج من النص التالي أسماء الأشخاص والأماكن والمنظمات المذكورة فيه:\n\n{t}",
    "أعد كتابة النص التالي بأسلوب مبسط يناسب طلاب المرحلة الإعدادية:\n\n{t}",
    "اقترح ثلاثة عناوين بديلة للخبر التالي، وبيّن سبب اختيار كل عنوان:\n\n{t}",
]
CREA_NEW = [
    "اكتب قصة قصيرة مستوحاة من الخبر التالي، بشخصيات من خيالك:\n\n{t}",
    "تخيّل أنك شاهد عيان على ما يرويه هذا الخبر، واكتب رسالة إلى صديق تصف فيها ما رأيت وشعرت به:\n\n{t}",
    "اكتب قصيدة نثرية عن الحدث الذي يصفه النص الآتي:\n\n{t}",
]
FAMILIES = {"qa": QA_NEW, "summarisation": SUMM_NEW, "instruction": INST_NEW, "creative": CREA_NEW}


def quotas(n, props):
    """Largest-remainder allocation of n over bands."""
    tot = sum(props.values())
    raw = {b: n * v / tot for b, v in props.items()}
    out = {b: int(r) for b, r in raw.items()}
    for b in sorted(raw, key=lambda b: raw[b] - out[b], reverse=True)[: n - sum(out.values())]:
        out[b] += 1
    return out


def shingles(text, k=12):
    w = norm(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


TEMPLATE_SH = set()
for _t in SUMM_TEMPLATES + QA_TEMPLATES + sum(FAMILIES.values(), []):
    for _p in re.split(r"\{[a-z]\}", _t):
        TEMPLATE_SH |= shingles(_p)


def parquet(repo, pattern):
    hits = sorted((HUB / repo).glob(pattern))
    if not hits:
        raise SystemExit(f"missing cached parquet: {repo} {pattern}")
    return pd.concat([pd.read_parquet(h) for h in hits], ignore_index=True)


class Pool:
    def __init__(self, exam_quota):
        self.quota, self.rows = exam_quota, []
        self.seen, self.sh, self.ids, self.ctx = set(), set(), {}, set()
        files = [PROJECT / "AraPromptBench_dataset.json", PROJECT / "AraPromptBench_v2.json",
                 PROJECT / "AraPromptBench_exam.json",
                 ROOT.parent / "09_synthetic_sensitivity" / "probe_pool.json",
                 ROOT.parent / "14_followup_paper2_length_cue" / "data" / "length_cue_set.json"]
        for f in files:
            for p in json.loads(f.read_text(encoding="utf-8"))["prompts"]:
                self.seen.add(norm(p["prompt"]))
                self.sh |= shingles(p["prompt"])
                if p.get("source_id") is not None:
                    self.ids.setdefault(p["source"], set()).add(str(p["source_id"]))
        self.sh -= TEMPLATE_SH

    def need(self, cat, band):
        return self.quota[cat][band] - sum(1 for r in self.rows if r["category"] == cat
                                           and r["length_band"] == band)

    def add(self, *, category, prompt, content, source, source_id, licence, template_id,
            truncated, ctx=None, gold=None):
        if str(source_id) in self.ids.get(source, set()):
            return False
        n = ntok(prompt)
        b = band_of(n)
        if b is None or self.need(category, b) <= 0 or arabic_ratio(prompt) < 0.8:
            return False
        if ctx is not None and norm(ctx)[:200] in self.ctx:
            return False
        if norm(prompt) in self.seen or (shingles(content) - TEMPLATE_SH) & self.sh:
            return False
        self.seen.add(norm(prompt))
        self.sh |= shingles(content) - TEMPLATE_SH
        self.ids.setdefault(source, set()).add(str(source_id))
        if ctx is not None:
            self.ctx.add(norm(ctx)[:200])
        self.rows.append(dict(category=category, prompt=prompt, source=source,
                              source_id=str(source_id), licence=licence,
                              template_family="follow-up-15", template_id=template_id,
                              length_band=b, token_count=n, truncated=truncated,
                              gold_answers=gold))
        return True

    def full(self, cat):
        return all(self.need(cat, b) <= 0 for b in BANDS)


def stability_sample(exam, rng):
    df = pd.DataFrame(exam)
    picks = []
    for cat in CATS:
        sub = df[df.category == cat]
        q = quotas(N_STAB, sub.length_band.value_counts().to_dict())
        for band, k in q.items():
            ids = sorted(sub[sub.length_band == band].id)
            picks += rng.sample(ids, k)
    return picks


def main():
    rng = random.Random(SEED)
    exam = json.loads((PROJECT / "AraPromptBench_exam.json").read_text(encoding="utf-8"))["prompts"]
    stab = stability_sample(exam, rng)
    by_id = {p["id"]: p for p in exam}

    exam_df = pd.DataFrame(exam)
    q_total = {c: quotas(N_FRESH + N_PILOT, exam_df[exam_df.category == c].length_band
                         .value_counts().to_dict()) for c in CATS}
    pool = Pool(q_total)

    # ---- QA: TyDi; block every passage v3 or Exp 14 used
    tydi = parquet("datasets--google-research-datasets--tydiqa", "snapshots/*/secondary_task/*/*.parquet")
    tydi = tydi[tydi.id.str.startswith("arabic")]
    used = pool.ids.get("TyDi-QA", set())
    pool.ctx |= {norm(c)[:200] for i, c in zip(tydi.id, tydi.context) if i in used}
    for k, r in enumerate(tydi.sample(frac=1, random_state=SEED).to_dict("records")):
        if pool.full("qa"):
            break
        gold = list(r["answers"]["text"])
        if not gold:
            continue
        t = k % len(QA_NEW)
        ctx, q = r["context"].strip(), r["question"].strip()
        ok = pool.add(category="qa", prompt=QA_NEW[t].format(c=ctx, q=q), content=ctx + " " + q,
                      source="TyDi-QA", source_id=r["id"], licence="Apache 2.0", template_id=t,
                      truncated=False, ctx=ctx, gold=gold)
        if not ok and pool.need("qa", "short") > 0:
            body, _ = truncate_sentences(ctx, 55)
            if any(g in body for g in gold):
                pool.add(category="qa", prompt=QA_NEW[t].format(c=body, q=q), content=body + " " + q,
                         source="TyDi-QA", source_id=r["id"], licence="Apache 2.0", template_id=t,
                         truncated=True, ctx=ctx, gold=gold)

    # ---- XL-Sum feeds summarisation, instruction and creative (distinct records)
    xl = parquet("datasets--csebuetnlp--xlsum", "snapshots/*/arabic/*/*.parquet")
    xrecs = xl.sample(frac=1, random_state=SEED).to_dict("records")
    order = ["summarisation", "instruction", "creative"]
    for k, r in enumerate(xrecs):
        open_cats = [c for c in order if not pool.full(c)]
        if not open_cats:
            break
        cat = open_cats[k % len(open_cats)]
        fam = FAMILIES[cat]
        t = k % len(fam)
        text = r["text"].strip()
        bands = [b for b in BANDS if pool.need(cat, b) > 0]
        band = bands[k % len(bands)]
        lo, hi = BANDS[band]
        overhead = ntok(fam[t].format(t=""))
        target = rng.randint(max(10, lo - overhead + 5), max(12, hi - overhead - 5))
        body, trunc = truncate_sentences(text, target)
        pool.add(category=cat, prompt=fam[t].format(t=body), content=body, source="XL-Sum",
                 source_id=r["id"], licence="CC BY-NC-SA 4.0", template_id=t, truncated=trunc)

    short = {c: {b: pool.need(c, b) for b in BANDS if pool.need(c, b) > 0} for c in CATS}
    rows = pool.rows
    # pilot = 3 per category drawn at random from the built prompts, rest final
    fresh = []
    for cat in CATS:
        ids = [i for i, r in enumerate(rows) if r["category"] == cat]
        pil = set(rng.sample(ids, min(N_PILOT, len(ids))))
        n = 0
        for i in ids:
            r = dict(rows[i])
            r["split"] = "pilot" if i in pil else "final"
            r["id"] = f"f15-{cat[:4]}-{n:03d}"
            n += 1
            fresh.append(r)

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "data" / "stability_sample.json").write_text(json.dumps({
        "built": "2026-12-07", "seed": SEED, "source": "AraPromptBench_exam.json (the original 400-prompt final set)",
        "allocation": "50 per category; bands proportional to the exam (largest remainder)",
        "prompt_ids": stab,
        "by_category_band": dict(Counter(f"{by_id[i]['category']}/{by_id[i]['length_band']}" for i in stab))},
        ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "data" / "fresh_set.json").write_text(json.dumps({
        "name": "Fresh transfer set (Paper 1 follow-up)", "built": "2026-12-07", "seed": SEED,
        "prompts": fresh}, ensure_ascii=False, indent=1), encoding="utf-8")
    fin = [r for r in fresh if r["split"] == "final"]
    report = {"stability_n": len(stab),
              "stability_by_category": dict(Counter(by_id[i]["category"] for i in stab)),
              "fresh_final_n": len(fin), "fresh_pilot_n": len(fresh) - len(fin),
              "fresh_final_by_category_band": dict(Counter(f"{r['category']}/{r['length_band']}" for r in fin)),
              "fresh_final_by_source": dict(Counter(r["source"] for r in fin)),
              "unfilled_band_quotas": short}
    (ROOT / "results" / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
