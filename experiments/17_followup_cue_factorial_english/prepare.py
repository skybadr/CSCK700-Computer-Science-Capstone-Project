"""Follow-up 17b - build every condition text (both languages) before any condition call.

Conditions per prompt and language (LLMLingua-2, target rate 0.5, as in Exp 14):
  U  task + blank line + cue        U0 task only
  P  LLMLingua-2 of the full prompt A  LLMLingua-2 of the task only   B  A + blank line + cue
Output: data/conditions.jsonl, data/prepare_report.json
"""

import ast
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
EXP14 = ROOT.parent / "14_followup_paper2_length_cue"
RATE, SEP = 0.5, "\n\n"
CONDS = ["U", "U0", "P", "A", "B"]


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()] \
        if Path(p).exists() else []


def main():
    data = json.loads((EXP14 / "data" / "length_cue_set.json").read_text(encoding="utf-8"))
    tr = {r["prompt_id"]: r for r in load_jsonl(ROOT / "data" / "translations.jsonl")}
    old = {(r["prompt_id"], r["condition"]): r["text"] for r in load_jsonl(EXP14 / "data" / "conditions.jsonl")}
    from llmlingua import PromptCompressor
    ll2 = PromptCompressor(model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                           use_llmlingua2=True, device_map="cuda" if torch.cuda.is_available() else "cpu")
    comp = lambda t: ll2.compress_prompt(t, rate=RATE)["compressed_prompt"].strip()
    rows, report = [], {"full_equals_task_sep_cue": 0, "arabic_match_exp14": {c: 0 for c in "PAB"},
                        "arabic_n": 0, "english_n": 0, "missing_translation": []}
    for p in data["prompts"]:
        c = p["cue_constraint"]
        c = ast.literal_eval(c) if isinstance(c, str) else c
        langs = [("ar", p["task_segment"], p["cue_text"])]
        if p["id"] in tr:
            langs.append(("en", tr[p["id"]]["task_en"], tr[p["id"]]["cue_en"]))
        else:
            report["missing_translation"].append(p["id"])
        report["full_equals_task_sep_cue"] += int(p["prompt"] == p["task_segment"] + SEP + p["cue_text"])
        for lang, task, cue in langs:
            full = task + SEP + cue
            payload = comp(task)
            texts = {"U": full, "U0": task, "P": comp(full), "A": payload, "B": payload + SEP + cue}
            if lang == "ar":
                report["arabic_n"] += 1
                for k in "PAB":
                    report["arabic_match_exp14"][k] += int(old.get((p["id"], k)) == texts[k])
            else:
                report["english_n"] += 1
            for k in CONDS:
                rows.append({"prompt_id": p["id"], "split": p["split"], "lang": lang, "condition": k,
                             "task": p["task"], "cue_type": p["cue_type"], "cue_constraint": c,
                             "cue_text": cue, "max_completion_tokens": 1024, "text": texts[k]})
    with open(ROOT / "data" / "conditions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (ROOT / "data" / "prepare_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
