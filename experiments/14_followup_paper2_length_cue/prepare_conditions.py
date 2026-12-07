"""Follow-up 14b (Paper 2) - build every condition text before any model call.

Per prompt (all compression at target rate 0.5, fixed in advance):
  U      original uncompressed prompt (task segment + blank line + cue)
  U_rep  the same text, a separate call (repeat-call noise reference)
  P      plain LLMLingua-2 of the full prompt
  S      whole-segment protection of the full prompt (frozen protect.py from
         Exp 11: segments containing a literal length marker are kept,
         the rest compressed); identical to P when no marker is detected
  K      P's text answered with a completion cap of 200 tokens
  A      payload only: LLMLingua-2 of the task segment (cue removed)
  B      the same payload + blank line + the original cue
  C      the same payload + blank line + a neutral phrase whose billed
         token count is matched to the cue's as closely as possible

Billed input tokens on gpt-5.6-luna equal o200k_base + 6 for every one of
1,000 stored prompts (Exp 13 L_tokeniser), so o200k_base is used to match
C to B before any call. Output: data/conditions.jsonl, results/condition_checks.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

import tiktoken
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "11_fresh_exam"))
from protect import compress_protected, has_length_instruction  # noqa: E402
from build_set import CUE_LIKE  # noqa: E402

RATE = 0.5
CAP = 200
SEP = "\n\n"
O200K = tiktoken.get_encoding("o200k_base")
CL100K = tiktoken.get_encoding("cl100k_base")

# neutral phrases: thanks/greetings that ask for nothing about length,
# format or content. Fixed order; the first phrase with the smallest token
# difference is used.
NEUTRAL = [
    "شكراً جزيلاً.",
    "شكراً جزيلاً لك.",
    "شكراً لك على المساعدة.",
    "أتمنى لك يوماً سعيداً.",
    "مع خالص الشكر والتقدير.",
    "أشكرك مقدماً على وقتك.",
    "مع خالص الشكر والتقدير لك.",
    "شكراً جزيلاً لك على المساعدة.",
    "أشكرك مقدماً على وقتك ومساعدتك.",
    "شكراً لك، وأتمنى لك يوماً سعيداً.",
    "شكراً جزيلاً لك مقدماً على وقتك ومساعدتك.",
]


def ntok(s):
    return len(O200K.encode(s))


def main():
    data = json.loads((ROOT / "data" / "length_cue_set.json").read_text(encoding="utf-8"))
    for n in NEUTRAL:
        assert not CUE_LIKE.search(n) and not has_length_instruction(n), n
    from llmlingua import PromptCompressor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ll2 = PromptCompressor(model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                           use_llmlingua2=True, device_map=device)
    rows, checks = [], Counter()
    mismatch = []
    for i, p in enumerate(data["prompts"]):
        full, task, cue = p["prompt"], p["task_segment"], p["cue_text"]
        payload = ll2.compress_prompt(task, rate=RATE)["compressed_prompt"].strip()
        plain = ll2.compress_prompt(full, rate=RATE)["compressed_prompt"].strip()
        prot = compress_protected(ll2, full, RATE).strip()
        b_text = payload + SEP + cue
        best = min(NEUTRAL, key=lambda n: abs(ntok(payload + SEP + n) - ntok(b_text)))
        c_text = payload + SEP + best
        d = ntok(c_text) - ntok(b_text)
        texts = {"U": full, "U_rep": full, "P": plain, "S": prot, "K": plain,
                 "A": payload, "B": b_text, "C": c_text}
        # integrity checks
        assert b_text.startswith(payload) and c_text.startswith(payload)
        checks["payload_identical_ABC"] += 1
        # the QA template label "الفقرة" (the paragraph) contains the substring
        # "فقرة" but is not a length cue, so it is removed before the check
        checks["A_contains_cue_like_word"] += bool(CUE_LIKE.search(payload.replace("الفقرة", "")))
        checks["P_keeps_cue_marker"] += bool(has_length_instruction(plain) or "نقاط" in plain)
        checks["P_keeps_cue_verbatim"] += cue in plain
        checks["S_marker_detected"] += has_length_instruction(full)
        checks["S_identical_to_P"] += prot == plain
        checks["S_identical_to_B"] += prot == b_text
        if d:
            mismatch.append({"id": p["id"], "B_minus_C_o200k": -d, "cue": cue, "neutral": best})
        for cond, text in texts.items():
            rows.append(dict(prompt_id=p["id"], split=p["split"], task=p["task"],
                             cue_type=p["cue_type"], condition=cond, text=text,
                             max_completion_tokens=CAP if cond == "K" else 1024,
                             neutral_phrase=best if cond == "C" else None,
                             o200k_tokens=ntok(text), cl100k_tokens=len(CL100K.encode(text))))
        if (i + 1) % 20 == 0:
            print(f"  prepared {i + 1}/{len(data['prompts'])}", flush=True)
    with open(ROOT / "data" / "conditions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    fin = [r for r in rows if r["split"] == "final"]
    by_cond = {c: round(sum(r["o200k_tokens"] for r in fin if r["condition"] == c)
                        / sum(1 for r in fin if r["condition"] == c), 1)
               for c in ["U", "P", "S", "A", "B", "C"]}
    tcr = {c: round(1 - sum(r["cl100k_tokens"] for r in fin if r["condition"] == c)
                    / sum(r["cl100k_tokens"] for r in fin if r["condition"] == "U"), 3)
           for c in ["P", "S", "A", "B", "C"]}
    report = {"n_prompts": len(data["prompts"]), "rate": RATE, "cap": CAP,
              "checks_all_prompts": dict(checks),
              "B_vs_C_o200k_mismatches": mismatch,
              "final_mean_o200k_by_condition": by_cond,
              "final_token_reduction_vs_U_cl100k": tcr,
              "neutral_phrase_use": dict(Counter(r["neutral_phrase"] for r in fin if r["condition"] == "C"))}
    (ROOT / "results" / "condition_checks.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
