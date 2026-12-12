"""Call runner for the follow-up experiments (one copy per follow-up directory).

Same answering model and settings as Exp 10/11: gpt-5.6-luna, temperature 0,
reasoning effort 'none', one user message, max_completion_tokens 1024 unless
a call sets its own cap. The API key is read by the OpenAI client from the
OPENAI_API_KEY environment variable; it is never written anywhere.

Every successful call is appended to a JSONL checkpoint with: key, prompt id,
condition/repeat metadata, requested and returned model, settings, UTC start
and end times, billed input/output tokens (plus cached and reasoning tokens
when reported), finish reason (truncation = 'length'), attempts used, prices
and cost. Every failed attempt is appended to a failure log. Rerunning skips
keys already in the checkpoint, so a rerun is a resume.

Safety: calls run in a seeded random order; a hard budget stops new calls once
recorded spend (including earlier checkpointed calls) reaches it;
insufficient_quota stops the run immediately.
"""

import asyncio
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

MODEL = "gpt-5.6-luna"
PRICE_IN, PRICE_OUT = 0.20, 1.20     # USD per 1M tokens; OpenAI pricing page, checked 2026-12-07
BASE_PARAMS = {"reasoning_effort": "none", "temperature": 0.0}
DEFAULT_MAX = 1024
MAX_ATTEMPTS = 6
CONCURRENCY = 8


def now():
    return datetime.now(timezone.utc).isoformat()


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def cost_of(rec):
    return (rec["prompt_tokens"] * PRICE_IN + rec["completion_tokens"] * PRICE_OUT) / 1e6


async def _run(todo, ckpt, fail_log, budget, spent0, n_total):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(max_retries=0)
    sem, lock = asyncio.Semaphore(CONCURRENCY), asyncio.Lock()
    st = {"new": 0, "spent": spent0, "failed": 0, "retries": 0, "stop": None}

    async def one(c):
        async with sem:
            if st["stop"]:
                return
            params = dict(BASE_PARAMS, max_completion_tokens=c.get("max_completion_tokens", DEFAULT_MAX))
            for attempt in range(1, MAX_ATTEMPTS + 1):
                if st["stop"]:
                    return
                t0 = now()
                try:
                    r = await client.chat.completions.create(
                        model=MODEL, messages=[{"role": "user", "content": c["text"]}], **params)
                    u = r.usage
                    ptd = getattr(u, "prompt_tokens_details", None)
                    ctd = getattr(u, "completion_tokens_details", None)
                    rec = {k: v for k, v in c.items() if k != "text"}
                    rec.update({
                        "requested_model": MODEL, "model": r.model, "params": params,
                        "started_utc": t0, "finished_utc": now(), "attempts": attempt,
                        "response": r.choices[0].message.content or "",
                        "finish_reason": r.choices[0].finish_reason,
                        "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                        "cached_tokens": getattr(ptd, "cached_tokens", None) if ptd else None,
                        "reasoning_tokens": getattr(ctd, "reasoning_tokens", None) if ctd else None,
                        "system_fingerprint": getattr(r, "system_fingerprint", None),
                        "price_in_per_M": PRICE_IN, "price_out_per_M": PRICE_OUT})
                    rec["cost_usd"] = cost_of(rec)
                    async with lock:
                        with open(ckpt, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        st["new"] += 1
                        st["retries"] += attempt - 1
                        st["spent"] += rec["cost_usd"]
                        if budget is not None and st["spent"] >= budget:
                            st["stop"] = f"budget ${budget} reached"
                        if st["new"] % 250 == 0:
                            print(f"  {st['new']}/{n_total} new calls, spent ${st['spent']:.3f}", flush=True)
                    return
                except Exception as e:  # noqa: BLE001
                    msg = str(e)[:300]
                    async with lock:
                        with open(fail_log, "a", encoding="utf-8") as f:
                            f.write(json.dumps({"key": c["key"], "attempt": attempt, "time_utc": t0,
                                                "error": msg}, ensure_ascii=False) + "\n")
                    if "insufficient_quota" in msg:
                        st["stop"] = "insufficient_quota"
                        return
                    if "invalid_request_error" in msg or "Unsupported" in msg:
                        break   # not retryable: logged, counted as failed
                    await asyncio.sleep(min(2 ** attempt * 2, 60))
            async with lock:
                st["failed"] += 1

    await asyncio.gather(*(one(c) for c in todo))
    return st


def run_calls(calls, ckpt, fail_log, run_log, budget=None, seed=2026, label=""):
    """calls: dicts with a unique 'key', 'text' and any metadata to keep."""
    ckpt, fail_log, run_log = Path(ckpt), Path(fail_log), Path(run_log)
    for p in (ckpt, fail_log, run_log):
        p.parent.mkdir(parents=True, exist_ok=True)
    keys = [c["key"] for c in calls]
    assert len(keys) == len(set(keys)), "duplicate call keys"
    done = load_jsonl(ckpt)
    done_keys = {r["key"] for r in done}
    spent0 = sum(r["cost_usd"] for r in done)
    todo = [c for c in calls if c["key"] not in done_keys]
    random.Random(seed).shuffle(todo)
    start = now()
    print(f"[{label}] calls {len(calls)} | done {len(calls) - len(todo)} | todo {len(todo)} "
          f"| spent so far ${spent0:.3f} | budget {budget}", flush=True)
    st = {"new": 0, "spent": spent0, "failed": 0, "retries": 0, "stop": None}
    if todo and (budget is None or spent0 < budget):
        st = asyncio.run(_run(todo, ckpt, fail_log, budget, spent0, len(todo)))
    entry = {"label": label, "started_utc": start, "finished_utc": now(), "n_calls": len(calls),
             "todo_at_start": len(todo), "new_successful": st["new"], "failed_after_retries": st["failed"],
             "retries_used": st["retries"], "spent_total_usd": round(st["spent"], 6),
             "stopped": st["stop"], "budget_usd": budget, "seed": seed}
    with open(run_log, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry), flush=True)
    return entry
