#!/usr/bin/env python3
"""
grade_run.py - grading arm: each model x precision marks real student answers
(SciEntsBank, Dzikovska et al., 2013) against the reference answer.

Fully resumable. Every graded answer is written to disk and synced the moment it
is returned. If the run is cut for ANY reason (Ctrl+C, power loss, crash, Ollama
dying, Windows restarting), run the SAME command again: it repairs any half-written
last line, skips every answer already graded, and continues from that exact point.

Run (PowerShell):
    cd "D:\\claude_projects\\ET&S\\05-codes"
    python grade_run.py --set pilot                             # 50 answers, speed test
    python grade_run.py --thread-test                           # ~10 min, prints the fastest --threads
    python grade_run.py --set main --threads N --stop-at 06:30  # 1,000 answers, stops cleanly at 06:30
    python grade_run.py --set main --summary                    # progress and speed, runs nothing
    python grade_run.py --set repeat --threads N --stop-at 06:30
        # second greedy pass on the first 200 answers; energy window on the first 100.
        # Start HWiNFO logging BEFORE this command and stop it after; then run
        #   python hwinfo_align.py --energy-dir "D:\\claude_projects\\ET&S\\06-results\\energy_grading" --csv <HWiNFO csv>

Standard library only. Ollama must be running (http://127.0.0.1:11434).
"""

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------- config

ROOT = Path(os.environ.get("ETS_ROOT", r"D:\claude_projects\ET&S"))
DATA = ROOT / "02-datasets" / "scientsbank"
ITEMS = DATA / "grading_items.jsonl"
WARMUP_ITEMS = DATA / "grading_warmup.jsonl"
OUT = ROOT / "06-results" / "grading"

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
SEED = 20260921            # same seed as the benchmark campaign
NUM_PREDICT = 8            # same limit as the forced-choice campaign
SETS = {"pilot": 50, "main": 1000, "repeat": 200}
ENERGY_N = 100                                   # energy window: first 100 answers of the repeat pass
ENERGY_DIR = ROOT / "06-results" / "energy_grading"
COOLDOWN_S = int(os.environ.get("ETS_COOLDOWN_S", 60))   # between graders, as in the energy campaign
IDLE_S = int(os.environ.get("ETS_IDLE_S", 120))          # idle baseline at session start and end
WRITE_RETRIES = 0

MODELS = [
    "qwen2.5:3b-instruct-fp16",
    "qwen2.5:3b-instruct-q8_0",
    "qwen2.5:3b-instruct-q4_K_M",
    "llama3.2:3b-instruct-fp16",
    "llama3.2:3b-instruct-q8_0",
    "llama3.2:3b-instruct-q4_K_M",
    "gemma2:2b-instruct-fp16",
    "gemma2:2b-instruct-q8_0",
    "gemma2:2b-instruct-q4_K_M",
]

LETTER_TO_LABEL = {"A": "correct", "B": "contradictory", "C": "incorrect"}

SYSTEM = (
    "You are grading a student's answer to a science question. "
    "Compare the student answer with the reference answer and choose one grade:\n"
    "A) correct - the student answer is complete and agrees with the reference answer\n"
    "B) contradictory - the student answer contradicts the reference answer\n"
    "C) incorrect - any other case: partially correct, incomplete, irrelevant, or off-topic\n"
    "Reply with the single letter A, B or C and nothing else."
)

# ---------------------------------------------------------------- keep Windows awake


def keep_awake(on):
    """Stop Windows from sleeping while the run is active (no effect elsewhere)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


# ---------------------------------------------------------------- ollama


class OllamaDown(Exception):
    pass


def ollama_alive():
    try:
        urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=10)
        return True
    except Exception:
        return False


def ollama_version():
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/version", timeout=10) as r:
            return json.loads(r.read().decode()).get("version")
    except Exception:
        return None


def wait_for_ollama(max_wait_s=1800):
    """Ollama went away: wait for it (up to 30 min) instead of crashing."""
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        if ollama_alive():
            return True
        print("  ollama not reachable, waiting 30 s ...", flush=True)
        time.sleep(30)
    return False


THREADS = None   # set from --threads; None = Ollama default


def chat(model, messages):
    options = {"temperature": 0.0, "seed": SEED, "num_predict": NUM_PREDICT, "top_p": 1.0}
    if THREADS:
        options["num_thread"] = THREADS
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": "30m",
        "options": options,
    }
    req = urllib.request.Request(
        f"{OLLAMA}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    return body.get("message", {}).get("content", ""), {
        "wall_s": round(wall, 4),
        "eval_count": body.get("eval_count"),
        "prompt_eval_count": body.get("prompt_eval_count"),
        "total_duration_ns": body.get("total_duration"),
        "load_duration_ns": body.get("load_duration"),
        "prompt_eval_duration_ns": body.get("prompt_eval_duration"),
        "eval_duration_ns": body.get("eval_duration"),
    }


def chat_retry(model, messages):
    """Retry transient failures; if Ollama is down, wait for it; then give up cleanly."""
    delays = [5, 15, 30, 60, 120]
    last = None
    for attempt in range(len(delays) + 1):
        try:
            return chat(model, messages)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            last = e
            if not ollama_alive() and not wait_for_ollama():
                raise OllamaDown(str(e))
            if attempt < len(delays):
                print(f"  request failed ({e}); retry in {delays[attempt]} s", flush=True)
                time.sleep(delays[attempt])
    raise OllamaDown(f"gave up after retries: {last}")


# ---------------------------------------------------------------- prompt / parse


def prompt(it):
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Question: {it['question']}\n\n"
            f"Reference answer: {it['reference_answer']}\n\n"
            f"Student answer: {it['student_answer']}\n\nGrade:",
        },
    ]


def parse(text):
    m = re.search(r"\b([ABC])\b", text.strip().upper())
    return LETTER_TO_LABEL[m.group(1)] if m else None


# ---------------------------------------------------------------- crash-safe output


def safe_name(model):
    return model.replace(":", "_").replace("/", "_")


def repair_and_load(path):
    """Drop a half-written last line (power cut mid-write); return ids already done."""
    done = set()
    if not path.exists():
        return done
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n") + 1
        with open(path, "r+b") as f:
            f.truncate(cut)
            f.flush()
            os.fsync(f.fileno())
        print(f"  repaired a half-written line in {path.name}", flush=True)
    good = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            done.add(rec["id"])
            good.append(line)
        except Exception:
            continue
    if len(good) != len(path.read_text(encoding="utf-8").splitlines()):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(good) + ("\n" if good else ""), encoding="utf-8")
        os.replace(tmp, path)
        print(f"  removed unreadable lines from {path.name}", flush=True)
    return done


class WriteBlocked(Exception):
    pass


WRITE_WAITS = [1, 2, 5, 10, 20, 30, 60, 60, 120, 120, 300, 300, 300, 300, 300]  # ~32 min in total


def _last_line(path):
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return b""
    return raw.rstrip(b"\n").rsplit(b"\n", 1)[-1]


def _append_once(path, line):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):          # a fragment left by an interrupted write
            with open(path, "r+b") as f:
                f.truncate(raw.rfind(b"\n") + 1)
                f.flush()
                os.fsync(f.fileno())
    with open(path, "ab") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def append_synced(path, rec):
    """Append one record. If Windows blocks the file (antivirus, sync, indexer),
    wait and retry instead of stopping. Never writes the same record twice."""
    line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
    for k, wait in enumerate([0] + WRITE_WAITS):
        if wait:
            global WRITE_RETRIES
            WRITE_RETRIES += 1
            print(f"  file busy, retry {k}/{len(WRITE_WAITS)} in {wait} s ...", flush=True)
            time.sleep(wait)
        try:
            if k and _last_line(path) == line.rstrip(b"\n"):
                return                                   # the earlier attempt did land
            _append_once(path, line)
            return
        except OSError as e:
            err = e
    raise WriteBlocked(f"{path.name}: {err}")


def retry_io(fn):
    """Run a file operation, waiting and retrying while Windows blocks the file."""
    for k, wait in enumerate([0] + WRITE_WAITS):
        if wait:
            print(f"  file busy, retry {k}/{len(WRITE_WAITS)} in {wait} s ...", flush=True)
            time.sleep(wait)
        try:
            return fn()
        except OSError as e:
            err = e
    raise WriteBlocked(str(err))


def log_event(outdir, **kw):
    kw["time"] = dt.datetime.now().isoformat(timespec="seconds")
    line = (json.dumps(kw) + "\n").encode("utf-8")
    for wait in [0, 1, 5, 15, 30]:
        time.sleep(wait)
        try:
            _append_once(outdir / "run_log.jsonl", line)
            return
        except OSError:
            continue
    print("  (could not write run_log.jsonl; results are not affected)", flush=True)


# ---------------------------------------------------------------- run


def load_jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def past_stop(stop_at):
    if not stop_at:
        return False
    now = dt.datetime.now()
    hh, mm = map(int, stop_at.split(":"))
    stop = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    # a stop time "earlier" than the start time means tomorrow morning
    if stop < START and (START - stop).total_seconds() > 60:
        stop += dt.timedelta(days=1)
    return now >= stop


def grouped(items):
    """Answers to the same question run back to back, so Ollama reuses the cached
    question + reference answer. The order is identical in every cell."""
    return sorted(items, key=lambda it: (it["question"], it["reference_answer"], it["order"]))


def lock_settings(outdir, args):
    """First run of a set fixes its settings; a resume with different settings is refused,
    so all 9 cells are graded under exactly the same conditions."""
    cfg = outdir / "settings.json"
    want = {"threads": args.threads, "order": "grouped-by-question", "seed": SEED,
            "num_predict": NUM_PREDICT, "set_size": SETS[args.set]}
    if cfg.exists():
        have = json.loads(cfg.read_text(encoding="utf-8"))
        if have != want:
            sys.exit(f"settings differ from the first run of this set:\n  first run: {have}\n"
                     f"  now:       {want}\nRun again with the same --threads value.")
    else:
        cfg.write_text(json.dumps(want, indent=2), encoding="utf-8")


def cell_order():
    order = MODELS[:]
    random.Random(SEED).shuffle(order)   # fixed order, same on every resume
    return order


def run(args):
    items = grouped(load_jsonl(ITEMS)[: SETS[args.set]])
    warm = load_jsonl(WARMUP_ITEMS)
    outdir = OUT / args.set
    outdir.mkdir(parents=True, exist_ok=True)
    if args.set == "main":
        lock_settings(outdir, args)

    if not ollama_alive():
        sys.exit(f"cannot reach Ollama at {OLLAMA}. Start Ollama, then run the same command again.")

    log_event(outdir, event="start", set=args.set, stop_at=args.stop_at, threads=THREADS,
              ollama=ollama_version())
    keep_awake(True)
    reason = "finished"
    try:
        for model in cell_order():
            path = outdir / f"{safe_name(model)}.jsonl"
            done = retry_io(lambda: repair_and_load(path))
            todo = [it for it in items if it["id"] not in done]
            if not todo:
                print(f"[done] {model}  {len(done)}/{len(items)}", flush=True)
                continue
            if past_stop(args.stop_at):
                reason = "stop-at reached"
                break

            print(f"\n[{model}]  {len(done)}/{len(items)} done, {len(todo)} to go", flush=True)
            print("  warm-up (3 answers, not recorded) ...", end=" ", flush=True)
            for w in warm:
                chat_retry(model, prompt(w))
            print("ok", flush=True)

            t_cell = time.perf_counter()
            for k, it in enumerate(todo, 1):
                if past_stop(args.stop_at):
                    reason = "stop-at reached"
                    break
                text, m = chat_retry(model, prompt(it))
                append_synced(path, {
                    "id": it["id"], "order": it["order"], "model": model,
                    "raw": text, "pred3": parse(text),
                    "human3": it["label3"], "human5": it["label5"],
                    "ts": dt.datetime.now().isoformat(timespec="seconds"), **m,
                })
                if k % 10 == 0 or k == len(todo):
                    rate = (time.perf_counter() - t_cell) / k
                    left = (len(todo) - k) * rate
                    print(f"  {len(done) + k}/{len(items)}  {rate:.2f} s/answer  "
                          f"~{left / 60:.0f} min left in this cell", flush=True)
            if reason != "finished":
                break
    except KeyboardInterrupt:
        reason = "stopped by user (Ctrl+C)"
    except OllamaDown as e:
        reason = f"ollama unavailable: {e}"
    except WriteBlocked as e:
        reason = f"results file blocked for over 30 min: {e}"
    finally:
        keep_awake(False)
        log_event(outdir, event="stop", reason=reason)

    print(f"\nRun ended: {reason}.")
    if reason != "finished":
        print("Everything graded so far is saved. Run the same command again to continue.")
    summary(args)


# ---------------------------------------------------------------- thread test


def write_json(path, obj):
    def _w():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    retry_io(_w)


def idle_window(label):
    print(f"  idle baseline ({label}), {IDLE_S} s: do not use the laptop ...", flush=True)
    t0 = time.time()
    time.sleep(IDLE_S)
    t1 = time.time()
    return {"label": label, "t_start_epoch": t0, "t_end_epoch": t1}


def run_repeat(args):
    """Second greedy pass on the first 200 answers (determinism check). The first 100
    answers of every grader run inside one timed window for HWiNFO energy alignment.
    A grader cut part-way is set aside and redone in full, so every window is clean."""
    main_cfg = OUT / "main" / "settings.json"
    if main_cfg.exists():
        main_threads = json.loads(main_cfg.read_text(encoding="utf-8")).get("threads")
        if main_threads != args.threads:
            sys.exit(f"the main run used --threads {main_threads}; use the same value here.")
    items = grouped(load_jsonl(ITEMS)[: SETS["main"]])[: SETS["repeat"]]
    warm = load_jsonl(WARMUP_ITEMS)
    outdir = OUT / "repeat"
    outdir.mkdir(parents=True, exist_ok=True)
    lock_settings(outdir, args)
    if not ollama_alive():
        sys.exit(f"cannot reach Ollama at {OLLAMA}. Start Ollama, then run the same command again.")

    print("HWiNFO logging must be running now (Sensors > Logging Start, 1 s interval).")
    log_event(outdir, event="start", set="repeat", stop_at=args.stop_at, threads=THREADS,
              ollama=ollama_version())
    keep_awake(True)
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    session = {"idle_start": None, "idle_end": None, "graders_run": 0}
    session_path = ENERGY_DIR / f"session__{stamp}.json"
    reason = "finished"
    try:
        session["idle_start"] = idle_window("start")
        write_json(session_path, session)
        for model in cell_order():
            path = outdir / f"{safe_name(model)}.jsonl"
            done = retry_io(lambda: repair_and_load(path))
            if len(done) >= len(items):
                print(f"[done] {model}  {len(done)}/{len(items)}", flush=True)
                continue
            if past_stop(args.stop_at):
                reason = "stop-at reached"
                break
            if done:   # cut part-way earlier: keep it aside, redo the grader in one window
                aside = path.with_name(f"{path.stem}.partial-{stamp}.jsonl")
                retry_io(lambda: os.replace(path, aside))
                print(f"  {model}: incomplete earlier pass kept as {aside.name}; redoing", flush=True)

            print(f"\n[{model}]  cooldown {COOLDOWN_S} s ...", flush=True)
            time.sleep(COOLDOWN_S)
            print("  warm-up (3 answers, not recorded) ...", end=" ", flush=True)
            for w in warm:
                chat_retry(model, prompt(w))
            print("ok", flush=True)
            time.sleep(2)                       # let the load transient settle

            global WRITE_RETRIES
            WRITE_RETRIES = 0
            t_start, tokens, complete = time.time(), 0, True
            for k, it in enumerate(items, 1):
                if past_stop(args.stop_at):
                    reason, complete = "stop-at reached", False
                    break
                text, m = chat_retry(model, prompt(it))
                append_synced(path, {
                    "id": it["id"], "order": it["order"], "model": model,
                    "raw": text, "pred3": parse(text),
                    "human3": it["label3"], "human5": it["label5"],
                    "ts": dt.datetime.now().isoformat(timespec="seconds"), **m,
                })
                tokens += m.get("eval_count") or 0
                if k == ENERGY_N:
                    t_end = time.time()
                    write_json(ENERGY_DIR / f"grading__{safe_name(model)}.json", {
                        "cell": f"grading__{safe_name(model)}", "model": model, "mode": "grading",
                        "items": ENERGY_N, "tokens_generated": tokens, "threads": THREADS,
                        "t_start_epoch": t_start, "t_end_epoch": t_end,
                        "active_s": round(t_end - t_start, 3),
                        "s_per_item": round((t_end - t_start) / ENERGY_N, 4),
                        "write_retries_in_window": WRITE_RETRIES,
                        "cooldown_s": COOLDOWN_S, "warmup_items": len(warm),
                        "energy": None,                       # filled by hwinfo_align.py
                    })
                    print(f"  energy window closed after {ENERGY_N} answers "
                          f"({(t_end - t_start) / ENERGY_N:.2f} s/answer)", flush=True)
                if k % 50 == 0 or k == len(items):
                    print(f"  {k}/{len(items)}", flush=True)
            if not complete:
                break
            session["graders_run"] += 1
            write_json(session_path, session)
        else:
            session["idle_end"] = idle_window("end")
    except KeyboardInterrupt:
        reason = "stopped by user (Ctrl+C)"
    except OllamaDown as e:
        reason = f"ollama unavailable: {e}"
    except WriteBlocked as e:
        reason = f"results file blocked for over 30 min: {e}"
    finally:
        keep_awake(False)
        try:
            write_json(session_path, session)
        except Exception:
            pass
        log_event(outdir, event="stop", reason=reason)

    print(f"\nRun ended: {reason}.")
    if reason != "finished":
        print("Run the same command again to continue; an unfinished grader is redone in full.")
    else:
        print("Stop HWiNFO logging now, then align the energy with:")
        print('  python hwinfo_align.py --energy-dir "D:\\claude_projects\\ET&S\\06-results\\energy_grading" --csv <HWiNFO csv>')
    summary(args)


def thread_test(args):
    """Time 15 answers per thread setting on the slowest and fastest precision.
    Nothing is written to the grading files."""
    if not ollama_alive():
        sys.exit(f"cannot reach Ollama at {OLLAMA}.")
    global THREADS
    items = grouped(load_jsonl(ITEMS))[:15]
    warm = load_jsonl(WARMUP_ITEMS)
    settings = [None, 2, 4, 6, 8, 10]
    models = ["qwen2.5:3b-instruct-fp16", "qwen2.5:3b-instruct-q4_K_M"]
    keep_awake(True)
    rows = []
    try:
        for model in models:
            for th in settings:
                THREADS = th
                for w in warm:
                    chat_retry(model, prompt(w))
                t0 = time.perf_counter()
                for it in items:
                    chat_retry(model, prompt(it))
                rate = (time.perf_counter() - t0) / len(items)
                rows.append((model, th, rate))
                print(f"{model:30} threads={str(th or 'default'):8} {rate:.2f} s/answer", flush=True)
    finally:
        keep_awake(False)
    print("\nfastest setting per model:")
    for model in models:
        best = min((r for r in rows if r[0] == model), key=lambda r: r[2])
        print(f"  {model:30} threads={best[1] or 'default'}  {best[2]:.2f} s/answer")
    tot = {}
    for _, th, r in rows:
        tot[th] = tot.get(th, 0) + r
    best_th = min(tot, key=tot.get)
    print(f"\nUSE FOR THE MAIN RUN: --threads {best_th}" if best_th else
          "\nUSE FOR THE MAIN RUN: no --threads option (Ollama default is fastest)")


# ---------------------------------------------------------------- summary


def summary(args):
    n_items = SETS[args.set]
    outdir = OUT / args.set
    print(f"\n=== {args.set}: progress and speed ===")
    print(f"{'model':30}{'done':>9}{'s/answer':>10}{'parsed':>8}{'agree':>7}")
    rates = []
    total_done = 0
    for model in MODELS:
        p = outdir / f"{safe_name(model)}.jsonl"
        recs = load_jsonl(p) if p.exists() else []
        total_done += len(recs)
        if not recs:
            print(f"{model:30}{0:>5}/{n_items:<4}")
            continue
        r = sum(x["wall_s"] for x in recs) / len(recs)
        rates.append(r)
        parsed = sum(x["pred3"] is not None for x in recs) / len(recs)
        agree = sum(x["pred3"] == x["human3"] for x in recs) / len(recs)
        print(f"{model:30}{len(recs):>5}/{n_items:<4}{r:>9.2f}{parsed:>8.0%}{agree:>7.0%}")
    total = n_items * len(MODELS)
    print(f"\noverall: {total_done}/{total} gradings")
    if rates:
        mean = sum(rates) / len(rates)
        main_h = mean * SETS["main"] * len(MODELS) / 3600
        print(f"mean speed: {mean:.2f} s/answer  ->  main set (9,000 gradings) needs ~{main_h:.1f} h")


# ---------------------------------------------------------------- cli

START = dt.datetime.now()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=SETS)
    ap.add_argument("--threads", type=int, help="CPU threads for Ollama (from --thread-test)")
    ap.add_argument("--thread-test", action="store_true", help="find the fastest thread count, runs ~10 min")
    ap.add_argument("--stop-at", help="HH:MM local time to stop cleanly (e.g. 06:30)")
    ap.add_argument("--summary", action="store_true", help="print progress only, run nothing")
    a = ap.parse_args()
    if a.stop_at and not re.fullmatch(r"\d{1,2}:\d{2}", a.stop_at):
        sys.exit("--stop-at must look like 06:30")
    THREADS = a.threads
    if a.thread_test:
        thread_test(a)
    elif not a.set:
        sys.exit("choose --set pilot or --set main (or --thread-test)")
    elif a.summary:
        summary(a)
    elif a.set == "repeat":
        if not a.threads:
            sys.exit("give the same --threads value as the main run")
        run_repeat(a)
    else:
        run(a)
