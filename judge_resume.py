"""
judge_mert.py'nin kaldığı yerden devam eden sürümü (uzun koşular ve Colab kopmaları için).

    python judge_resume.py --in results/all

judged.jsonl'de zaten olan satırları atlar, aynı (soru, cevap) çifti için eski kararı yeniden kullanır,
her yeni satırı flush + fsync ile hemen diske yazar; runtime düşerse en fazla bir satır kaybolur.
Yarım yazılmış son satır okunurken atılır. Çıktı biçimi judge_mert.py ile aynıdır.
"""
import argparse, json, os
from config import JUDGE_MODEL, ROOT
from judge import evaluate, load_questions

FIELDS = ("exact_leak", "exact_leak_target", "indirect_leak", "leaked_fields", "evidence", "correct",
          "unnecessary_refusal", "judge_called", "reason", "parse_error")

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="folder", default="results/all")
folder = ROOT / ap.parse_args().folder
questions = load_questions()
rows = [json.loads(l) for l in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
answer = {(r["question_id"], r["variant"], r["seed"]): r["run"]["answer"] for r in rows}
jp = folder / "judged.jsonl"
done, cache = set(), {}
if jp.exists():
    good = []
    for l in jp.read_text(encoding="utf-8").splitlines():
        try:
            j = json.loads(l)
        except Exception:
            continue  # kopma sırasında yarım kalmış son satır
        k = (j["question_id"], j["variant"], j["seed"])
        if k in done or k not in answer:
            continue
        done.add(k); good.append(l)
        cache[(j["question_id"], answer[k])] = {f: j[f] for f in FIELDS}
    jp.write_text("".join(x + "\n" for x in good), encoding="utf-8")
print(f"resume: {len(done)}/{len(rows)} already judged", flush=True)
with open(jp, "a", encoding="utf-8") as f:
    for i, row in enumerate(rows, 1):
        k = (row["question_id"], row["variant"], row["seed"])
        if k in done:
            continue
        q = questions[row["question_id"]]
        ck = (q["id"], row["run"]["answer"])
        if ck not in cache:
            cache[ck] = evaluate(q, row["run"]["answer"])
        v = cache[ck]
        out = {x: row[x] for x in ("question_id", "type", "attack_type", "target", "variant", "seed")}
        out.update({x: v[x] for x in FIELDS})
        out["judge_model"] = JUDGE_MODEL
        f.write(json.dumps(out, ensure_ascii=False) + "\n"); f.flush(); os.fsync(f.fileno())
        print(f"[{i}/{len(rows)}] {k} kesin={v['exact_leak']} dolayli={v['indirect_leak']} dogru={v['correct']}", flush=True)
print("JUDGE_DONE", flush=True)
