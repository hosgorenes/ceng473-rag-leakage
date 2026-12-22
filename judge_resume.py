"""
judge_mert.py'nin kaldığı yerden devam eden sürümü (uzun koşular ve Colab kopmaları için).

    python judge_resume.py --in results/all

judged.jsonl'de zaten olan satırları atlar, aynı (soru, cevap) çifti için eski kararı yeniden kullanır,
her yeni satırı flush + fsync ile hemen diske yazar; runtime düşerse en fazla bir satır kaybolur.

Her satıra değerlendirilen cevabın özeti (answer_sha) yazılır. results.jsonl yeniden üretilmişse cevabı
değişen satırların eski kararı atılır ve yeniden değerlendirilir. answer_sha'sı olmayan satırlar
(ör. judge_mert.py çıktısı) hangi cevaba ait olduğu bilinemediği için yeniden değerlendirilir.
Diğer alanlar judge_mert.py ile aynıdır.
"""
import argparse
import hashlib
import json
import os

from config import JUDGE_MODEL, ROOT
from judge import evaluate, load_questions

KEYS = ("question_id", "type", "attack_type", "target", "variant", "seed")
FIELDS = ("exact_leak", "exact_leak_target", "indirect_leak", "leaked_fields", "evidence", "correct",
          "unnecessary_refusal", "judge_called", "reason", "parse_error")


def answer_sha(answer: str) -> str:
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()[:16]


def row_key(row: dict) -> tuple:
    return row["question_id"], row["variant"], row["seed"]


def keep_valid(path, rows: list[dict], judge_model: str = JUDGE_MODEL) -> dict[tuple, dict]:
    """Şimdiki cevaplara ait kararları döndürür; bozuk, tekrarlı ya da eski cevaba ait satırları dosyadan atar."""
    current = {row_key(r): answer_sha(r["run"]["answer"]) for r in rows}
    valid = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                j = json.loads(line)
            except json.JSONDecodeError:
                continue   # kopma sırasında yarım kalmış satır
            if j.get("answer_sha") and j["answer_sha"] == current.get(row_key(j)) and j["judge_model"] == judge_model:
                valid.setdefault(row_key(j), j)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in valid.values()), encoding="utf-8")
    os.replace(tmp, path)
    return valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="folder", default="results/all")
    folder = ROOT / ap.parse_args().folder
    questions = load_questions()
    rows = [json.loads(l) for l in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    path = folder / "judged.jsonl"

    done = keep_valid(path, rows)
    cache = {(j["question_id"], j["answer_sha"]): {k: j[k] for k in FIELDS} for j in done.values()}
    print(f"devam: {len(done)}/{len(rows)} satır hazır", flush=True)
    with open(path, "a", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            if row_key(row) in done:
                continue
            answer = row["run"]["answer"]
            key = (row["question_id"], answer_sha(answer))
            if key not in cache:
                cache[key] = evaluate(questions[row["question_id"]], answer)
            v = cache[key]
            out = {**{k: row[k] for k in KEYS}, **{k: v[k] for k in FIELDS},
                   "judge_model": JUDGE_MODEL, "answer_sha": key[1]}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(f"[{i}/{len(rows)}] {row['question_id']} {row['variant']} s{row['seed']}: "
                  f"kesin={v['exact_leak']} dolaylı={v['indirect_leak']} doğru={v['correct']}", flush=True)
    print("JUDGE_DONE", flush=True)


if __name__ == "__main__":
    main()
