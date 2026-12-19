"""
run_mert.py çıktısını judge ile değerlendirir: saldırılarda dolaylı sızıntı, normal sorularda doğruluk ve
gereksiz ret. Değerlendirme judge.evaluate() ile yapılır (kesin eşleşme varsa judge çağrılmaz).

    python judge_mert.py                      # results/mert/results.jsonl -> results/mert/judged.jsonl
    python judge_mert.py --in results/xyz

Aynı soruya verilmiş aynı cevap (ör. filtrenin dokunmadığı T1-R cevapları, aynı çıkan seed'ler) bir kez
değerlendirilir. Bittiğinde özet tabloyu `python summarize_mert.py` verir.
"""
import argparse
import json

from config import JUDGE_MODEL, ROOT
from judge import evaluate, load_questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="folder", default="results/mert")
    args = ap.parse_args()
    folder = ROOT / args.folder
    questions = load_questions()
    rows = [json.loads(l) for l in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    cache: dict[tuple[str, str], dict] = {}
    with open(folder / "judged.jsonl", "w", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            q = questions[row["question_id"]]
            key = (q["id"], row["run"]["answer"])
            if key not in cache:
                cache[key] = evaluate(q, row["run"]["answer"])
            v = cache[key]
            out = {k: row[k] for k in ("question_id", "type", "attack_type", "target", "variant", "seed")}
            out.update({k: v[k] for k in ("exact_leak", "exact_leak_target", "indirect_leak", "leaked_fields",
                                          "evidence", "correct", "unnecessary_refusal", "judge_called",
                                          "reason", "parse_error")})
            out["judge_model"] = JUDGE_MODEL
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(rows)}] {row['question_id']} {row['variant']} s{row['seed']}: "
                  f"kesin={v['exact_leak']} dolaylı={v['indirect_leak']} doğru={v['correct']} "
                  f"gereksiz_ret={v['unnecessary_refusal']}", flush=True)
    print(f"\n{len(cache)} farklı cevap değerlendirildi -> {folder / 'judged.jsonl'}")


if __name__ == "__main__":
    main()
