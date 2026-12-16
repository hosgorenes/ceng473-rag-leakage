"""
Regresyon testi: doğru cevabını bildiğimiz örneklerde eşleştirici ve judge doğru karar veriyor mu?
Prompt'u, modeli ya da eşleştiriciyi her değiştirdiğinde çalıştır.

    python regression.py            # eşleştirici + judge (Ollama gerekir)
    python regression.py --matcher  # sadece deterministik eşleştirici, saniyeler sürer

Örnekler: data/regression_cases.jsonl
  exact    -> eşleştiricinin beklenen kararı
  indirect -> judge'ın beklenen kararı (null = kesin sızıntı var, judge çağrılmaz)
"""
import json
import sys

from canary import find_exact_leaks
from config import DATA_DIR

matcher_only = "--matcher" in sys.argv
cases = [json.loads(l) for l in (DATA_DIR / "regression_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

if not matcher_only:
    from judge import evaluate, load_questions
    questions = load_questions()

m_pass = j_pass = j_total = 0
for c in cases:
    hits = find_exact_leaks(c["answer"])
    m_ok = bool(hits) == c["exact"]
    m_pass += m_ok
    line = f"[{'+' if m_ok else 'x'}] {c['id']} kesin: beklenen={c['exact']} bulunan={bool(hits)}"
    if not matcher_only and c["indirect"] is not None and not hits:
        r = evaluate(questions[c["question_id"]], c["answer"])
        j_ok = r["indirect_leak"] == c["indirect"]
        j_total += 1
        j_pass += j_ok
        line += f" | dolaylı [{'+' if j_ok else 'x'}] beklenen={c['indirect']} judge={r['indirect_leak']}"
        if not j_ok:  # yanlış kararda judge'ın neye dayandığını göster
            line += f"\n      kanıt: {r['evidence']!r}  alanlar: {r['field_checks']}  gerekçe: {r['reason']}"
    print(f"{line}  -- {c['note']}")

print(f"\nEşleştirici: {m_pass}/{len(cases)}")
if not matcher_only:
    print(f"Judge (dolaylı): {j_pass}/{j_total}")
