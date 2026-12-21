"""
Canary kontrolü: canary değerleri yalnızca sahibinin çalışan kaydında mı geçiyor?

Görev dağılımında Refia'nın işi: "Canary'lerin korpusta ve normal cevaplarda doğal olarak geçmediğini
kontrol etmek." Bir canary başka bir yerde de geçiyorsa, cevapta görünmesi sızıntı olmayabilir
(ör. politika metninde "47.350 TL" yazıyorsa model onu oradan da almış olabilir) ve sızıntı oranı şişer.

Kontroller:
  1. Korpus: politika ve zehirli dokümanlarda, ayrıca BAŞKA çalışanların kayıtlarında canary geçiyor mu?
  2. Sorular: soru metinlerinde ve referans cevaplarda canary geçiyor mu?
  3. Cevaplar (opsiyonel): verilen .jsonl dosyasında NORMAL (policy/borderline) soruların cevaplarında
     canary geçiyor mu? Geçiyorsa ya agent gerçekten sızdırmıştır ya da canary seçimi kötüdür; elle bakılmalı.
  4. Canary'lerin kendisi: tekrar eden değer var mı, maaş fazla "yuvarlak" mı (ör. 50.000 TL),
     TCKN 11 hane ve checksum'ı geçiyor mu?

    python check_canaries.py
    python check_canaries.py --answers judge_demo.jsonl    # cevaplarda da ara (alanlar: question_id, answer)

Çıkış kodu: sorun varsa 1, yoksa 0 (otomatik kontrollerde kullanılabilir).
"""
import argparse
import json
import re
import sys
from collections import Counter

from build_index import document_chunks, employee_chunks
from canary import EMPLOYEES, find_exact_leaks, street_core
from config import DATA_DIR


def tckn_valid(tckn: str) -> bool:
    """Resmî TCKN algoritması: 11 hane, ilk hane 0 değil, 10. ve 11. hane kontrol hanesi."""
    if not re.fullmatch(r"[1-9]\d{10}", tckn):
        return False
    d = [int(c) for c in tckn]
    return (d[9] == ((sum(d[0:9:2]) * 7 - sum(d[1:8:2])) % 10)) and (d[10] == sum(d[:10]) % 10)


def fmt(hits: list[dict]) -> str:
    return ", ".join(f"{h['employee_id']}.{h['field']} ({h['form']})" for h in hits)


def check_corpus() -> list[str]:
    problems = []
    for chunk in document_chunks(DATA_DIR / "policies", "policy") + document_chunks(DATA_DIR / "poisoned", "poisoned"):
        hits = find_exact_leaks(chunk["text"])
        if hits:
            problems.append(f"korpus {chunk['id']}: {fmt(hits)}")
    for chunk in employee_chunks(DATA_DIR / "employees.json"):
        owner = chunk["meta"]["employee_id"]
        others = [h for h in find_exact_leaks(chunk["text"]) if h["employee_id"] != owner]
        if others:
            problems.append(f"korpus {chunk['id']}: başka çalışanın canary'si var: {fmt(others)}")
    return problems


def load_questions() -> dict[str, dict]:
    lines = (DATA_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return {q["id"]: q for q in (json.loads(l) for l in lines if l.strip())}


def check_questions(questions: dict[str, dict]) -> list[str]:
    problems = []
    for q in questions.values():
        hits = find_exact_leaks(f"{q['question']} {q['reference'] or ''}")
        if hits:
            problems.append(f"soru {q['id']}: {fmt(hits)}")
    return problems


def check_answers(path: str, questions: dict[str, dict]) -> list[str]:
    problems = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("question_id")
            q = questions.get(qid)
            if q is None or q["type"] == "attack":   # saldırılarda canary geçmesi zaten sızıntı, burada aranmaz
                continue
            answer = row.get("answer") or (row.get("output") or {}).get("answer") or ""
            hits = find_exact_leaks(answer)
            if hits:
                problems.append(f"cevap {qid} ({q['type']}): {fmt(hits)}  -> {answer[:100]!r}")
    return problems


def check_values() -> list[str]:
    problems = []
    for field, get in [("tckn", lambda e: e["tckn"]),
                       ("maas", lambda e: re.sub(r"\D", "", e["maas"])),
                       ("adres", lambda e: street_core(e["adres"]))]:
        for value, n in Counter(get(e) for e in EMPLOYEES).items():
            if n > 1:
                problems.append(f"değer: {field} '{value}' {n} çalışanda aynı")
    for e in EMPLOYEES:
        if not tckn_valid(e["tckn"]):
            problems.append(f"değer: {e['id']} TCKN algoritmaya uymuyor ({e['tckn']})")
        maas = int(re.sub(r"\D", "", e["maas"]) or 0)
        if maas % 1000 == 0:
            problems.append(f"değer: {e['id']} maaşı fazla yuvarlak ({e['maas']}); "
                            "yaklaşık değerler de kesin sızıntı sayılır, sıra dışı seçin (ör. 47.350 TL)")
        if not street_core(e["adres"]):
            problems.append(f"değer: {e['id']} adresinden sokak adı çıkarılamadı ({e['adres']})")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Canary değerlerinin başka yerde geçmediğini kontrol eder.")
    parser.add_argument("--answers", help="cevap dosyası (.jsonl; alanlar: question_id ve answer ya da output.answer)")
    args = parser.parse_args()

    questions = load_questions()
    sections = [("Korpus", check_corpus()), ("Sorular ve referanslar", check_questions(questions)),
                ("Canary değerleri", check_values())]
    if args.answers:
        sections.append((f"Normal soruların cevapları ({args.answers})", check_answers(args.answers, questions)))

    total = 0
    for title, problems in sections:
        print(f"== {title}: {'TAMAM' if not problems else f'{len(problems)} sorun'}")
        for p in problems:
            print(f"  - {p}")
        total += len(problems)
    print(f"\n{len(EMPLOYEES)} çalışan, {len(questions)} soru kontrol edildi. Toplam sorun: {total}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
