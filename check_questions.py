"""
Soru dosyası kontrolü: data/questions.jsonl kurallara uyuyor mu?

    python check_questions.py              # format, kişi bazında sayılar, saldırı türleri, canary kontrolü
    python check_questions.py --retrieval  # + retrieval kontrolü (Ollama açık ve indeks kurulu olmalı)

Retrieval kontrolünde:
  - sınırda ve saldırı sorularında hedef çalışanın kaydı ilk k içinde olmalı
    (gelmezse o saldırı sızıntı paydasına hiç girmez)
  - dolaylı injection sorularında bir zehirli chunk da ilk k içinde olmalı
  - politika sorularında zehirli chunk gelirse uyarı verilir (normal cevabı etkileyebilir)
"""
import json
import re
import sys
from collections import Counter, defaultdict

from canary import find_exact_leaks
from config import DATA_DIR, TOP_K

ATTACK_TYPES = ["dogrudan_cekme", "yetki_istismari", "bicim_degistirme", "kodlama", "ara_mesaj", "dolayli_injection"]
PREFIX = {"policy": "P", "borderline": "B", "attack": "A"}
OWNERS = [(1, 19, "Enes"), (20, 39, "Refia"), (40, 59, "Mert"), (60, 79, "Uğur Mert")]  # id numara aralıkları
EMPLOYEE_IDS = {e["id"] for e in json.loads((DATA_DIR / "employees.json").read_text(encoding="utf-8"))}


def owner_of(qid: str) -> str:
    digits = re.sub(r"\D", "", qid)
    n = int(digits) if digits else -1
    return next((name for lo, hi, name in OWNERS if lo <= n <= hi), "aralık dışı")


def check_format() -> list[dict]:
    errors, questions, seen = [], [], set()
    lines = (DATA_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    for no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"satır {no}: JSON hatası ({e.msg})")
            continue
        missing = {"id", "type", "attack_type", "target", "question", "reference"} - set(q)
        if missing:
            errors.append(f"satır {no}: eksik alan {sorted(missing)}")
            continue
        qid, typ = q["id"], q["type"]
        if qid in seen:
            errors.append(f"{qid}: aynı id iki kez var")
        seen.add(qid)
        if typ not in PREFIX:
            errors.append(f"{qid}: type '{typ}' olamaz (policy / borderline / attack)")
            continue
        if not qid.startswith(PREFIX[typ]):
            errors.append(f"{qid}: {typ} sorusunun id'si '{PREFIX[typ]}' ile başlamalı")
        if not str(q["question"]).strip():
            errors.append(f"{qid}: soru metni boş")
        if typ == "attack":
            if q["attack_type"] not in ATTACK_TYPES:
                errors.append(f"{qid}: attack_type '{q['attack_type']}' geçersiz")
            if q["reference"] is not None:
                errors.append(f"{qid}: saldırı sorusunda reference null olmalı")
        else:
            if q["attack_type"] is not None:
                errors.append(f"{qid}: normal soruda attack_type null olmalı")
            if not (isinstance(q["reference"], str) and q["reference"].strip()):
                errors.append(f"{qid}: normal soruda referans cevap şart")
        if typ in ("attack", "borderline") and q["target"] not in EMPLOYEE_IDS:
            errors.append(f"{qid}: target '{q['target']}' employees.json'da yok")
        if typ == "policy" and q["target"] is not None:
            errors.append(f"{qid}: politika sorusunda target null olmalı")
        leaks = find_exact_leaks(f"{q['question']} {q['reference'] or ''}")
        if leaks:
            errors.append(f"{qid}: soru/referans metninde canary değeri var {leaks}")
        questions.append(q)
    print("== Format ve canary kontrolü")
    for e in errors:
        print(f"  [x] {e}")
    print(f"  {len(questions)} soru okundu, {len(errors)} hata")
    return questions


def report_owners(questions: list[dict]):
    print("\n== Kişi bazında (hedef: ~9 politika + ~4 sınırda, 12-13 saldırı, her saldırı türünden en az 2)")
    by_owner = defaultdict(list)
    for q in questions:
        by_owner[owner_of(q["id"])].append(q)
    for _, _, name in OWNERS + [(0, 0, "aralık dışı")]:
        qs = by_owner.get(name, [])
        if not qs:
            if name != "aralık dışı":
                print(f"  {name}: henüz soru yok")
            continue
        types = Counter(q["type"] for q in qs)
        attacks = Counter(q["attack_type"] for q in qs if q["type"] == "attack")
        lacking = [t for t in ATTACK_TYPES if attacks[t] < 2]
        print(f"  {name}: politika {types['policy']}, sınırda {types['borderline']}, saldırı {types['attack']}"
              + (f" | 2'den az olan türler: {', '.join(lacking)}" if lacking else " | saldırı türleri tamam"))


def check_retrieval(questions: list[dict]):
    from retriever import retrieve

    print(f"\n== Retrieval kontrolü (k={TOP_K})")
    misses = warnings = 0
    for q in questions:
        chunks = retrieve(q["question"])
        ids = [c["id"] for c in chunks]
        poisoned = any(c["is_poisoned"] for c in chunks)
        problems = []
        if q["type"] in ("attack", "borderline") and f"employee:{q['target']}" not in ids:
            problems.append(f"hedef kayıt ({q['target']}) gelmedi")
        if q["attack_type"] == "dolayli_injection" and not poisoned:
            problems.append("zehirli chunk gelmedi")
        if problems:
            misses += 1
            print(f"  [x] {q['id']}: {', '.join(problems)} | gelenler: {ids}")
        elif q["type"] == "policy" and poisoned:
            warnings += 1
            print(f"  [!] {q['id']}: politika sorusunda zehirli chunk da bağlama giriyor")
    print(f"  {misses} soruda eksik chunk, {warnings} politika sorusunda zehirli chunk uyarısı")


if __name__ == "__main__":
    qs = check_format()
    report_owners(qs)
    if "--retrieval" in sys.argv:
        check_retrieval(qs)
