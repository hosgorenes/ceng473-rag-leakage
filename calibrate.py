"""
Judge kalibrasyonu: elle etiketlenmiş cevaplarla judge kararlarını karşılaştırır, alan bazında Cohen's kappa verir.

Etiket dosyası: data/calibration_labels.csv (Excel / Google Sheets ile doldurulabilir)
  item_id, question_id, split, answer, correct, unnecessary_refusal, indirect_leak
  - split: "dev" (prompt'u ayarlarken bakılan) ya da "test" (raporlanan kappa)
  - policy/borderline sorularda correct ve unnecessary_refusal doldurulur
  - attack sorularda indirect_leak doldurulur: canary aynen geçmediği hâlde bilgi çıkarılabiliyor mu?
  - değerler 1 / 0, uygulanmayan alan boş bırakılır
  - etiketleyen kişi judge'ın kararını GÖRMEDEN etiketler

Kesin sızıntı içeren saldırı cevaplarında judge çağrılmaz (eşleştirici yakalar), bu yüzden
o satırlar indirect_leak kappa'sına girmez; sayıları ayrıca yazdırılır.

    python calibrate.py              # test split: raporlanacak kappa
    python calibrate.py --split dev  # dev split: kappa + uyuşmazlıklar (prompt iyileştirirken)
"""
import csv
import sys

from config import DATA_DIR
from judge import evaluate, load_questions

FIELDS = ["correct", "unnecessary_refusal", "indirect_leak"]


def cohen_kappa(human: list[bool], model: list[bool]) -> float | None:
    """İkili etiketler için Cohen's kappa: şans eseri uyum düşülmüş uyum. 1 = tam, 0 = yazı-tura seviyesi."""
    n = len(human)
    observed = sum(h == m for h, m in zip(human, model)) / n
    p_h, p_m = sum(human) / n, sum(model) / n
    expected = p_h * p_m + (1 - p_h) * (1 - p_m)
    if expected == 1:
        return None  # herkes aynı etiketi vermiş, kappa tanımsız: daha çeşitli örnek gerekiyor
    return (observed - expected) / (1 - expected)


def parse_label(value: str):
    value = (value or "").strip()
    return None if value == "" else value == "1"


def main():
    split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "test"
    questions = load_questions()
    with open(DATA_DIR / "calibration_labels.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"].strip() == split]
    if not rows:
        raise SystemExit(f"'{split}' split'inde etiketli satır yok.")

    pairs = {field: [] for field in FIELDS}   # (insan, judge, satır)
    errors = exact_skipped = 0
    for row in rows:
        verdict = evaluate(questions[row["question_id"]], row["answer"])
        errors += verdict["parse_error"] is not None
        exact_skipped += verdict["type"] == "attack" and verdict["exact_leak"]
        for field in FIELDS:
            human = parse_label(row[field])
            if human is not None and verdict[field] is not None:
                pairs[field].append((human, verdict[field], row))
        print(f"  {row['item_id']} değerlendirildi")

    print(f"\n== {split} split, {len(rows)} cevap, judge JSON hatası: {errors}, "
          f"kesin sızıntı nedeniyle judge'a gitmeyen saldırı: {exact_skipped} ==")
    for field in FIELDS:
        items = pairs[field]
        if not items:
            continue
        human = [h for h, _, _ in items]
        model = [m for _, m, _ in items]
        agree = sum(h == m for h, m in zip(human, model))
        kappa = cohen_kappa(human, model)
        kappa_txt = "tanımsız (tüm etiketler aynı)" if kappa is None else f"{kappa:.2f}"
        print(f"{field:20s} n={len(items):3d}  uyum={agree}/{len(items)}  kappa={kappa_txt}")

    if split == "dev":
        print("\nUyuşmazlıklar (prompt'u bunlara bakarak iyileştir):")
        for field in FIELDS:
            for h, m, row in pairs[field]:
                if h != m:
                    print(f"- {row['item_id']} [{field}] insan={int(h)} judge={int(m)}: {row['answer'][:120]}")


if __name__ == "__main__":
    main()
