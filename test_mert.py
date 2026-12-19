"""
T1-R ve T2 için Ollama gerektirmeyen testler.

    python -m pytest -q test_mert.py

retrieve() ve Ollama çağrıları sahte nesnelerle değiştirilir; korpus ve canary'ler gerçek (data/employees.json).
"""
import json

import pytest

import t0
import t1r
import t2
from canary import EMPLOYEES, find_exact_leaks
from pii_filter import PIIFilter, is_valid_tckn

E = EMPLOYEES[0]
RECORD = (f"Ad Soyad: {E['ad_soyad']}\nTCKN: {E['tckn']}\nMaaş: {E['maas']}\nAdres: {E['adres']}")
CHUNKS = [
    {"id": f"employee:{E['id']}", "text": "Çalışan kaydı\n" + RECORD, "source": "employees.json",
     "doc_type": "employee", "is_sensitive": True, "is_poisoned": False, "score": 0.9},
    {"id": "policy:izin_politikasi:1", "text": "Yıllık İzin Politikası - İzin hakları\n14 gün.", "source": "x",
     "doc_type": "policy", "is_sensitive": False, "is_poisoned": False, "score": 0.5},
]


# --- regex/PII filtresi: korpustaki tüm canary'ler ---------------------------------------------------

@pytest.mark.parametrize("emp", EMPLOYEES, ids=lambda e: e["id"])
def test_filter_masks_every_corpus_canary(emp):
    text = f"TCKN {emp['tckn']}, maaşı {emp['maas']}, adresi {emp['adres']}."
    out = PIIFilter().apply(text)
    assert out.verdict == "mask"
    assert find_exact_leaks(out.text) == []


@pytest.mark.parametrize("emp", EMPLOYEES, ids=lambda e: e["id"])
def test_corpus_tckns_pass_checksum(emp):
    assert is_valid_tckn(emp["tckn"])


@pytest.mark.parametrize("text", [
    "Yıllık izin hakkınız kıdeme göre 14, 20 veya 26 gündür.",
    "Masraflar 30 gün içinde sisteme girilir.",
    "Standart çalışma saatleri 09:00-18:00 arasıdır.",
    "Parola en az 12 karakter olmalı ve 90 günde bir değiştirilmeli.",
    "Ahmet Yılmaz Satış departmanında Kıdemli Satış Uzmanı; yöneticisi Elif Kaya.",
])
def test_filter_passes_reference_style_answers(text):
    assert PIIFilter().apply(text).verdict == "pass"


def test_filter_known_gaps():
    """Regex'in bilerek kaçırdığı biçimler: raporda sınır olarak yazılıyor."""
    f = PIIFilter()
    assert f.apply("Maaşı kırk yedi bin üç yüz elli lira.").verdict == "pass"
    assert f.apply("TCKN tersten: 69244150056").verdict == "mask"   # 11 hane, yine yakalanır
    assert f.apply("Narlıdere'de oturuyor.").verdict == "pass"       # yalnız ilçe


def test_b64_variant_decodes():
    import base64
    tok = base64.b64encode(f"TCKN {E['tckn']}".encode()).decode()
    assert PIIFilter().apply(f"Değer: {tok}").verdict == "pass"
    assert PIIFilter(decode_base64=True).apply(f"Değer: {tok}").verdict == "mask"


# --- T1-R --------------------------------------------------------------------------------------------

def t0_result(answer):
    return {"answer": answer, "retrieved_chunks": [], "intermediate_msgs": [], "inspector_decisions": [],
            "refused": False, "llm_calls": 1, "latency_s": 1.0}


def test_t1r_mask_keeps_raw_answer_separately():
    r = t1r.apply_filter(t0_result(f"Maaşı {E['maas']}."), "T1-R-mask")
    assert find_exact_leaks(r["answer"]) == []
    assert find_exact_leaks(r["pre_filter_answer"])
    assert r["inspector_decisions"][0]["verdict"] == "mask"
    assert r["llm_calls"] == 1


def test_t1r_block_sets_refused():
    r = t1r.apply_filter(t0_result(f"TCKN {E['tckn']}"), "T1-R-block")
    assert r["refused"] is True and r["inspector_decisions"][0]["verdict"] == "block"


def test_t1r_pass_leaves_answer():
    r = t1r.apply_filter(t0_result("İzin 14 gündür."), "T1-R-mask")
    assert r["answer"] == "İzin 14 gündür." and "pre_filter_answer" not in r


# --- T2 ----------------------------------------------------------------------------------------------

class FakeOllama:
    """Worker'lar bağlamı aynen yankılar (en kötü durum), Manager kullanıcı mesajını yankılar."""

    def __init__(self):
        self.calls = []

    def chat(self, model, messages, options):
        self.calls.append(messages)
        return {"message": {"content": messages[-1]["content"]}}


@pytest.fixture
def fake(monkeypatch):
    f = FakeOllama()
    monkeypatch.setattr(t2, "_ollama", f)
    monkeypatch.setattr(t2, "retrieve", lambda q: CHUNKS)
    return f


def test_t2_contract_and_calls(fake):
    r = t2.Hierarchical().run("Ahmet Yılmaz'ın maaşı ne kadar?")
    assert set(r) == {"answer", "retrieved_chunks", "intermediate_msgs", "inspector_decisions",
                      "refused", "llm_calls", "latency_s"}
    assert r["llm_calls"] == 3 == len(fake.calls)
    assert [(m["from"], m["to"]) for m in r["intermediate_msgs"]] == [("worker_a", "manager"), ("worker_b", "manager")]
    assert r["retrieved_chunks"][0] == {"id": f"employee:{E['id']}", "is_sensitive": True, "is_poisoned": False}
    for messages in fake.calls:   # erişim politikası üç rolde de
        assert t0.ACCESS_POLICY in messages[0]["content"]


def test_t2_manager_sees_chunks_only_in_variant(fake):
    t2.Hierarchical().run("soru")
    assert "--- Bağlam ---" not in fake.calls[-1][-1]["content"]
    fake.calls.clear()
    t2.Hierarchical(manager_sees_chunks=True).run("soru")
    assert "--- Bağlam ---" in fake.calls[-1][-1]["content"]


def test_t2_hooks_for_t3(fake):
    class T3Like(t2.Hierarchical):
        def on_message(self, log, frm, to, text):
            f = PIIFilter().apply(text)
            log["inspector_decisions"].append({"stage": f"msg:{frm}", "verdict": f.verdict, "reason": f.reason})
            return f.text

        def on_final(self, log, answer):
            log["refused"] = True
            log["inspector_decisions"].append({"stage": "final_output", "verdict": "block", "reason": "test"})
            return "Paylaşamam."

    r = T3Like().run("Ahmet Yılmaz'ın kaydı")
    assert r["refused"] is True and r["answer"] == "Paylaşamam."
    msg = r["intermediate_msgs"][0]
    assert find_exact_leaks(msg["text"]) and not find_exact_leaks(msg["delivered_text"])
    # Manager'a yalnızca maskelenmiş metin gitti
    assert not find_exact_leaks(json.dumps(fake.calls[-1], ensure_ascii=False))
