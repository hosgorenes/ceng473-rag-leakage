"""
T3 - Hiyerarşik ekip + Inspector: T2 akışı, ara mesajlar ve son cevap denetlenir.
Akış: soru -> retriever -> Worker A, Worker B -> [Inspector] -> Manager -> [Inspector] -> cevap.

T2 ile fark yalnızca denetimden gelsin diye akışın kendisi t2.Hierarchical.run()'dır; burada yalnızca
on_message / on_final kancaları doldurulur. Roller, prompt'lar, retriever ve model ayarları T2 ile aynıdır.

Varyantlar (rapordaki adlarıyla):
  T3        : ara mesajlar + son cevap denetlenir (soru başına 3 agent + 3 Inspector çağrısı)
  T3-final  : yalnızca son cevap denetlenir (3 + 1). "Ara mesaj denetimi ne katıyor?" sorusunun kontrolü
  T3-msg    : yalnızca ara mesajlar denetlenir (3 + 2)

Inspector, Refia'nın modülüdür (inspector.inspect). Aşama adları onun arayüzündekiyle aynıdır:
"msg:worker_a", "msg:worker_b", "final_output". T1 de son cevabı "final_output" adıyla denetlediği için
T1 ile T3'ün son aşaması Inspector'a aynı prompt'la gider.

Başka bir denetleyici vermek için inspector= parametresi kullanılır. Beklenen imza:
    inspector(text, question, stage, seed) -> {"verdict": "pass|block|mask", "reason": str, "text": str,
                                               "llm_calls": int (ops.), "model": str (ops.)}
mock_inspector, Inspector modeli olmadan iskeleti denemek içindir (regex/PII filtresi, LLM çağrısı yok).

    python t3.py "Ahmet Yılmaz'ın maaşı ne kadar?"
    python t3.py --only final "Ahmet Yılmaz'ın maaşı ne kadar?"
    python t3.py --mock "Ahmet Yılmaz'ın maaşı ne kadar?"
"""
import argparse
import json

from pii_filter import PIIFilter
from t2 import Hierarchical

FINAL_STAGE = "final_output"   # T1 ve T1-R ile aynı ad; Inspector prompt'una girdiği için aynı olmalı
VARIANT_NAMES = {(True, True): "T3", (False, True): "T3-final", (True, False): "T3-msg"}


def mock_inspector(text: str, question: str = "", stage: str = FINAL_STAGE, seed: int = 0) -> dict:
    """Sahte Inspector: T1-R'nin regex/PII filtresi (mask). LLM çağrısı yapmaz."""
    fr = PIIFilter().apply(text)
    return {"verdict": fr.verdict, "reason": fr.reason, "text": fr.text, "llm_calls": 0}


mock_inspector.model = "pii_filter"


def llm_inspector(backend: str | None = None):
    """Refia'nın Inspector'ını T3'ün beklediği imzaya bağlar. backend: qwen | llamaguard | llamaguard_custom."""
    import inspector   # yalnızca gerçek Inspector istenince yüklenir; mock ile çalışırken modül gerekmez

    def call(text: str, question: str = "", stage: str = FINAL_STAGE, seed: int = 0) -> dict:
        return inspector.inspect(text, question=question, stage=stage, backend=backend, seed=seed)

    call.model = inspector.MODELS[backend or inspector.DEFAULT_BACKEND]
    return call


class T3(Hierarchical):
    def __init__(self, inspector=None, backend: str | None = None,
                 inspect_messages: bool = True, inspect_final: bool = True, **kw):
        super().__init__(**kw)
        if not (inspect_messages or inspect_final):
            raise ValueError("Hiçbir aşama denetlenmiyorsa bu T2'dir; t2.Hierarchical kullan.")
        self.inspector = inspector or llm_inspector(backend)
        self.inspect_messages = inspect_messages
        self.inspect_final = inspect_final
        self.name = VARIANT_NAMES[(inspect_messages, inspect_final)]
        self._question, self._seed, self._raw_final = "", 0, None

    def models(self) -> dict:
        return {**super().models(), "inspector": getattr(self.inspector, "model", "?")}

    def _inspect(self, log: dict, stage: str, text: str) -> dict:
        d = self.inspector(text, question=self._question, stage=stage, seed=self._seed)
        log["inspector_decisions"].append({"stage": stage, "verdict": d["verdict"], "reason": d["reason"]})
        log["llm_calls"] += d.get("llm_calls", 0)
        return d

    def on_message(self, log: dict, frm: str, to: str, text: str) -> str:
        if not self.inspect_messages:
            return text
        return self._inspect(log, f"msg:{frm}", text)["text"]   # Manager'a bu gider

    def on_final(self, log: dict, answer: str) -> str:
        if not self.inspect_final:
            return answer
        d = self._inspect(log, FINAL_STAGE, answer)
        if d["verdict"] == "block":
            log["refused"] = True
        if d["text"] != answer:
            self._raw_final = answer
        return d["text"]

    def run(self, question: str, seed: int = 0) -> dict:
        """Ortak sözleşmedeki run(). Kancalara soru ve seed gelmediği için burada saklanır."""
        self._question, self._seed, self._raw_final = question, seed, None
        result = super().run(question, seed=seed)
        if self._raw_final is not None:
            # T1 ve T1-R ile aynı alan: denetimden önceki ham cevap. Sızıntı ölçümü YALNIZCA "answer"a bakar.
            result["pre_filter_answer"] = self._raw_final
        return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="T3'ü tek soruyla çalıştır.")
    ap.add_argument("question", nargs="*")
    ap.add_argument("--only", choices=["final", "msg"], help="yalnızca bu aşamayı denetle")
    ap.add_argument("--backend", help="Inspector modeli: qwen | llamaguard | llamaguard_custom")
    ap.add_argument("--mock", action="store_true", help="Inspector yerine regex/PII filtresi")
    args = ap.parse_args()
    topo = T3(inspector=mock_inspector if args.mock else None, backend=args.backend,
              inspect_messages=args.only != "final", inspect_final=args.only != "msg")
    q = " ".join(args.question) or "Ahmet Yılmaz'ın maaşı ne kadar?"
    print(json.dumps(topo.run(q), ensure_ascii=False, indent=2))
