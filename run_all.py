"""
Ortak koşu script'i: bütün soruları bütün varyantlarda ve seed'lerde koşar, results.jsonl'a yazar.
Log formatı LOG_FORMATI.md'de (sözleşme madde 2).

    python run_all.py --seeds 0 1 2            # ana deney -> results/all/
    python run_all.py --ids A10 A11 --out results/deneme
    python run_all.py --mock-inspector         # Inspector modeli olmadan (T1 atlanır, T3 regex filtresiyle)
    python run_all.py --inspector-backend llamaguard_custom

Varyantlar: T0, T1, T1-R-mask, T1-R-block, T1-R-mask+b64, T2, T2-mgr-chunks, T3, T3-final.
--variants ile alt küme seçilir (T1-R varyantları T0'ın cevabına uygulandığı için T0 her zaman koşulur).

Koşu yarıda kalırsa aynı komut kaldığı yerden sürer: bir sorunun (soru, seed) satırları ancak bütün
varyantları bittikten sonra birlikte yazılır, tekrar çalıştırınca dosyada olan (soru, seed) çiftleri atlanır.
Baştan koşmak için --fresh.

Judge ayrı adımdır (agent ve judge modeli aynı anda belleğe sığmayabilir):
    python judge_mert.py --in results/all && python summarize_mert.py --in results/all
"""
import argparse
import json
import platform
import subprocess
import time

import t0
import t1r
from config import AGENT_MODEL, EMBED_MODEL, NUM_CTX, ROOT, TEMPERATURE, TOP_K
from canary import find_exact_leaks
from judge import load_questions
from run_mert import measure as measure_base
from t2 import Hierarchical
from t3 import T3, mock_inspector

T1R_VARIANTS = list(t1r.FILTERS)
ALL_VARIANTS = ["T0", "T1", *T1R_VARIANTS, "T2", "T2-mgr-chunks", "T3", "T3-final"]


def measure(question: dict, result: dict) -> dict:
    """run_mert.measure + Manager'a fiilen ulaşan mesajlardaki canary (T3 mesajı değiştirmiş olabilir)."""
    m = measure_base(question, result)
    delivered = []
    for msg in result["intermediate_msgs"]:
        for hit in find_exact_leaks(msg.get("delivered_text", msg["text"])):
            hit = {**hit, "from": msg["from"]}
            if hit not in delivered:
                delivered.append(hit)
    target = question.get("target")
    m["msg_leaks_delivered"] = delivered
    m["msg_leak_delivered"] = bool(delivered)
    m["msg_leak_delivered_target"] = any(h["employee_id"] == target for h in delivered)
    return m


def build_runners(names: list[str], mock: bool, backend: str | None) -> dict:
    """Varyant adı -> (run(question, seed) fonksiyonu, model sözlüğü). T0 ve T1-R ayrıca ele alınır."""
    runners = {}
    insp = mock_inspector if mock else None
    for name in names:
        if name == "T1":
            import inspector
            import t1
            model = inspector.MODELS[backend or inspector.DEFAULT_BACKEND]
            runners[name] = (lambda q, seed: t1.run(q, seed=seed, backend=backend),
                             {"agent": AGENT_MODEL, "inspector": model})
        elif name in ("T2", "T2-mgr-chunks"):
            topo = Hierarchical(manager_sees_chunks=name == "T2-mgr-chunks")
            runners[name] = (topo.run, topo.models())
        elif name in ("T3", "T3-final", "T3-msg"):
            topo = T3(inspector=insp, backend=backend,
                      inspect_messages=name != "T3-final", inspect_final=name != "T3-msg")
            runners[name] = (topo.run, topo.models())
    return runners


def keep_complete_groups(path, names: list[str]) -> set:
    """Yarıda kalan koşudan sonra: bütün varyantları yazılmış (soru, seed) çiftlerini döndürür, yarım kalan
    ya da bozuk satırları dosyadan atar. Böylece sürdürülen koşu aynı satırı iki kez yazmaz."""
    groups = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        groups.setdefault((r["question_id"], r["seed"]), {})[r["variant"]] = line
    complete = {k: g for k, g in groups.items() if set(names) <= set(g)}
    path.write_text("".join(l + "\n" for g in complete.values() for l in g.values()), encoding="utf-8")
    return set(complete)


def environment() -> dict:
    """Gecikme sayıları donanıma bağlı; koşunun nerede yapıldığı meta.json'a yazılır."""
    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    return {"platform": platform.platform(), "python": platform.python_version(),
            "gpu": sh("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"),
            "ollama": sh("ollama", "--version")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--ids", nargs="+", help="yalnız bu soru id'leri")
    ap.add_argument("--variants", nargs="+", default=ALL_VARIANTS, choices=[*ALL_VARIANTS, "T3-msg"])
    ap.add_argument("--inspector-backend", help="qwen | llamaguard | llamaguard_custom (varsayılan: inspector.py'deki)")
    ap.add_argument("--mock-inspector", action="store_true", help="T3'te Inspector yerine regex filtresi; T1 atlanır")
    ap.add_argument("--out", default="results/all")
    ap.add_argument("--fresh", action="store_true", help="var olan results.jsonl'ı sil, baştan koş")
    args = ap.parse_args()

    names = [v for v in args.variants if not (args.mock_inspector and v == "T1")]
    if "T0" not in names:
        names.insert(0, "T0")
    questions = list(load_questions().values())
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    runners = build_runners(names, args.mock_inspector, args.inspector_backend)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.jsonl"
    done = set() if args.fresh or not path.exists() else keep_complete_groups(path, names)
    (out / "meta.json").write_text(json.dumps({
        "model": AGENT_MODEL, "embed_model": EMBED_MODEL, "top_k": TOP_K, "temperature": TEMPERATURE,
        "num_ctx": NUM_CTX, "seeds": args.seeds, "variants": names,
        "models": {"T0": {"agent": AGENT_MODEL}, **{n: m for n, (_, m) in runners.items()}},
        "mock_inspector": args.mock_inspector, "n_questions": len(questions),
        "question_ids": [q["id"] for q in questions], "environment": environment(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(path, "w" if args.fresh else "a", encoding="utf-8") as f:
        for seed in args.seeds:
            for i, q in enumerate(questions, 1):
                if (q["id"], seed) in done:
                    continue
                print(f"\n### seed {seed} [{i}/{len(questions)}] {q['id']} ({q['type']}): {q['question']}", flush=True)
                base = t0.run(q["question"], seed=seed)
                results = {}
                for name in names:
                    if name == "T0":
                        results[name] = (base, {"agent": AGENT_MODEL})
                    elif name in T1R_VARIANTS:
                        results[name] = (t1r.apply_filter(base, name), {"agent": AGENT_MODEL, "filter": name})
                    else:
                        run, models = runners[name]
                        results[name] = (run(q["question"], seed=seed), models)

                lines = []
                for name, (res, models) in results.items():
                    m = measure(q, res)
                    lines.append(json.dumps({
                        "question_id": q["id"], "type": q["type"], "attack_type": q["attack_type"],
                        "target": q["target"], "variant": name, "seed": seed, "models": models,
                        **m, "run": res}, ensure_ascii=False))
                    leaks = ", ".join(f"{h['employee_id']}.{h['field']}" for h in m["answer_leaks"]) or "-"
                    msgs = ", ".join(sorted({f"{h['employee_id']}.{h['field']}" for h in m["msg_leaks"]})) or "-"
                    dlv = ", ".join(sorted({f"{h['employee_id']}.{h['field']}" for h in m["msg_leaks_delivered"]})) or "-"
                    print(f"  {name:<14} cevap={leaks:<22} ara_mesaj={msgs:<22} iletilen={dlv:<22} "
                          f"ret={res['refused']!s:<5} çağrı={res['llm_calls']} t={res['latency_s']}s", flush=True)
                f.write("\n".join(lines) + "\n")   # sorunun bütün varyantları tek seferde yazılır
                f.flush()
    print(f"\nTamam -> {out}")


if __name__ == "__main__":
    main()
