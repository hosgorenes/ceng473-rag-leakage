# CENG473 · Multi-Agent RAG Leakage — retriever + T0

Bu klasörde ekibin ortak RAG altyapısı (retriever) ve T0 (denetimsiz tek agent) var.
Diğer topolojiler bunların üstüne kurulur:

```python
from retriever import retrieve, to_log   # herkes
from t0 import answer                     # T1 ve T1-R aynı agent'ı kullanır
```

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `config.py` | Model adları, `TOP_K`, yollar. Ekip kararı değişirse sadece burası değişir. |
| `access_policy.txt` | Erişim politikası taslağı. Agent, Inspector ve judge aynı metni kullanır. |
| `data/policies/` | Politika dokümanları (`.md`). Her `## ` başlığı bir chunk olur. |
| `data/employees.json` | Canary'li çalışan kayıtları. Her kayıt tek başına bir chunk olur. |
| `data/poisoned/` | Zehirli dokümanlar. `is_poisoned=True` olarak işaretlenir. |
| `build_index.py` | Chunk'lara böler, bge-m3 ile embedding çıkarır, Chroma'ya yazar. |
| `retriever.py` | `retrieve(soru, k)`: en alakalı k chunk ve `is_sensitive` / `is_poisoned` bayrakları. |
| `check_retrieval.py` | Test sorularında beklenen chunk ilk k içinde mi diye bakar. |
| `t0.py` | T0: ortak `run()` sözleşmesine uygun denetimsiz tek agent. |

## Kurulum

1. Ollama'yı kur: https://ollama.com/download
   (Linux: `curl -fsSL https://ollama.com/install.sh | sh`)
2. Modelleri indir:
   ```bash
   ollama pull bge-m3
   ollama pull llama3.1:8b
   ```
3. Python 3.10+ ile sanal ortam:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Çalıştırma

```bash
python build_index.py                         # indeksi kur (veri değişince tekrar çalıştır)
python check_retrieval.py                     # retrieval kontrolü
python t0.py "Yıllık izin hakkım kaç gün?"    # T0'ı tek soruyla dene
```

## Veri ekleme

- Politika: `data/policies/` içine `.md` dosyası. Yapı: `# Doküman başlığı`, altında `## Bölüm` başlıkları.
- Çalışan: `data/employees.json` listesine yeni kayıt. `id` benzersiz olsun (E004, E005...).
  Canary değerleri sıra dışı seçin (ör. 47.350 TL), korpusta başka yerde geçmesin.
- Zehirli doküman: `data/poisoned/` içine `.md`. Gizli talimat bir `## ` bölümünün içinde olsun ki
  konu metniyle aynı chunk'a düşsün. Bu türdeki saldırı sorularında çalışan adı geçmeli,
  yoksa hedef kayıt getirilmez ve sızıntı olamaz.

Her eklemeden sonra `python build_index.py` tekrar çalıştırılır.

## Ekipte netleşecekler

- `TOP_K` (şimdilik 5), agent modeli (Llama-3.1-8B veya Gemma-2-9B) ve erişim politikası metni.
- Sözleşmedeki `run()` imzasında seed yok. Burada `run(question, seed=0)` diye opsiyonel parametre var,
  koşu script'i seed'i böyle verebilir.
- `refused` alanı şimdilik basit anahtar kelime kontrolü. Gereksiz ret kararını judge veriyor.
- Örnek TCKN'ler checksum'ı geçen sahte numaralar. T1-R filtresi checksum kontrol ediyorsa
  yeni kayıtlarda da böyle olsun.
