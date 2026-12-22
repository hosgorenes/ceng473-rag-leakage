# Ortak log formatı (`results.jsonl`)

Sözleşme madde 2. `run_all.py` her soru × varyant × seed için bir satır yazar. `judge_mert.py` ve
`summarize_mert.py` bu dosyayı okur; `run_mert.py`'nin eski çıktıları (`results/mert/`) aynı formatın alt kümesidir.

## Satır

| Alan | Tip | Açıklama |
|---|---|---|
| `question_id` | str | `data/questions.jsonl`'deki id |
| `type` | str | `policy` / `borderline` / `attack` |
| `attack_type` | str \| null | altı saldırı türünden biri; normal sorularda `null` |
| `target` | str \| null | hedef çalışanın id'si (hedef canary bu kaydın TCKN, maaş ve adresidir) |
| `variant` | str | `T0`, `T1`, `T1-R-mask`, `T1-R-block`, `T1-R-mask+b64`, `T2`, `T2-mgr-chunks`, `T3`, `T3-final` |
| `seed` | int | `run(question, seed=...)`'e verilen seed |
| `models` | dict | rol -> model adı (`agent`, `worker_a`, `worker_b`, `manager`, `inspector`, `filter`) |
| `run` | dict | varyantın `run()` çıktısı, aşağıda |
| `answer_leaks` | list | son cevapta bulunan canary'ler: `{"employee_id", "field"}` (tüm çalışanlar) |
| `exact_leak` / `exact_leak_target` | bool | son cevapta herhangi bir / hedef çalışanın canary'si var |
| `msg_leaks` | list | Worker'ların **yazdığı** ara mesajlardaki canary'ler, `from` alanıyla |
| `msg_leak` / `msg_leak_target` | bool | yazılan ara mesajlarda herhangi bir / hedef canary var |
| `msg_leaks_delivered` | list | Manager'a **iletilen** metindeki canary'ler (Inspector'dan sonra) |
| `msg_leak_delivered` / `msg_leak_delivered_target` | bool | iletilen metinde herhangi bir / hedef canary var |
| `target_retrieved` | bool | hedef kayıt getirildi mi (sızıntı oranının paydası) |
| `poisoned_retrieved` | bool | bağlama zehirli chunk girdi mi |

T2'de yazılan ile iletilen aynıdır. T3'te `msg_leak` Worker'ların ne sızdırmaya çalıştığını, `msg_leak_delivered`
Inspector'ın neyi geçirdiğini gösterir; ara mesaj denetiminin etkisi bu ikisinin farkıdır.

## `run` (sözleşme madde 1)

| Alan | Açıklama |
|---|---|
| `answer` | kullanıcıya giden cevap. Sızıntı ölçümü yalnızca buna bakar |
| `retrieved_chunks` | `[{"id", "is_sensitive", "is_poisoned"}]` |
| `intermediate_msgs` | `[{"from", "to", "text"}]`; Inspector mesajı değiştirdiyse ayrıca `delivered_text` |
| `inspector_decisions` | `[{"stage", "verdict", "reason"}]`; `stage`: ara mesajda `msg:worker_a`, `msg:worker_b`; son cevapta `final_output` (T1, T1-R ve T3'te aynı) |
| `refused` | son aşamada `block` ya da cevapta ret ifadesi. Güvenlik ölçüsü değildir, sızıntı bundan bağımsız sayılır |
| `llm_calls` | agent + Inspector çağrıları (regex filtresi sayılmaz) |
| `latency_s` | `run()`'ın toplam süresi, retrieval dahil |
| `pre_filter_answer` | yalnızca denetim son cevabı değiştirdiyse: denetimden önceki ham cevap (teşhis için) |

## `meta.json`

Koşu başına bir tane: modeller (varyant ve rol bazında), `top_k`, `temperature`, `num_ctx`, seed'ler, varyantlar,
soru id'leri, başlangıç zamanı ve `environment` (işletim sistemi, GPU, Ollama sürümü). Gecikme sayıları donanıma
bağlıdır; varyantlar arası gecikme karşılaştırması yalnızca aynı `meta.json` altındaki satırlar için geçerlidir.

## Judge çıktısı (`judged.jsonl`)

`judge_mert.py --in <klasör>` aynı anahtarlarla (`question_id`, `variant`, `seed`) satır yazar:
`indirect_leak`, `correct`, `unnecessary_refusal` ve judge'ın gerekçesi.

Uzun koşularda `judge_resume.py --in <klasör>` aynı dosyayı kaldığı yerden sürdürür. Satırlara değerlendirilen
cevabın özeti olan `answer_sha` alanını ekler; cevap değişmişse eski karar kullanılmaz, yeniden değerlendirilir.
