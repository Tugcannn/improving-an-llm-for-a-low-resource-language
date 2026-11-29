# Türkçe Continued-Pretraining — İlerleme Notu (2026-06-21)

## Hedef
Bir base LM'i Türkçe monolingual veriyle continued-pretrain edip, alignment-loss
yöntemini (6 koşullu ablation) test etmek. Bu oturum: pipeline'ı kurmak, baseline'ları
çıkarmak, model boyutu + LR kararı.

## Veri
- **Kaynak:** ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0 (Cosmos only)
- 114 shard'dan 12'si örneklendi, Qwen3 tokenizer, seed 42
- Filtreler: <100 token, newline oranı >0.1, sözlük/wiktionary/TDK domainleri, URL dedup
- EOS ile paketlenip sabit 1024-token bloklara bölündü (padding yok)
- Doküman-düzeyi md5(url) split (leak-free)
- **Sonuç:** train 480.561 ex / 492.1M tok · val 7.2M · test 1.9M

## 8B denemesi (pilot) + bulgular
- Qwen3-8B-Base, 492M tok, FSDP 2×H100, lr 2e-5
- **Sorunlar çözüldü:** optimizer checkpoint (59GB) kotaya sığmıyordu → sadece bf16
  model kaydı (~16GB); 10h walltime yetmedi (%73'te timeout) → 16h'te tamamlandı (~13.5h)
- **Eval (zero-shot suite):** ⚠️ catastrophic forgetting
  - wiki ppl **12.79 → 29.74** (kötüleşti)
  - NLI acc **0.690 → 0.401** (çöktü)
  - retrieval/xSIM hafif iyileşti
- **Sanity check:** güncel eval kodu base'de tekrar koşuldu → 12.79 birebir çıktı
  → eval kodu değişmemiş, **forgetting GERÇEK** (LM-only 2e-5 8B'yi bozuyor)

## 1.7B'ye geçiş
- **Neden:** 8B ~13.5h/run çok yavaş; 1.7B ~4× hızlı + tek GPU'ya sığar
- Qwen3-1.7B-Base indirildi
- **Tokenizer 8B ile byte-identik** (sha256 aynı, EOS 151643) → veri yeniden
  tokenize edilmeden kullanılabilir
- **1.7B base eval:** wiki ppl 17.52 · R@1 0.001 · NLI **0.337 (≈random)** · xSIM 0.017
  - Not: 1.7B'de NLI zaten random → NLI iyi bir gösterge değil; çekirdek metrik
    retrieval/xSIM + wiki ppl

## Kurulum / metodoloji kararları
- **Reproducibility:** set_seed(42) + DataLoader generator(42); tüm hyperparametreler
  train_cosmos.sh'te açık; gradient_checkpointing artık CLI flag
- **Donanım tutarlılığı:** kampanya H100-only (A100 submit'te yorumlandı) — tüm
  deneyler aynı GPU'da
- **FSDP → tek GPU:** 1.7B tied embeddings → FSDP writeback crash. accelerate_single.yaml
  (FSDP yok, bf16). 1.7B zaten tek GPU'ya sığıyor.
- **Batch tiling:** per_device 8 × grad_accum 8 = efektif 64 (büyük-vocab logit OOM'unu önler)
- **LR seçim metodolojisi (leakage yok):** seçim Cosmos val ile; eval benchmark'ları
  (tatoeba/xnli/wiki/flores) + Cosmos test FINAL test'e saklı; LR tüm koşullarda sabit

## LR sweep (1.7B, 300 adım, 4 LR)
Cosmos val ppl (final @300):

| LR | val ppl |
|------|---------|
| 2e-5 | 8.11 |
| 1e-5 | 8.31 |
| 5e-6 | 8.45 |
| 2e-6 | 8.55 |

- Monoton: yüksek LR → düşük val ppl (in-distribution beklentisi)
- **Tuzak:** "en düşük val ppl" = 2e-5 = 8B'yi bozan LR. Cosmos val forgetting'i göremez.
- Daha uzun sweep (1500) **işe yaramaz** — Cosmos val hiçbir uzunlukta forgetting göstermez
- **Karar: lr = 1e-5** (öğrenme/koruma dengesi; 2e-5'in yarısı, val ppl'e çok yakın)

## Ablation tasarımı (danışman tablosu)
1. Pretrained zero-shot — eval only
2. LM-only fine-tuning — = bizim CPT run'ı (#2) ← şu an buradayız
3. Final layer alignment
4. Fixed middle layer (N/2)
5. Ours → full method
6. Ours → without w(s,t)
→ #3-6 **alignment loss + w(s,t) kodu gerektiriyor (henüz yazılmadı)**

## Sıradaki adımlar
- [ ] 1.7B LM-only (#2) tam run, lr 1e-5
- [ ] Final eval (Cosmos test + benchmark'lar), forgetting ölçümü
- [ ] #3-6 için alignment loss + w(s,t) implementasyonu (yöntem tanımı bekleniyor)
