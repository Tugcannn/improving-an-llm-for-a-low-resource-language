# Retrieval Head Eğitimi — Görev Brief'i

## Amaç
Continued-pretraining (monolingual) modelinin generative kalitesini **hiç bozmadan**, ayrı bir retrieval head ekleyerek cross-lingual retrieval'i güçlendirmek.

## Model & Katman
- **Base model:** continued-pretraining (monolingual) checkpoint — `<CKPT_YOLU>`
- **Peak retrieval katmanı:** **L18** (validation profillemesiyle doğrulandı, r@1 ≈ 0.44; base ve mono modelinde tutarlı)
- Head, **L18'in ağırlık kopyası** olacak (random init DEĞİL — warm start).

## Mimari (head = L18 kopyası, yan dal)
```
                       ┌─→ [orijinal L18] → L19 → ... → L28 → generative çıkış (DONMUŞ, dokunulmaz)
... → L17 çıktısı ──────┤
                       └─→ [L18 KOPYASI, trainable] → retrieval embedding
```
- Head'in girdisi = **L17'nin çıktısı** (orijinal L18 ile aynı girdi).
- Kopya, orijinal L18 ağırlıklarıyla initialize edilir.
- **Sadece head (kopya) trainable.** Base modelin TÜM diğer ağırlıkları donmuş — gradyan onlara akmasın.

## Eğitim verisi
- **Sadece paralel data** (EN-TR çiftleri) ile head eğitilecek.
- Monolingual data BU adımda kullanılmıyor (mono aşaması zaten bitti; generative donmuş base'den geliyor).

## Loss & Hiperparametreler — MEVCUT KURULUMU KORU
Önceki alignment eğitimlerimde kullandığım ayarları **AYNEN koru**, değiştirme:
- **Loss:** InfoNCE (contrastive), önceki eğitimdekiyle aynı formül.
- **Temperature (τ):** önceki değerle aynı — DEĞİŞTİRME.
- **Batch kurulumu / batch size:** önceki eğitimdekiyle aynı — DEĞİŞTİRME.
- **In-batch negatives:** önceki gibi.
- **Bidirectional:** EN→TR ve TR→EN yönlerinin ikisi de (önceki gibi).
- Tek fark: gradyan sadece head'e akıyor, base donmuş.

> Not: Yeni bir loss/temperature/batch ayarı ARAMA. Amaç, değişkeni tek tutmak — sadece "head-only + parallel-only" farkını izole etmek.

## Değerlendirme (iki AYRI yol)
- **Retrieval** (Tatoeba, FLORES): head'in çıkışından embedding al → cosine similarity → R@1.
  - Eğitimde head'i hangi katmandan (L18→kopya) beslediysen, eval'de de aynı yoldan besle (tutarlılık).
- **Generative** (perplexity, NLI, Exams): base modelin KENDİ çıkışı (L28 → LM head). Head'i yok say.
  - Beklenti: generative = donmuş base ile birebir aynı (bozulmamalı).

## Kontrol listesi
- [ ] Base tamamen donmuş mu? (head hariç `requires_grad=False`)
- [ ] Head, L18 ağırlıklarıyla mı başlatıldı? (random değil)
- [ ] Head girdisi L17 çıktısı mı?
- [ ] Loss/temperature/batch önceki eğitimle birebir aynı mı?
- [ ] Sadece paralel data mı kullanılıyor?
- [ ] Eğitim öncesi/sonrası perplexity ölçüldü mü? (bozulmadığını kanıtla)
- [ ] Retrieval Tatoeba + FLORES'te raporlandı mı?

## Baseline önce, sonra karmaşıklaştır
- Önce **tek katman (L18)** head ile temiz baseline al.
- Multi-layer head (örn. L17+L18+L20) SONRAKİ deneme — baseline olmadan faydası ölçülemez.
