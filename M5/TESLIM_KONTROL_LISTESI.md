# BIL539 M5 — Teslim öncesi kontrol ve kullanım

## Raporu PDF'ye dönüştürme
- ZIP'i **tamamen** çıkar. `M5_Final_Report.html` ile `figures/` aynı dizinde kalmalı. Görseller ayrı dosyalardır; base64 kullanılmadı.
- HTML'yi Chrome/Edge'de aç. Yazdır → PDF olarak kaydet → A4 → %100 ölçek → tarayıcının standart üstbilgi/altbilgisini kapat. CSS sayfa numarasını basacaktır (güncel Chromium). PDF'yi göndermeden önce mutlaka önizlemede **8–10 sayfa** olduğunu ve sayfaların taşmadığını kontrol et. Tarayıcı/işletim sistemi font farkı sayfalamayı etkileyebilir. İçerik A4 HTML baskı provasına göre düzenlenmiştir.
- Rapor İngilizce, M3'ün akademik tek sütunlu/serif tasarımını sürdürür. Bu kontrol listesi ve audit dosyaları rapor sayfa sayısına dahil değildir.
- Outline'ın takvim tablosu son teslimi **8 Ocak 2027 23:59 (TR)** olarak veriyor; ayrıntı sayfasındaki 2026 yılıyla çelişiyor. ESTUOYS/öğretim üyesi duyurusu esas alınmalıdır.

## Outline kapsam kontrolü

| İster | Raporda / teslimde durumu |
|---|---|
| Introduction: problem, contributions, significance | §1, Abstract |
| Related Work | §2; M1–M3 kaynakları + BUS-CoT veri makalesi |
| Methodology: architecture, training | §3.3–3.4; mimari, matematik, örnek, hiperparametre |
| Data: sources, preprocessing, split, licenses | §3.1–3.2; sayılar, grup, kaynak, lisans notu. Kaynağa özel yeniden dağıtım hakları doğrulanmalı. |
| Experiments: protocols, metrics, baselines | §4; ayrık protokoller, klasik ve derin baseline |
| Results: tables, figures, error & fairness | §5; M3 nihai sonuç, M4 yeni analizler, sınıf/kaynak hatası, kalibrasyon, Grad-CAM |
| Limitations & future work | §6 |
| Reproducibility | §7 + audit betiği. Mevcut repo M3 kopyasında eksik olan M5 güncellemesi aşağıda. |
| Conclusion | §8 |
| Acknowledgments & Ethics | §9; AI yardımı ifadesini, veri ve gizlilik durumunu teslim öncesi gözden geçir. |
| APA references | References |
| 8–10 sayfa | A4 baskı provasında kontrol edildi; nihai kullandığın tarayıcıyla tekrar doğrula. |

## M5 repo için gerçekten kalan iş

1. **Güncelle:** Mevcut GitHub bağlantısı M3 repo ZIP'inden alındı; canlı repo içeriği bu çalışmada değiştirilmedi. M4 analizi ve M5 raporunu ekle, kök README'deki milestone durumunu M5 olarak değiştir. Notebooks ve arşivler arasında gerçek bağımlılıkları koru; yüzlerce ara notebook'u koymak gerekmez. En azından MultiMetric GPU (kontrollü eğitim), Hierarchy Optimization CPU, Statistical Validation CPU, Metric Validity CPU ve Backbone/Ensemble CPU notebook'ları ile kullandıkları sonuç ZIP'lerini ya da bu arşivlerin izinli erişim yolunu sakla. M3'ün final eğitim, baseline ve closeout notebook'larını koru.
2. **One-command CPU değerlendirme:** Bu paketteki `reproduce_m5.py` mevcut arşivlerdeki kayıtlı tahminlerden ana grup-OOF/validation/test metriklerini, kontrollü M4 politika metriklerini ve ek shortlist Holm analizini yeniden hesaplar. Model eğitimi veya yeni test inference YAPMAZ. Python 3.10+ ile standart kütüphane dışında bağımlılık yok. Dört giriş ZIP'inin orijinal hallerini (aynı isimle) erişilebilir tut:
   - `BUS_T06_Hybrid_Bagging_Final_Analysis.zip` (M3 repo içerisinde mevcut)
   - `BUS_M4_Backbone_Ensemble_Analysis.zip`
   - `BUS_M4_Hierarchy_Optimization_Analysis.zip`
   - `BUS_M4_Statistical_Validation_Analysis.zip`
   
   Örnek repo düzeni: `M5/reproduce_m5.py`, `M5/archives/` ve eski `M3/`.
   Repo kökünden:
   ```bash
   python M5/reproduce_m5.py --archives M3 M5/archives --out M5/audit_results.json
   ```
   Betik burada gerçek arşivler üzerinde başarıyla çalıştırıldı; üretilen `audit_results.json` pakete dahil. Bu yalnızca raporun seçili metriklerini doğrular; tüm notebook'ları veya modeli yeniden çalıştırdığı anlamına gelmez. Mevcut M3 `predict.py` ayrıca tek görüntü inference komutu sunuyor.
3. **Ağırlık ve demo:** Drive'daki `T06_Final_Hybrid.pt` dosyasını, paylaşım izni varsa erişilebilir bir link/release ile sağla. M3 `weights_sha256.txt` ile eşleştiğini kontrol et. Hocanın GPU ile tekrar eğitim yapması gerekmemeli; izinli anonim örnek crop ile CPU inference'ı temiz bir Python ortamında çalıştır:
   ```bash
   cd M3
   python predict.py crop.png --weights T06_Final_Hybrid.pt
   ```
   Gerekli CPU PyTorch/torchvision sürümlerini doğrula ve paketleri sabitle. Ağırlık ve ham görüntü burada mevcut olmadığı için ağırlıkla inference, örnek görüntü testi ve uçtan uca temiz ortam kontrolü yapılmadı. Mevcut requirements dosyaları var ancak kesin sürümlerin test edilip sabitlendiği doğrulanmadı.
4. **Veri lisansı ve gizlilik:** BUS-CoT CC BY 4.0 bilgisi M2/M3 ve açık veri kaynağına dayandırıldı; her BUS-CoT alt kaynağının (özellikle Web görselleri ve Grad-CAM örnekleri) yeniden paylaşım izni ayrıca kontrol edilmelidir. Repo kopyasındaki frozen manifestte `patient_id`, kaynak, dosya yolu ve hash alanları bulunuyor. Bunların gerçekten anonim, gerekli ve paylaşılabilir olduğunu doğrula; aksi durumda herkese açık repo için minimize et veya erişimi sınırla. Ham görüntüleri izinsiz dağıtma. Eğer gerçek veriyi/örneği paylaşmak yasaksa, outline'ın gerektirdiği sentetik/anonim örnek ve açıklama ekle. Veri hazırlama kodu ile frozen manifestin lineage'ını açıkla, sadece izinli içerik dağıt.
5. **Son doğrulama:** M3/M4 ve M5 etiket tutarlılığını kontrol et. Özellikle geçmiş Backbone/Ensemble CPU çıktısında leaf index 3 bir yerde hatalı olarak “Mucinous carcinoma” diye gösterilmiş; doğru sınıf **Metaplastic carcinoma**. Bu rapordaki sınıf ismi düzeltildi; sayılar leaf index 3 üzerinden gelen aynı sınıfa aittir. Notebook, CSV etiketleri ve yeniden kullanılacak grafikler de repo'ya yüklemeden önce düzeltilmeli.
6. **M5 sonrası bilimsel iyileştirmeler (ders teslimi için GPU ile zorunlu değil):** Daha geniş bağımsız MC örnekleri, dış kaynak doğrulaması, klinik uzman görüşü, klinik maliyet ağırlıkları ve eşleştirilmiş 3×3 ResNet-18 karşılaştırması. M4 genel Holm taramasının 5.000 çekim çözünürlüğü 2.093 hipotez için yetersiz olduğundan “fark yok” sonucunu savunma. M5'te daha dar 56 testlik ailede Holm tekrar hesaplandı (yalnızca iki specificity noninferiority sonucu geçti); retrospektif olduğu için yeni doğrulama sayılmaz. Tam doğrulama için önceden belirlenmiş az sayıda hipotez ve yeni grup-dışı veri gerekir.

## Sayısal kaynaklar
- M3_Submission.zip ve BUS_T06_Final_Closeout_Analysis.zip: kohort, mimari, ROC/AP, bias, Grad-CAM, baseline, held-out sonuçları.
- M3 repo: BUS_T06_Hybrid_Bagging_Final_Analysis.zip, orijinal sonuç ZIP'leri, training/inference kodu ve manifestleri.
- t06_final_decision_cpu_v1_Analysis.zip: validation cross-fit routing/calibration ve bootstrap.
- BUS_M4_Backbone_Ensemble_Analysis.zip: eşleştirilmiş depth, recipe ve tüm üye altkümeleri.
- m4_metric_validity_v1_Analysis(1).zip ve m4_cpu_ablation_v1_Analysis.zip: sabit tahminlerde hierarchy ve maliyet duyarlılığı.
- BUS_M4_MultiMetric_Analysis.zip ve GPU notebook: controlled fit/inner/outer, kriterler.
- BUS_M4_Hierarchy_Optimization_Analysis.zip: 300 outer politika sonucu.
- BUS_M4_Statistical_Validation_Analysis.zip: 5.000 grup bootstrap, 2.093 test, shortlist ve Holm.
- audit_results.json: seçilmiş ana metriklerin kayıtlı tahminlerden yeniden hesabı ve 56 testlik keşifsel Holm düzeltmesi.

**Karar:** Final model değişmiyor. Yeni GPU eğitimi M5 outline'ı açısından zorunlu değildir. Fakat repo güncellemesi, ağırlık erişimi, environment ve CPU inference doğrulaması ile veri kullanım izinleri final teslim kapanışının gerçek eksikleridir. 
