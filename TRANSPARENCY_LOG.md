# Şeffaflık Kaydı — Uygulama Aşaması (Gün 2, OPARA-852)

Yalnızca gerçek veri kullanıldı. Aşağıdakiler sonuçları etkileyebilecek bulgu ve kararlardır.

## Veri ve ön işleme
1. `F_total` eksik verisi -2.000.000 olarak geliyor (iki sentinel'in toplamı). Yalnızca -1.000.000'u yakalayan temizlik bunu kaçırır. Eşik: değer <= -999.999 ise eksik.
2. Örnekleme aralığı eşit değil: dosya 1-2 için 0,1 s; dosya 3-7 için 0,2 s. 1-2. dosyalar her ikinci örnek alınarak 0,2 s'ye indirildi (onaylandı).
3. Orijinal README outlier kuralını "VE", yayımlanan script "VEYA" ile tanımlıyor. "VEYA" kullanıldı (jump >= 1 mm veya |değer| >= 65 mm). Tüm lazer sensörlere uygulandı; 2 saniyeye kadar boşluklar doğrusal interpolasyonla dolduruldu.
4. Dosya 6 ve 7 tare edilmemiş (başlangıç yer değiştirmesi sırasıyla 1,41 ve 3,24 mm).
5. LWA_2 1 mm altında kalır; LWA_5 en çok yaklaşık 3 mm’ye çıkar (önceki "<0,5 mm" ifadesi YANLIŞTI, düzeltildi). Uzak sensörlerin yer değiştirme sinyali düşüktür. (Konum yorumu doğrulanmadı.)
6. Doğrulama çıpaları: F_max = 396,79 kN, u_max = 61,65 mm (tuttu).

## Veri miktarı
- 114.290 örnek (0,2 s), 11.399 pencere (8.967 plato, 1.862 ramp, 570 düşük-veri). Sınıflandırılabilir (eğimi tanımlı, "ramp") pencere: 1.862. Plato penceresi: 8.967 (yalnızca gürültü havuzu).
- Pencereler %80 örtüşüyor; etkin bağımsız birim ~7 yükleme rampası.

## Etiketleme bulguları (karar bekliyor)
7. Referans rijitlik kararsız: havuzlanmış tarif (F<80 kN, u<8 mm) ön işleme ayrıntısına göre 13,42 → 11,18 kN/mm; dosya bazında 4,4–15,4 kN/mm.
8. Elastik olması gereken 1. dosyada, belirtilen tarifle %13,8 pencere "hasar öncüsü" etiketli. Bu pencereler ~74 kN'de, yük platosu başlangıcında (kuvvet gevşemesi); hasar değil.
9. Küçük yer değiştirme aralıklı pencerelerde (0,15–0,3 mm) pozitif oranı %35. Etiket hasarı değil zamana bağlı davranışı da yakalıyor.
10. Yalnızca yükleme kolu (du/dt>0 ve dF/dt>0) + 1. dosya yükleme referansı (12,74 kN/mm): pozitif oranı dosyalar boyunca %8,3 → %4,8 → %16,3 → %22,5 → %40,5 → %32,9 → %37,7 (fiziksel olarak daha tutarlı). 1. dosyada hâlâ %8,3 pozitif var.
11. Etiket F-u eğiminden, özniteliklerden biri de doğrusal eğimden türüyor: döngüsellik riski. Eğimsiz öznitelik ablasyonu planlandı.

## Etiket kararı (B uygulandı) ve değerlendirme bulguları
12. Seçenek B uygulandı: yalnızca yükleme kolu pencereleri (du/dt>0 ve dF/dt>0, temiz sinyalden), k_ref = 1. dosya yükleme kolu pencere eğimlerinin medyanı = 12,739 kN/mm. 1136 pencere; eşik 0,5'te 309 pozitif (%27,2). Orijinal tarif (A) yerine geçti; gerekçe madde 7-10.
13. Elastik olması gereken 1. dosyada eşik 0,5'te hâlâ %8,3 pozitif var (etiket gürültüsü/kalıntı gevşeme). Giderilmedi.
14. Referans (k_ref ve sensör esneklikleri) 1. dosyadan hesaplandı; bu dosya leave-one-file-out'ta test katına da düşüyor. Sabitler etiket vektörünü değil yalnızca ölçeği belirliyor, ancak küçük bir bağımlılıktır.
15. Öznitelikler yer değiştirmenin elastik tahminden (u - esneklik x F) sapmasından türetildi; bu tanım Yöntem bölümüyle teyit bekliyor. Kuvvet bilgisi kullanıyor. Yalnızca yer değiştirme kullanan ablasyonda AUC-PR 0,37-0,41 (prevalans 0,27): ayırt edici bilgi kuvvet-tabanlı kalıntıdan geliyor.
16. Basit eşik taban çizgisi (LWA_4 maks. mutlak sapma) eklenen gürültüden etkilenmiyor (Spearman 0,9986): öznitelik aralığı (IQR ~14 mm) gürültü genliğinin (<=0,05 mm) çok üstünde. Bu bir hata değil, doğrulandı.
17. Gürültü: plato kalıntılarından (50 örneklik gerçek bloklar) blok-bootstrap, tüm sensörlerde aynı blok indeksi (sensörler arası korelasyon korunur), yalnızca ölçüme eklendi, etiketler sabit. Blok sınırlarında süreksizlik olabilir. Katsayılar x1, x2, x4; her seviye için 3 tekrar.
18. Hiperparametreler önceden sabitlendi, test dosyalarında ayarlanmadı. Eşik seçimi (Youden) yalnızca eğitim dosyalarında iç grup-CV ile yapıldı.
19. İstatistiksel test: ardışık 25 pencerelik blok bootstrap (2000 tekrar). Yalnızca 7 dosya olduğundan güven aralıkları geniştir. GB-eşik farkı gürültüsüzde anlamlı (p=0,003); RF-eşik farkı anlamlı değil (p=0,43). 1x gürültüde hiçbiri 0,05 altında değil.
20. Etiket eşiği duyarlılığı: 0,4'te RF eşik taban çizgisinin altında (0,423 vs 0,504); 0,3'te üçü de taban çizgisinin üstünde ama farklar küçük.
21. Bu bulgular tek bir yapı ve tek yükleme geçmişinden gelir; genellenebilirlik iddiası yapılmamalı.

## Paket doğrulaması ve ek bulgular (son aşama)
22. Öznitelik tanımları Yöntem bölümünde yoktu; kodda kullanılan tanımlar FEATURES.md'de resmileştirildi (Yöntem 3.x'e kopyalanmalı).
23. Yük düzeyi kontrolü: pencere ortalama kuvveti tek başına (ML yok) AUC-PR 0,691, ortalama yer değiştirme 0,663 veriyor (prevalans 0,272). Etiketin büyük kısmı "yapı ne kadar yüklü" bilgisiyle açıklanıyor. RF (0,670) ve LR (0,704) bu temel çizgiyi anlamlı biçimde geçmiyor; GB geçiyor ama sınırda (fark +0,090, GA [0,002; 0,213], p=0,047) ve 1x gerçek gürültüde anlamlılık kayboluyor (p=0,47).
24. Ayrık pencere kontrolü (öznitelikler etiket penceresinden önceki, örtüşmeyen pencereden): GB 0,786 → 0,564, LR 0,702 → 0,639, RF 0,655 → 0,669, eşik 0,648 → 0,651. GB'nin eş zamanlı üstünlüğü büyük ölçüde aynı pencerenin hem etiketi hem özniteliği belirlemesinden kaynaklanıyor (etiket döngüselliği); öncü (erken uyarı) kapasitesine dair kanıt yok. Makalede "tespit" (eş zamanlı) ile "öncü" ayrımı açıkça yapılmalı.
25. Paket yeniden çalıştırıldığında önceki aşamalardaki tüm sayılar birebir yeniden üretildi (ör. GB 0,781, RF 0,670, eşik 0,648).
26. Testler: 8/8 geçti (gerçek veri üzerinde; sentetik veri yok). download_data.py'nin otomatik indirme yolu test edilemedi (OPARA ağ erişimi bu ortamda kapalı); SHA-256 yalnızca sağlanan ZIP'ten hesaplandı.

## Bölüm 4 hazırlığı sırasında yakalanan düzeltmeler (26 Ekim)
27. Pencere uzunluğu duyarlılığı (W = 25/50/75/100) ve gürültü çarpanı genişletmesi (×8–×64) eklendi (scripts/run_extensions.py). Sonuç: GB'nin yalnız-yük taban çizgisine göre üstünlüğü W = 25 ve 50'de ≈ +0,08/+0,09; W = 75'te +0,007; W = 100'de −0,015. Üstünlük W seçimine duyarlıdır. ×8 ve üzeri gürültüde tüm modeller iki taban çizgisinin altına iner.
28. Kütüphane sürümü farkı: oturum yenilenince ortam scikit-learn 1.9.1'e geçmişti; bu, RF/GB AUC-PR değerlerini üçüncü hanede değiştirdi (RF 0,661 yerine 0,670). Orijinal sürümlerle (scikit-learn 1.8.0, NumPy 2.4.4, pandas 3.0.2, SciPy 1.17.1) yeniden koşturulunca W = 50 sonuçları ana tabloyla birebir aynı çıktı. Bölüm 4 yalnızca sabitlenmiş sürümlerle üretilmiş sayıları içerir; requirements.txt sürümleri zaten sabitler; yeni kurulumlarda bu dosya kullanılmalıdır.
29. Python sürümü: ana deney 3.12.3, uzantı deneyleri 3.13.16 ile koşturuldu (kütüphane sürümleri aynı). W = 50 sonuçları birebir örtüştüğü için fark etkisiz görünüyor.
30. Bölüm 4 taslağındaki "LWA_4'ten 1.710 örnek (%1,32) aykırı değer" ifadesi pipeline çıktısıyla (summary.json) uyuşmuyordu; doğru değerler LWA_4 = 1.186 ve LWA_2 = 6 örnektir (0,2 s'ye indirgenmiş veride). Word dosyasında doğrusu kullanıldı. Taslaktaki "LWA_2 ve LWA_5 sıfıra yakın" ifadesi de düzeltildi (madde 5).
31. Kod eki Word dosyalarında "Appendix B" olarak numaralandı (Appendix A = şeffaflık kaydı).
