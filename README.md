# Aircraft Engine Damage Propagation and Remaining Useful Life

NASA C-MAPSS uçak motoru verileri üzerinde kalan kullanım ömrü (Remaining Useful Life, RUL) tahmini için Python araştırma projesi.

Bu sürümde `main.py`, FD001 üzerinde veri analizi, sensör incelemesi, özellik mühendisliği ve regresyon deneyleri yürütür. FD001–FD004 veri dosyaları klasörde bulunsa da mevcut betik FD001 dosyalarını okur.

## İçerik

- Sensör dağılımları, varyans, korelasyon ve motor ömrü incelemesi.
- Hareketli ortalama ve standart sapma özellikleri.
- Üstel hareketli ortalama ve başlangıç seviyesine göre bozulma özellikleri.
- Motor kimliklerine göre eğitim/doğrulama ayrımı.
- Linear Regression, Ridge Regression, Random Forest ve XGBoost karşılaştırmaları.
- MAE, RMSE ve R² değerlendirmeleri.
- XGBoost için motor gruplarını koruyan `GroupKFold` ve `RandomizedSearchCV` ile hiperparametre araması.

## Kurulum

Yerel geliştirme ortamı Python 3.14.5 kullanır. `requirements.txt` mevcut ortamda kurulu bağımlılık sürümlerini listeler.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Çalıştırma

Komutu depo kökünden çalıştırın; veri yolları `data/` klasörüne göredir.

```powershell
.\.venv\Scripts\python.exe main.py
```

Grafik pencereleri sırasıyla açılır; sonraki adıma geçmek için açık grafik penceresini kapatmak gerekebilir. Betiğin sonundaki hiperparametre araması 30 aday ve 5 kat içerir; tüm çalıştırma önemli hesaplama süresi gerektirebilir.

## Veri

Kaynak: [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).

Her ölçüm satırı motor kimliği, çalışma çevrimi, üç çalışma ayarı ve 21 sensör kanalından oluşur. Eğitim motorları arızaya kadar izlenir. Test motorlarının kayıtları daha erken kesilir ve son noktalar için gerçek RUL değerleri ayrı `RUL_FD*.txt` dosyalarında bulunur.

Veri açıklaması `data/readme.txt` içinde korunmuştur. Depodaki MIT lisansı proje kodu içindir; NASA veri dosyaları kaynak veri olarak sunulur ve kaynaklarının koşulları ayrıca geçerlidir.

## Depo kapsamı ve doğrulama

Bu yüklemede çalışma klasöründe bulunan `main.py` ve veri metin dosyaları esas alınmıştır. Önceki araştırma sürümlerine ait uygulamalar, model çıktıları veya makale dosyaları bu sürüme dahil değildir. Ölçülmüş performans sonuçları burada ayrıca yayımlanmamıştır.

Yükleme öncesinde Python sözdizimi kontrol edilmiştir. Tam eğitim ve hiperparametre araması bu yükleme işlemi sırasında yeniden çalıştırılmamıştır.
