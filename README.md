# 💬 Smart Feedback Analyzer
<img width="1910" height="796" alt="image" src="https://github.com/user-attachments/assets/bd14d54a-8715-48b5-ac66-42ee18bea40d" />


**Smart Feedback Analyzer** — müştəri rəylərinin sentimentini (emosional tonunu) və əsas mövzularını avtomatik müəyyən edən AI əsaslı analiz sistemidir.

Layihənin əsas məqsədi onlayn mağazalardan əldə edilən müştəri rəylərini analiz etmək, müştəri məmnuniyyətinin ümumi vəziyyətini müəyyənləşdirmək və nəticələri statistik göstəricilər və vizuallaşdırmalar vasitəsilə təqdim etməkdir.

🌐 **Live Demo:** https://smart-feedback-analyzer-upsaokreqgosjgc7dmuhyq.streamlit.app/

💻 **GitHub Repository:** https://github.com/ismayilovagulnar776-beep/smart-feedback-analyzer

---

## 📌 Layihənin əsas funksiyaları

- **Sentiment Analysis:** Rəylərin Positive, Neutral və Negative kateqoriyalarına ayrılması.
- **Topic Detection:** Rəylərdə qiymət (Price), xidmət (Service), keyfiyyət (Quality) və çatdırılma (Delivery) mövzularının müəyyən edilməsi.
- **Single Review Analysis:** İstifadəçinin daxil etdiyi bir rəyin analiz edilməsi.
- **Batch Analysis:** CSV faylı yükləməklə və ya bir neçə rəyi siyahı şəklində daxil etməklə toplu analiz.
- **Statistical Dashboard:** Analiz edilmiş rəylərin ümumi statistikası, sentiment faizləri və ən çox qeyd olunan mövzular.
- **Confidence Score:** Modelin verdiyi nəticəyə dair etibarlılıq göstəricisinin təqdim edilməsi.
- **Sarcasm Detection:** Sarkastik ifadələrin müəyyən edilməsi və onların real mənasına əsasən qiymətləndirilməsi.
- **Multiple Language Support:** Azərbaycan, İngilis və Rus dillərində rəylərin analizi.
- **Export Results:** Nəticələrin JSON və CSV formatlarında əldə edilməsi.

## ⚙️ Texnologiyalar

| Texnologiya | İstifadə məqsədi |
|---|---|
| Python | Əsas proqramlaşdırma dili |
| Streamlit | İstifadəçi interfeysi və dashboard |
| Google Gemini API | AI əsaslı mətn analizi |
| Pydantic | Model nəticələrinin struktur və format baxımından yoxlanılması |
| Pandas | Məlumatların emalı və statistik analiz |
| Pytest | Avtomatlaşdırılmış testlər |
| Python-dotenv | API açarlarının mühit dəyişənlərində saxlanılması |

## 🧠 Model seçimi və əsaslandırılması

Layihədə **Google Gemini API** istifadə edilmişdir.

Modelin seçilməsinin əsas səbəbi Azərbaycan dilindəki rəyləri, danışıq ifadələrini, konteksti və sarkastik cümlələri analiz etmək qabiliyyətidir.

Gemini seçiminin əsas üstünlükləri:

1. **Dil dəstəyi:** Azərbaycan dilində, o cümlədən diakritik işarələrsiz yazılmış mətnləri analiz edə bilir.
2. **Çoxfunksiyalı analiz:** Eyni sorğu vasitəsilə sentiment, mövzu, confidence score və sarkazm haqqında nəticə əldə edilir.
3. **Kontekstin anlaşılması:** Sözlərin yalnız müsbət və ya mənfi olmasına deyil, cümlənin ümumi mənasına əsaslanır.
4. **JSON Output:** Nəticələrin strukturlaşdırılmış JSON formatında qaytarılması və proqram daxilində emalı mümkündür.
5. **Sürətli implementasiya:** Böyük həcmli etiketlənmiş dataset toplamaq və ayrıca Machine Learning modeli öyrətmək tələb olunmur.

**Alternativlərin qiymətləndirilməsi:**

- **Scikit-learn (TF-IDF + Logistic Regression):** Azərbaycan dilində kifayət qədər keyfiyyətli və etiketlənmiş məlumatların məhdudluğu, eləcə də kontekst və sarkazmın müəyyən edilməsində çətinliklər səbəbindən əsas model kimi seçilməmişdir.
- **Hugging Face:** Çoxdilli modellər alternativ kimi nəzərdən keçirilmiş, lakin bu layihədə sentiment və mövzuların eyni vaxtda kontekstual müəyyən edilməsi üçün Gemini daha uyğun hesab edilmişdir.

Modelin cavablarının daha stabil olması üçün `temperature=0` parametrindən və JSON output rejimindən istifadə edilir.

##  Sistem arxitekturası

Sistem aşağıdakı ardıcıllıqla işləyir:

**Input → Preprocessing → AI Analysis → Validation → Output → Statistics**

1. **Input:** İstifadəçi rəy mətnini daxil edir və ya CSV faylı yükləyir.
2. **Preprocessing:** Mətn təmizlənir, yoxlanılır və dil xüsusiyyətləri müəyyən edilir.
3. **AI Analysis:** Hazırlanmış mətn Google Gemini API vasitəsilə analiz olunur.
4. **Validation:** Pydantic vasitəsilə modeldən gələn cavabın gözlənilən struktura uyğunluğu yoxlanılır.
5. **Output:** Sentiment, mövzular, confidence score və sarkazm nəticəsi əldə edilir.
6. **Statistics:** Analiz nəticələri ümumiləşdirilir və dashboard üzərində vizuallaşdırılır.

### İş axını

```
┌──────────┐   ┌──────────────┐   ┌─────────────────────┐   ┌────────────┐   ┌──────────┐
│ Rəy mətni│ → │ preprocess.py│ → │ analyzer.py         │ → │ schemas.py │ → │ stats.py │ → app.py
│ (mətn/CSV)│   │ təmizləmə,   │   │ prompt + Gemini API │   │ Pydantic   │   │ ton %,   │   (interfeys,
└──────────┘   │ yoxlama, dil │   │ JSON, retry, keş    │   │ yoxlaması  │   │ mövzu sayı│    JSON/CSV)
               └──────────────┘   └─────────────────────┘   └────────────┘   └──────────┘
                                          ▲
                                  baseline.py (açar söz rejimi, API lazım deyil)
```

### Layihə strukturu

```
smart-feedback-analyzer/
├── .streamlit/
│   └── config.toml        # Streamlit görünüş və server ayarları
├── data/
│   ├── sample_reviews.csv # demo üçün nümunə rəylər (toplu analiz)
│   └── test_set.csv       # 20 əl ilə etiketlənmiş test nümunəsi (evaluate.py üçün)
├── results/
│   └── .gitkeep           # evaluate.py nəticələri buraya yazılır
├── src/
│   ├── __init__.py
│   ├── preprocess.py      # mətnin təmizlənməsi, boş/uzun mətn yoxlaması, dilin təyini
│   ├── analyzer.py        # Gemini API çağırışı, prompt, JSON parse, retry
│   ├── baseline.py        # açar söz qaydaları (müqayisə və API-siz rejim)
│   ├── schemas.py         # Pydantic sxemi (icazəli ton və mövzular)
│   └── stats.py           # ton faizləri, mövzu sayları, orta confidence
├── tests/
│   ├── test_analyzer.py   # analyzer testləri (LLM mock edilir)
│   ├── test_evaluate.py   # qiymətləndirmə metriklərinin testləri
│   ├── test_preprocess.py # təmizləmə və yoxlama testləri
│   └── test_stats.py      # statistika hesablamalarının testləri
├── .env.example           # API açarı şablonu (real açar yoxdur)
├── .gitignore             # .env və secrets GitHub-a yüklənmir
├── app.py                 # Streamlit interfeysi (giriş nöqtəsi)
├── evaluate.py            # test setində dəqiqlik, baseline müqayisəsi, ablation
├── pytest.ini             # pytest konfiqurasiyası
├── requirements.txt       # asılılıqlar
└── README.md
```

### Modulların məsuliyyəti

| Modul | Rolu |
|---|---|
| `app.py` | Giriş nöqtəsi: istifadəçi girişi, rejim seçimi (Gemini / Baseline), nəticə və qrafiklər |
| `src/preprocess.py` | Mətni təmizləyir, boş və ya həddindən uzun girişi rədd edir |
| `src/analyzer.py` | Yeganə yer ki, Gemini ilə əlaqə qurur. Başqa modelə keçmək üçün yalnız bu fayl dəyişir |
| `src/schemas.py` | Model cavabının formatını yoxlayır, uyğun gəlməyən cavabı qəbul etmir |
| `src/baseline.py` | API-siz müqayisə nöqtəsi |
| `src/stats.py` | Toplu nəticələrdən ümumi statistika çıxarır |
| `evaluate.py` | `data/test_set.csv` üzərində iki yanaşmanı müqayisə edir |


### Demo Dataset (`sample_reviews.csv`)

`data/sample_reviews.csv` faylında Kaggle platformasından əldə edilmiş [Flipkart Product Customer Reviews Dataset](https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset) kolleksiyasından seçilmiş və Azərbaycan dilinə tərcümə edilmiş 45 məhsul rəyi yer alır.

**Vacib qeyd:** Orijinal datasetdə sentiment etiketləri əsasən məhsullara verilən ulduz reytinqlərinə əsaslanır. Buna görə bəzi hallarda etiketlər rəy mətninin faktiki emosional məzmunu ilə uyğun gəlmir. Məsələn, mənfi məzmunlu bir rəy yüksək ulduz reytinqinə görə `positive` kimi etiketlənmiş ola bilər.

Bu layihədə modelin analiz prosesi zamanı orijinal sentiment etiketlərindən və ulduz reytinqlərindən istifadə edilmir. Gemini modeli yalnız rəy mətnini analiz edərək sentiment və mövzu kateqoriyalarını müəyyən edir.

Bu səbəbdən `sample_reviews.csv` yalnız toplu analiz (batch analysis) funksiyasını nümayiş etdirmək üçün istifadə olunur. Orijinal etiketlər modelin dəqiqliyini ölçmək üçün etalon kimi qəbul edilmir. Modelin qiymətləndirilməsi üçün ayrıca hazırlanmış və yoxlanılmış 20 nümunədən ibarət `data/test_set.csv` istifadə olunur.

**Dataset source:** [Kaggle – Flipkart Product Customer Reviews Dataset](https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset)


## 📊 Modelin yoxlanılması və qiymətləndirilməsi

Modelin nəticələrinin yoxlanılması üçün **20 əl ilə etiketlənmiş test nümunəsindən** ibarət test dataset hazırlanmışdır.

Test nümunələri aşağıdakı kateqoriyaları əhatə edir:

- Azərbaycan dilində rəylər – 9 nümunə
- İngilis dilində rəylər – 3 nümunə
- Diakritik işarələrsiz Azərbaycan dili – 2 nümunə
- Sarkastik rəylər – 4 nümunə
- Qarışıq məzmunlu rəylər – 2 nümunə

Test məlumatlarının etiketləri modelin nəticələri əldə edilməzdən əvvəl müəyyən edilmişdir.

Modelin performansını qiymətləndirmək üçün aşağıdakı metriklərdən istifadə olunur:

- **Sentiment Accuracy:** Sentiment kateqoriyalarının düzgün müəyyən edilmə faizi.
- **Macro F1-score:** Hər bir sentiment sinfinin nəticələrinin bərabər əhəmiyyətlə qiymətləndirilməsi.
- **Topic F1-score (Micro):** Mövzuların müəyyən edilməsinin ümumi performansı.
- **Sarcasm Accuracy:** Sarkastik rəylərin düzgün müəyyən edilmə faizi.

 <img width="1032" height="351" alt="image" src="https://github.com/user-attachments/assets/b7e8f098-0cd8-4cea-a4c9-e780fbee5a59" />
 <img width="1033" height="336" alt="image" src="https://github.com/user-attachments/assets/b08f6cd0-1e4a-4892-bdd1-d5264bcc063d" />


 ### Sarkazm qaydalarının təsirinin yoxlanılması (Ablation Testing)

Sarkazm qaydalarının modelin performansına təsirini ölçmək üçün eyni 20 test nümunəsi iki fərqli rejimdə qiymətləndirilmişdir:

- **Rules Enabled:** Gemini modelinə sarkazmı müəyyənləşdirmək üçün əlavə qaydalar təqdim edilmişdir.
- **Rules Disabled:** Eyni model əlavə sarkazm qaydaları olmadan işlədilmişdir.

#### Müqayisəli nəticələr

| Evaluation Metric | Rules Enabled | Rules Disabled |
|---|---:|---:|
| Sentiment Accuracy | 100.0% | 95.0% |
| Sentiment Macro F1 | 1.000 | 0.955 |
| Topic Precision (Micro) | 0.941 | 0.939 |
| Topic Recall (Micro) | 1.000 | 0.969 |
| Topic F1 (Micro) | 0.970 | 0.954 |
| Topic Exact Match | 95.0% | 90.0% |
| Sarcasm Accuracy | 100.0% (4/4) | 75.0% (3/4) |

#### Əsas müşahidələr

1. Sarkazm qaydaları aktiv olduqda sentiment accuracy 100% olmuşdur. Qaydalar deaktiv olduqda isə bu göstərici 95%-ə düşmüşdür.
2. Sarkazmın müəyyən edilməsində qaydalar aktiv olduqda 4 nümunənin hamısı düzgün təsnif edilmişdir. Qaydalar deaktiv olduqda isə 4 nümunədən 3-ü düzgün müəyyən edilmişdir.
3. Qaydalar deaktiv olduqda aşağıdakı sarkastik rəy səhvən Positive kimi təsnif edilmişdir:

   *"Əla, sifarişim cəmi 3 həftəyə gəldi!"*

4. Topic F1 göstəricisi qaydalar aktiv olduqda 0.970, deaktiv olduqda isə 0.954 olmuşdur.

**Sarkazm nəticəsi:** Model 20 nümunədən ibarət test dəstindəki 4 sarkastik rəyin hamısını düzgün müəyyən etmişdir (4/4, 100%). Qiymətləndirmə yalnız 20 nümunədən, o cümlədən 4 sarkastik rəydən ibarət olduğuna görə nəticələr ilkin eksperimental göstəricilər hesab edilməlidir. Daha böyük və müxtəlif test datasetində əlavə yoxlama tələb olunur.

**Sentiment Confusion Matrix**

| Actual / Predicted | Positive | Neutral | Negative |
|---|---:|---:|---:|
| Positive | 6 | 0 | 0 |
| Neutral | 0 | 5 | 0 |
| Negative | 0 | 0 | 9 |

**Nəticə:** Gemini modeli sarkazm qaydaları aktiv olduqda 20 nümunədən ibarət test dəstində bütün rəylərin sentiment kateqoriyasını düzgün müəyyən etmişdir (Accuracy: 100%, Macro F1: 1.000). Mövzu müəyyənləşdirilməsində Micro F1-score 0.970 olmuşdur. Qeyd etmək vacibdir ki, bu nəticələr kiçik və məhdud test dəstində əldə edilmişdir. Real istifadə şəraitində daha müxtəlif və mürəkkəb rəylər səbəbindən modelin göstəriciləri daha aşağı ola bilər. Buna görə nəticələr ümumi performans zəmanəti deyil, ilkin eksperimental göstəricilər kimi qiymətləndirilməlidir.

 ### Gemini nəticələri (20 test nümunəsi)
Aşağıdakı cədvəl tətbiqin çıxışıdır (Gemini, sarkazm qaydaları yandırılmış).
<img width="1441" height="470" alt="image" src="https://github.com/user-attachments/assets/2206cbeb-713c-447f-ba44-b6f11469ae4e" />



| # | Rəy | Ton | Mövzu | Etibarlılıq | Qeyd |
|---|---|---|---|---|---|
| 1 | Məhsul çox keyfiyyətlidir, tövsiyə edirəm. | POSITIVE | Keyfiyyət | 0.95 | |
| 2 | Çatdırılma çox sürətli oldu, kuryer də çox nəzakətli idi. | POSITIVE | Çatdırılma, Xidmət | 0.98 | |
| 3 | Qiymət çox bahadır, bu keyfiyyətə dəyməz. | NEGATIVE | Qiymət, Keyfiyyət | 0.92 | |
| 4 | Sifarişim 2 həftə gec gəldi, dəstək xidməti isə zəngə cavab vermir. | NEGATIVE | Çatdırılma, Xidmət | 0.96 | |
| 5 | Məhsul gələndə qırıq idi, pulumu geri istəyirəm. | NEGATIVE | Keyfiyyət, Xidmət, Çatdırılma | 0.99 | |
| 6 | Məhsul normaldır, nə yaxşı, nə pis. | NEUTRAL | Keyfiyyət | 0.85 | |
| 7 | Bu qiymətə belə məhsul tapmaq çətindir, çox razı qaldım. | POSITIVE | Qiymət, Keyfiyyət | 0.94 | |
| 8 | Satıcı sualıma tez cavab verdi, çox köməkçi oldular. | POSITIVE | Xidmət | 0.97 | |
| 9 | Great quality and fast shipping, totally worth the price. | POSITIVE | Keyfiyyət, Çatdırılma, Qiymət | 0.98 | |
| 10 | The package arrived damaged and customer support ignored my emails. | NEGATIVE | Çatdırılma, Xidmət | 0.95 | |
| 11 | It's okay, does what it says. Nothing special. | NEUTRAL | Keyfiyyət | 0.85 | |
| 12 | Qiymət orta səviyyədədir, xüsusi bir şey yoxdur. | NEUTRAL | Qiymət | 0.88 | |
| 13 | catdirilma cox gec oldu, mehsul da xarab cixdi | NEGATIVE | Çatdırılma, Keyfiyyət | 0.98 | |
| 14 | mehsul super keyfiyyetlidir, qiymeti de ucuzdur | POSITIVE | Keyfiyyət, Qiymət | 0.96 | |
| 15 | Əla, sifarişim cəmi 3 həftəyə gəldi! | NEGATIVE | Çatdırılma | 0.85 | Sarkazm |
| 16 | Nə gözəl xidmət, 5 dəfə zəng etdim, heç kim açmadı. | NEGATIVE | Xidmət | 0.82 | Sarkazm |
| 17 | Oh great, another phone that dies after two days. Love it. | NEGATIVE | Keyfiyyət | 0.80 | Sarkazm |
| 18 | Bəh-bəh, qiymət göyə ucalır, keyfiyyət isə yerin dibinə. | NEGATIVE | Qiymət, Keyfiyyət | 0.83 | Sarkazm |
| 19 | Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir. | NEUTRAL | Çatdırılma, Keyfiyyət | 0.85 | |
| 20 | Qiymət əlverişlidir, amma xidmət səviyyəsi aşağıdır. | NEUTRAL | Qiymət, Xidmət | 0.85 | |

### Baseline nəticələri (20 test nümunəsi)

Eyni 20 rəy açar söz qaydaları ilə (`src/baseline.py`) analiz edildi.
<img width="1435" height="482" alt="image" src="https://github.com/user-attachments/assets/cd42a432-5520-4b6c-8070-2d7f4952499c" />


| # | Rəy | Baseline ton | Baseline mövzu | Baseline etibarlılıq | Gemini ton | Uyğunluq |
|---|---|---|---|---|---|---|
| 1 | Məhsul çox keyfiyyətlidir, tövsiyə edirəm. | POSITIVE | Keyfiyyət | 1.00 | POSITIVE | ✅ |
| 2 | Çatdırılma çox sürətli oldu, kuryer də çox nəzakətli idi. | POSITIVE | Çatdırılma | 1.00 | POSITIVE | ✅ |
| 3 | Qiymət çox bahadır, bu keyfiyyətə dəyməz. | NEUTRAL | Qiymət, Keyfiyyət | 0.34 ⚠️ | NEGATIVE | ❌ |
| 4 | Sifarişim 2 həftə gec gəldi, dəstək xidməti isə zəngə cavab vermir. | NEGATIVE | Xidmət, Çatdırılma | 1.00 | NEGATIVE | ✅ |
| 5 | Məhsul gələndə qırıq idi, pulumu geri istəyirəm. | NEUTRAL | Qiymət | 0.34 ⚠️ | NEGATIVE | ❌ |
| 6 | Məhsul normaldır, nə yaxşı, nə pis. | NEUTRAL | — | 0.50 ⚠️ | NEUTRAL | ✅ |
| 7 | Bu qiymətə belə məhsul tapmaq çətindir, çox razı qaldım. | POSITIVE | Qiymət | 1.00 | POSITIVE | ✅ |
| 8 | Satıcı sualıma tez cavab verdi, çox köməkçi oldular. | NEUTRAL | Xidmət | 0.34 ⚠️ | POSITIVE | ❌ |
| 9 | Great quality and fast shipping, totally worth the price. | POSITIVE | Qiymət, Keyfiyyət, Çatdırılma | 1.00 | POSITIVE | ✅ |
| 10 | The package arrived damaged and customer support ignored my emails. | NEGATIVE | Xidmət, Çatdırılma | 1.00 | NEGATIVE | ✅ |
| 11 | It's okay, does what it says. Nothing special. | NEUTRAL | — | 0.34 ⚠️ | NEUTRAL | ✅ |
| 12 | Qiymət orta səviyyədədir, xüsusi bir şey yoxdur. | NEUTRAL | Qiymət | 0.34 ⚠️ | NEUTRAL | ✅ |
| 13 | catdirilma cox gec oldu, mehsul da xarab cixdi | NEGATIVE | Keyfiyyət, Çatdırılma | 1.00 | NEGATIVE | ✅ |
| 14 | mehsul super keyfiyyetlidir, qiymeti de ucuzdur | POSITIVE | Qiymət, Keyfiyyət | 1.00 | POSITIVE | ✅ |
| 15 | Əla, sifarişim cəmi 3 həftəyə gəldi! | POSITIVE | Çatdırılma | 1.00 | NEGATIVE | ❌ sarkazm |
| 16 | Nə gözəl xidmət, 5 dəfə zəng etdim, heç kim açmadı. | POSITIVE | Xidmət | 1.00 | NEGATIVE | ❌ sarkazm |
| 17 | Oh great, another phone that dies after two days. Love it. | POSITIVE | — | 1.00 | NEGATIVE | ❌ sarkazm |
| 18 | Bəh-bəh, qiymət göyə ucalır, keyfiyyət isə yerin dibinə. | NEUTRAL | Qiymət, Keyfiyyət | 0.34 ⚠️ | NEGATIVE | ❌ sarkazm |
| 19 | Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir. | NEUTRAL | Keyfiyyət, Çatdırılma | 0.50 ⚠️ | NEUTRAL | ✅ |
| 20 | Qiymət əlverişlidir, amma xidmət səviyyəsi aşağıdır. | POSITIVE | Qiymət, Xidmət | 1.00 | NEUTRAL | ❌ |

⚠️ = interfeysdə "Yoxla" xəbərdarlığı verilən rəylər.

### Baseline ilə Gemini nəticələrinin müqayisəsi

**Ümumi paylanma (20 rəy):**

| Ton | Baseline | Gemini |
|---|---|---|
| Positive | 45% (9) | 30% (6) |
| Neutral | 40% (8) | 25% (5) |
| Negative | 15% (3) | 45% (9) |

Baseline 20 rəyin 8-də Gemini ilə fərqli ton verib (12/20 uyğunluq). Ən vacib fərq: **Baseline mənfi rəyləri 3 dəfə az tapır** (15% ilə 45%). Real mağaza üçün bu, şikayətlərin gizlənməsi deməkdir.

**Baseline-ın səhv etdiyi hallar:**

1. **Sarkazm (4 rəy: #15–#18):** Baseline "əla", "gözəl", "great", "love" kimi müsbət sözlərə baxıb sarkastik rəyləri Positive (və ya Neutral) hesab edir. Ən təhlükəlisi #15, #16, #17-də etibarlılığın **1.00** olmasıdır: sistem səhv cavabına tam əmindir.
2. **Qarışıq rəy (#20):** müsbət söz ("əlverişlidir") üstün gəlir, "xidmət səviyyəsi aşağıdır" hissəsi nəzərə alınmır.
3. **Siyahıda olmayan ifadələr (#3, #5, #8):** "dəyməz", "qırıq idi", "tez cavab verdi" açar sözlər siyahısında olmadığı üçün Neutral qalır.
4. **Mövzu səhvi (#5):** "pulumu geri istəyirəm" cümləsində "pul" sözünə görə mövzu Qiymət təyin edilib, əslində söhbət məhsulun qırıq gəlməsindən gedir.
5. **Mövzusuz rəylər (#6, #11, #17):** heç bir açar söz tapılmadıqda mövzu boş qalır.

**Baseline-ın etibarlılıq göstəricisi:** 8 rəyə "Yoxla" xəbərdarlığı verilib. Baseline-ın Gemini ilə uyğun gəlməyən 8 cavabından 4-ü (#3, #5, #8, #18) bu xəbərdarlıqla tutulub, qalan 4-ü (#15, #16, #17, #20) isə 1.00 etibarlılıqla verilib. Yəni **etibarlılıq göstəricisi baseline-da etibarlı deyil**: ən ağır səhvlər (sarkazm) ən yüksək əminliklə gəlir.

**Nəticə:** Açar söz qaydaları sadə və birmənalı rəylərdə (#1, #2, #4, #7, #9, #10, #13, #14) Gemini ilə eyni cavab verir. Fərq kontekst tələb edən hallarda (sarkazm, qarışıq rəy, siyahıda olmayan ifadə) yaranır. Bu da LLM seçimini əsaslandırır.


##  Sarkazm probleminin idarə edilməsi
<img width="1316" height="770" alt="image" src="https://github.com/user-attachments/assets/00592b78-c7ef-4e48-92af-bfd751566b0e" />


Sentiment Analysis zamanı qarşılaşılan əsas çətinliklərdən biri sarkazmdır.

Məsələn:

> "Əla, sifarişim cəmi 3 həftəyə gəldi!"

Bu cümlədə "Əla" sözü müsbət məna daşısa da, ümumi kontekst mənfidir. Sadə açar sözlərə əsaslanan sistem belə rəyi səhvən Positive kimi qiymətləndirə bilər.

Bu problemin idarə edilməsi üçün bir neçə yanaşma tətbiq edilmişdir:

**1. Context-based Prompting**

Modelə yalnız ayrı-ayrı sözlərə deyil, cümlənin ümumi mənasına və təsvir edilən hadisələrə əsaslanmaq tapşırılır.

**2. Sarkazmın ayrıca müəyyən edilməsi**

Nəticədə `is_sarcastic` adlı əlavə sahə istifadə olunur. Bu sahə rəyin sarkastik olub-olmadığını göstərir.

**3. Confidence Limit**

Sarkastik rəylər üçün confidence score 0.85 ilə məhdudlaşdırılır. Sarkastik və ya confidence score 0.6-dan aşağı olan rəylər əlavə insan yoxlaması üçün işarələnir.

**4. Ablation Testing**

Sarkazm qaydalarının modelin nəticələrinə təsirini ölçmək üçün həmin qaydalar aktiv və deaktiv vəziyyətdə müqayisə edilir.

**5. İnsan yoxlaması**

Sarkazmın müəyyən edilməsi kontekstdən və mədəni xüsusiyyətlərdən asılı olduğuna görə bütün hallarda düzgün nəticəyə zəmanət vermək mümkün deyil. Buna görə şübhəli rəylərin insan tərəfindən yoxlanılması tövsiyə olunur.

**Sarkazm nəticəsi:** Model 20 nümunədən ibarət test dəstindəki 4 sarkastik rəyin hamısını düzgün müəyyən etmişdir (4/4, 100%). Bu göstərici kiçik test dəstinə aiddir və daha böyük, müxtəlif rəylər üzərində əlavə yoxlama tələb edir.

##  Quraşdırma və işə salma

Layihəni iki yolla işlətmək olar: **Streamlit Cloud-da deploy** (canlı demo bu yolla işləyir) və **lokal kompüterdə**.

### A. Streamlit Cloud-da deploy (canlı demo)

Bu layihə aşağıdakı ardıcıllıqla yerləşdirilib:

1. **Kod yazılır (VS Code):** layihə VS Code-da hazırlanıb.
2. **GitHub-a yüklənir:** terminaldan `git add`, `git commit`, `git push` ilə kod public repoya göndərilir. API açarı repoya düşmür (`.env` `.gitignore`-dadır).
3. **Streamlit Cloud-da tətbiq yaradılır:** [share.streamlit.io](https://share.streamlit.io) → **Create app** → GitHub repo seçilir → əsas fayl kimi `app.py` göstərilir → **Deploy**. Streamlit `requirements.txt`-dəki kitabxanaları özü quraşdırır.
4. **Secrets əlavə edilir:** tətbiqdə **Manage app → Settings → Secrets** bölməsinə aşağıdakı parametrlər yazılır:

```toml
GEMINI_API_KEY = "your_api_key_here"
GEMINI_MODEL = "gemini-3.5-flash-lite"
BATCH_SIZE = 8
REQUEST_DELAY = 0.5
```

| Parametr | Mənası |
|---|---|
| `GEMINI_API_KEY` | Google AI Studio-dan alınan API açarı ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) |
| `GEMINI_MODEL` | İstifadə olunan Gemini modeli. Kodu dəyişmədən model buradan dəyişdirilə bilər |
| `BATCH_SIZE` | Toplu analizdə bir API sorğusunda göndərilən rəy sayı (xərc və limitə qənaət) |
| `REQUEST_DELAY` | Sorğular arasında gözləmə (saniyə), free tier limitlərinə (429 xətası) düşməmək üçün |

5. **Save** edildikdən sonra tətbiq avtomatik yenidən başlayır və işləyir.


### B. Lokal kompüterdə işə salma

**1. Repository-ni klonlayın:**

```bash
git clone https://github.com/ismayilovagulnar776-beep/smart-feedback-analyzer.git
cd smart-feedback-analyzer
```

**2. Virtual environment yaradın:**

Virtual environment layihə kitabxanalarını kompüterdəki digər Python layihələrindən ayırır.

```bash
python -m venv venv
```

Aktivləşdirin:

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

**3. Kitabxanaları quraşdırın:**

```bash
pip install -r requirements.txt
```

**4. API açarını əlavə edin:**

`.env.example` faylının surətini `.env` adı ilə yaradın.

Windows:

```bash
copy .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

`.env` faylına açarı yazın:

```env
GEMINI_API_KEY=your_api_key_here
```

**5. Tətbiqi işə salın:**

```bash
streamlit run app.py
```

Tətbiq `http://localhost:8501` ünvanında açılacaq.


##  Testlərin işə salınması

Vahid testlər (API lazım deyil, LLM mock edilir):

```bash
pytest
```

Modelin qiymətləndirilməsi:

```bash
python evaluate.py                    # baseline + Gemini + sarkazm ablation
python evaluate.py --mode baseline    # yalnız baseline (açar lazım deyil)
python evaluate.py --mode ablation    # sarkazm qaydalarının təsiri
```

Nəticələr `results/` qovluğuna yazılır.
##  Məhdudiyyətlər

Layihənin mövcud versiyasında bəzi məhdudiyyətlər mövcuddur:

- Test datasetinin kiçik olması nəticələrin ümumiləşdirilməsini məhdudlaşdırır.
- Sarkazmın müəyyən edilməsi bütün hallarda dəqiq olmaya bilər.
- Gemini API istifadəsi internet bağlantısından və API limitlərindən asılıdır.
- Confidence Score tam kalibrasiya edilmiş ehtimal göstəricisi deyil.
- Qarışıq məzmunlu rəylər üçün Neutral kateqoriyası qəbul edilmişdir.
- Dilin müəyyənləşdirilməsi sadələşdirilmiş qaydalara əsaslanır.

##  Gələcək təkmilləşdirmələr

- Daha böyük və keyfiyyətli Azərbaycan dilli datasetin hazırlanması.
- Confidence Score üçün calibration metodlarının tətbiqi.
- Hugging Face modelləri əsasında lokal analiz alternativinin yaradılması.
- FastAPI vasitəsilə REST API endpoint-lərinin əlavə edilməsi.
- İstifadəçi düzəlişlərinin saxlanılması və gələcək analizlərdə nəzərə alınması.
- Daha geniş test datasetləri ilə modelin qiymətləndirilməsi.

---

