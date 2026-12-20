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
│   └── config.toml          # Streamlit görünüş və server ayarları
├── data/
│   ├── sample_reviews.csv   # Demo üçün nümunə rəylər (toplu analiz)
│   ├── test_set.csv         # 20 əl ilə etiketlənmiş test nümunəsi
│   ├── test_set_2.csv       # 44 əl ilə etiketlənmiş rəy (müstəqil sarkazm yoxlaması və ablation testi)
│   └── test_set_ru.csv      # 38 rusdilli rəy (rus dili üzrə ayrıca qiymətləndirmə)
├── results/
│   └── .gitkeep             # evaluate.py nəticələri buraya yazılır
├── src/
│   ├── __init__.py
│   ├── preprocess.py        # Mətnin təmizlənməsi, boş/uzun mətn yoxlaması, dilin təyini
│   ├── analyzer.py          # Gemini API çağırışı, prompt, JSON parse, retry
│   ├── baseline.py          # Açar söz qaydaları (müqayisə və API-siz rejim)
│   ├── schemas.py           # Pydantic sxemi (icazəli ton və mövzular)
│   └── stats.py             # Ton faizləri, mövzu sayları, orta confidence
├── tests/
│   ├── test_analyzer.py     # Analyzer testləri (LLM mock edilir)
│   ├── test_evaluate.py     # Qiymətləndirmə metriklərinin testləri
│   ├── test_preprocess.py   # Təmizləmə və yoxlama testləri
│   └── test_stats.py        # Statistika hesablamalarının testləri
├── .env.example             # API açarı şablonu (real açar yoxdur)
├── .gitignore               # .env və secrets GitHub-a yüklənmir
├── app.py                   # Streamlit interfeysi (giriş nöqtəsi)
├── evaluate.py              # Test setində dəqiqlik, baseline müqayisəsi, ablation
├── pytest.ini               # Pytest konfiqurasiyası
├── requirements.txt         # Asılılıqlar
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

Layihədə toplu rəy analizini nümayiş etdirmək üçün Kaggle platformasında yayımlanan [Flipkart Product Customer Reviews Dataset] istifadə edilmişdir.

Orijinal dataset 205 mindən çox məhsul rəyindən ibarətdir və məhsul adı, qiyməti, müştəri reytinqi, rəy mətni, rəy xülasəsi və sentiment etiketi kimi məlumatları ehtiva edir. Layihə üçün həmin datasetdən 45 rəy seçilmiş, nümunələr Azərbaycan dilinə tərcümə edilərək `data/sample_reviews.csv` faylında saxlanılmışdır. Nümunələr müxtəlif sentiment kateqoriyalarını əhatə edir.

Orijinal datasetdəki sentiment etiketlərinin bir qismi rəy mətninin emosional məzmunu ilə uyğun gəlmədiyindən, həmin etiketlər modelin qiymətləndirilməsi üçün etibarlı etalon hesab edilmir. Layihədə Gemini modeli rəyləri mətnin özünə əsasən analiz edir.

sample_reviews.csv toplu analiz funksiyasını nümayiş etdirmək, data/test_set.csv isə modelin nəticələrini qiymətləndirmək üçün istifadə olunur.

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


## Sarkazm aşkarlama qaydalarının müstəqil qiymətləndirilməsi

### 1. Testin məqsədi

Bu mərhələdə əsas məqsəd layihədə istifadə olunan sarkazm aşkarlama qaydalarının effektivliyini müstəqil test dataset-i üzərində yoxlamaqdır. Belə bir yoxlamanın aparılmasının səbəbi modelin yalnız qaydalar hazırlanarkən istifadə edilmiş ifadələri tanımaqla kifayətlənmədiyini, fərqli sözlər, ifadələr və cümlə quruluşları vasitəsilə bildirilən sarkazmı da aşkarlaya bildiyini müəyyən etməkdir.

Sarkazm çox zaman birbaşa mənfi ifadələrlə deyil, zahirən müsbət görünən, lakin əslində narazılıq, ironiya və ya tənqid bildirən cümlələrlə ifadə olunur. Buna görə də sistemin sarkazmı adi müsbət və mənfi rəylərdən fərqləndirməsi vacibdir.

Bu məqsədlə sarkazm qaydalarının hazırlanmasında istifadə edilməyən, fərqli ifadə və cümlə quruluşlarına malik nümunələrdən ibarət ayrıca test dataset-i əsasında qiymətləndirmə aparılır.

### 2. Test dataset-i: `data/test_set_2.csv`

`test_set_2.csv` sarkazm aşkarlama qaydalarını müstəqil yoxlamaq üçün hazırlanmış, **əl ilə etiketlənmiş ikinci test dəstidir**. Dataset-də **azərbaycan, ingilis və rus dillərində** müştəri rəyləri var. Rəylər e-ticarət mühitindədir və məhsul keyfiyyəti, çatdırılma, xidmət və qiymət mövzularına aiddir. Dataset `evaluate.py` tərəfindən istifadə olunur.

#### Sütunlar

| Sütun | Təsvir |
|---|---|
| `text` | Müştəri rəyinin mətni |
| `sentiment` | Əsl ton: `positive` / `negative` |
| `topics` | Rəyin mövzuları (`quality`, `delivery`, `service`, `price`). Birdən çox mövzu `;` ilə ayrılır |
| `category` | Nümunənin növü: `sarcasm`, `praise_control` və ya `negative_control` |
| `is_sarcastic` | Rəyin sarkastik olub-olmadığı: `True` / `False` |

#### Tərkibi

Dataset-də cəmi **44 nümunə** var: **23 sarkastik** və **21 sarkastik olmayan**.

| Kateqoriya | Say | Təsvir |
|---|---:|---|
| `sarcasm` | 23 | Zahirən tərif kimi görünən, əslində narazılıq bildirən rəylər (ton: `negative`) |
| `praise_control` | 14 | Səmimi müsbət rəylər. Sistemin həqiqi tərifi sarkazm kimi qəbul etmədiyini yoxlayır |
| `negative_control` | 7 | Açıq mənfi, sarkastik olmayan rəylər. Sistemin hər şikayəti sarkazm saymadığını yoxlayır |

#### Dil bölgüsü

| Dil | Cəmi | Sarkastik | Sarkastik olmayan |
|---|---:|---:|---:|
| Azərbaycan | 26 | 14 | 12 |
| İngilis | 14 | 7 | 7 |
| Rus | 4 | 2 | 2 |
| **Cəmi** | **44** | **23** | **21** |

Dataset-dəki sarkastik rəylər qaydaların hazırlanması zamanı istifadə edilmiş nümunələrdən fərqli ifadələrlə qurulmuşdur. Bu, sistemin yalnız müəyyən söz birləşmələrinə və əvvəlcədən tanış olduğu cümlələrə əsaslanıb-əsaslanmadığını yoxlamağa imkan verir.

Müsbət nəzarət rəyləri adi tərif və razılıq bildirən ifadələrdən, mənfi nəzarət rəyləri isə sarkazm ehtiva etmədən narazılıq və mənfi təcrübə bildirən ifadələrdən ibarətdir. Bu iki nəzarət kateqoriyasının məqsədi sistemin hər müsbət və ya mənfi rəyi avtomatik olaraq sarkazm kimi təsnif etməsinin qarşısını almaq və onun fərqləndirmə qabiliyyətini qiymətləndirməkdir.

### 3. Sarkazm qaydalarının müstəqil yoxlanılması

Test zamanı əsas diqqət yeni sarkastik ifadələrin düzgün aşkarlanmasına yönəldilir. Bunun üçün sistemə daxil edilən rəylərin əvvəlcədən hazırlanmış sarkazm qaydalarına uyğun olub-olmadığı və modelin həmin qaydalar vasitəsilə sarkazmı müəyyənləşdirə bilməsi yoxlanılır.

Qiymətləndirmə zamanı aşağıdakı məqamlar nəzərə alınır:

- Fərqli söz və ifadələrlə təqdim olunan sarkazm nümunələrinin aşkarlanması;
- Zahiri müsbət məna daşıyan, lakin istehza və narazılıq bildirən rəylərin düzgün müəyyənləşdirilməsi;
- Adi müsbət rəylərin sarkazm kimi yanlış təsnif edilməməsi;
- Sarkazm ehtiva etməyən mənfi rəylərin sarkazmdan fərqləndirilməsi;
- Modelin yeni nümunələr üzərində ümumiləşdirmə qabiliyyətinin qiymətləndirilməsi.

Beləliklə, bu mərhələdə məqsəd yalnız modelin sarkazmı tanıyıb-tanımadığını yoxlamaq deyil, həm də mövcud qaydaların fərqli ifadə formalarında nə dərəcədə etibarlı işlədiyini müəyyən etməkdir.

### 4. Ablation testi və müqayisə metodologiyası

Sarkazm qaydalarının modelin nəticələrinə real təsirini müəyyən etmək üçün ablation testi aparılır. Bu testin əsas mahiyyəti eyni modelin əlavə sarkazm qaydaları aktiv və deaktiv vəziyyətlərdə əldə etdiyi nəticələri müqayisə etməkdir.

Qiymətləndirmə üç konfiqurasiya üzrə həyata keçirilir:

1. **Baseline (baza model):** açar sözlərə əsaslanan ilkin analizatorun nəticələri.
2. **Gemini, sarkazm qaydaları aktiv:** əvvəlcədən müəyyən edilmiş sarkazm qaydaları əlavə edilmiş Gemini modelinin nəticələri.
3. **Gemini, sarkazm qaydaları deaktiv:** əlavə sarkazm qaydaları olmadan işləyən Gemini modelinin nəticələri.

Hər üç konfiqurasiya eyni 44 rəydən ibarət test dataset-i üzərində qiymətləndirilir. Bu yanaşma digər şərtləri sabit saxlamaqla sarkazm qaydalarının nəticələrə təsirini müqayisə etməyə imkan verir.

Nəticələrin qiymətləndirilməsi zamanı aşağıdakı göstəricilərə diqqət yetirilir:

- **Sarcasm Accuracy:** sarkazm aşkarlanmasının ümumi dəqiqliyi;
- **Sentiment Accuracy:** emosional tonun düzgün müəyyənləşdirilməsi;
- **Sentiment Macro F1:** ton siniflərinin balanslaşdırılmış performansı;
- **Topic Micro Precision / Recall / F1:** mövzuların düzgün təyin edilməsi;
- **Topic Exact Match:** rəyin bütün mövzularının tam düzgün təyin edilməsi;
- **Confusion Matrix:** ton (sentiment) üzrə düzgün və yanlış təsnifatların müqayisəsi.

Sarkazm üçün **Precision** (sarkazm kimi işarələnən rəylərin neçəsinin həqiqətən sarkastik olması) və **Recall** (həqiqi sarkastik rəylərin neçəsinin tapılması) göstəriciləri veb interfeysdə aparılan yoxlamanın nəticələri əsasında hesablanmışdır (bölmə 7).

### 5. Testin icra edilməsi

Qiymətləndirmə VS Code terminalı vasitəsilə aşağıdakı komanda ilə həyata keçirilmişdir:

```powershell
python evaluate.py --mode all --data data/test_set_2.csv
```

Bu komanda eyni test dataset-i üzərində Baseline, Gemini (sarkazm qaydaları aktiv) və Gemini (sarkazm qaydaları deaktiv) konfiqurasiyalarını ardıcıl şəkildə işə salır.

Test prosesi zamanı nəticələr avtomatik hesablanmış və aşağıdakı fayllarda saxlanılmışdır:

- `results/metrics.json`: qiymətləndirmə göstəriciləri;
- `results/ground_truth.csv`: test dataset-inin həqiqi etiketləri.
  
Gemini API çağırışlarında iki dəfə müvəqqəti `503 UNAVAILABLE` xətası baş vermişdir (hər Gemini konfiqurasiyasında bir dəfə). Retry mexanizmi sayəsində sorğular avtomatik təkrarlanmış və hər iki konfiqurasiyada `errors: 0` qalmışdır, yəni bütün 44 rəy uğurla emal edilmişdir.

### 6. Qiymətləndirmə nəticələri

Hər üç konfiqurasiyanın nəticələri aşağıdakı cədvəldə müqayisə edilmişdir:

| Göstərici | Baseline | Gemini: qaydalar aktiv | Gemini: qaydalar deaktiv |
|---|---:|---:|---:|
| Sentiment Accuracy | 18.2% | 88.6% | 86.4% |
| Sentiment Macro F1 | 0.236 | 0.636 | 0.630 |
| Topic Micro F1 | 0.543 | 0.898 | 0.879 |
| Topic Exact Match | 27.3% | 72.7% | 70.5% |
| Sarcasm Accuracy | 47.7% | 88.6% | 93.2% |

**Kateqoriyalar üzrə sentiment dəqiqliyi:**

Bu göstərici hər kateqoriyada **tonun** (`positive` / `negative`) düzgün təyin edilmə faizidir. Bu, sarkazm aşkarlanması göstəricisi deyil, onun üçün yuxarıdakı Sarcasm Accuracy göstəricisi istifadə olunur.

| Kateqoriya | Rəy sayı | Gemini: qaydalar aktiv | Gemini: qaydalar deaktiv |
|---|---:|---:|---:|
| Sarkazm (`sarcasm`) | 23 | 100% | 100% |
| Praise Control (`praise_control`) | 14 | 100% | 100% |
| Negative Control (`negative_control`) | 7 | 28.6% | 14.3% |

### 7. Veb interfeysdə (Streamlit) yoxlama

Eyni `test_set_2.csv` faylı Streamlit tətbiqinə CSV kimi yüklənərək toplu analiz də aparılmışdır. Tətbiq hər rəy üçün ton, mövzu, etibarlılıq və sarkazm qeydini göstərir.

**Nəticə:** tətbiq 44 rəydən **19-nu sarkazm kimi** işarələmişdir.

| Göstərici | Nəticə |
|---|---:|
| Datasetdə həqiqi sarkastik rəy | 23 |
| Sarkazm kimi işarələnən rəy | 19 |
| Düzgün tapılan sarkastik rəy | 19 |
| Yanlış həyəcan (sarkastik olmayan rəyin sarkazm kimi işarələnməsi) | 0 |
| Buraxılmış sarkastik rəy | 4 |
| Sarcasm Precision | 100% (19/19) |
| Sarcasm Recall | 82.6% (19/23) |
| Sarcasm F1 | 0.905 |
| Sarcasm Accuracy | 90.9% (40/44) |
| Sentiment Accuracy | 86.4% (38/44) |

**Buraxılmış 4 sarkastik rəy** (hamısının tonu düzgün olaraq `NEGATIVE` təyin edilmişdir, lakin sarkazm qeydi qoyulmamışdır):

| № | Rəy |
|---|---|
| 1 | Qulaqlığı açanda artıq istifadə olunmuş kimi idi, deməli mağazanız ikinci əl bazarına da çıxıb. |
| 7 | Pulumu geri istedim, tezlikle baxacagiq dediler, indi 3 aydir o tezliyi gozleyirem. |
| 25 | Sifarişim o qədər gecikdi ki, artıq həmin məhsula ehtiyacım qalmamışdı. |
| 33 | The size chart must be written for a different species; none of the measurements match the item I received. |

Bu rəylərdən 7-ci nömrəli rəy diakritiksiz, qeyri-rəsmi yazılışdadır, 25-ci rəydə isə sarkazm zahirən müsbət sözlərlə deyil, mübaliğə ilə ifadə olunmuşdur. Bu iki xüsusiyyət aşkarlanmanı çətinləşdirmiş ola bilər.

**Sentiment səhvləri:** veb interfeysində 6 rəyin (№20, 21, 22, 23, 24, 36) tonu səhvən `NEUTRAL` təyin edilmişdir. Terminal qiymətləndirməsində isə sarkazm qaydaları aktiv olduqda 5, deaktiv olduqda 6 rəyin tonu səhvən `NEUTRAL` təyin edilmişdir. Bu səhvlərin hamısı `negative_control` kateqoriyasına aid rəylərdə baş vermişdir. Nəticə göstərir ki, model bəzi mənfi rəylərin ümumi tonunu düzgün müəyyənləşdirməkdə çətinlik çəkə bilir.

> **Qeyd:** Streamlit veb interfeysində əldə edilən Sarcasm Accuracy göstəricisi 90.9% olmuşdur. `evaluate.py` vasitəsilə aparılan terminal testində isə sarkazm qaydaları aktiv olduqda 88.6%, deaktiv olduqda 93.2% nəticə əldə edilmişdir. Bu fərqin dəqiq səbəbi müəyyən edilməmişdir. Fərq Gemini modelinin müxtəlif icralarda fərqli cavablar verməsi, həmçinin veb interfeys və terminal qiymətləndirməsində istifadə olunan analiz konfiqurasiyası və emal prosesindəki mümkün fərqlərlə əlaqəli ola bilər. Buna görə nəticələr ayrı-ayrı test icralarının göstəriciləri kimi təqdim olunur.

### 8. Nəticələrin təhlili

Aparılan müstəqil test göstərir ki, Gemini modeli fərqli ifadə və cümlə quruluşları ilə təqdim olunan sarkastik rəyləri aşkarlaya bilir. Test zamanı həm sarkastik nümunələr, həm də səmimi müsbət və adi mənfi rəylər istifadə edilmişdir. Bu yanaşma sistemin yalnız sarkazmı tapmaq deyil, onu digər rəy növlərindən fərqləndirmək qabiliyyətini də yoxlamağa imkan vermişdir.

Streamlit veb interfeysində aparılan toplu analiz zamanı 44 rəydən 19-u sarkastik kimi müəyyən edilmişdir. Bu nəticələrə əsasən:

- **Precision: 100%.** Sarkazm kimi işarələnən 19 rəyin hamısı həqiqətən sarkastik olmuşdur;
- **Recall: 82.6%.** Dataset-dəki 23 sarkastik rəydən 19-u aşkarlanmışdır;
- **F1-score: 0.905.** Precision və Recall göstəricilərinin harmonik ortasıdır;
- **Accuracy: 90.9%.** 44 nümunədən 40-ı düzgün təsnif edilmişdir.

Nəticələr göstərir ki, veb interfeysində sistem yanlış həyəcan yaratmamış, yəni sarkastik olmayan rəyləri sarkazm kimi işarələməmişdir. Bununla belə, 4 sarkastik rəy aşkarlanmadığı üçün Recall göstəricisinin daha da yaxşılaşdırılmasına ehtiyac vardır.

Terminal qiymətləndirməsində isə sarkazm qaydaları aktiv olduqda ümumi Sarcasm Accuracy 88.6%, qaydalar deaktiv olduqda 93.2% olmuşdur. Sentiment Accuracy və Topic Micro F1 göstəricilərində qaydalar aktiv konfiqurasiya kiçik fərqlə daha yaxşı nəticə göstərmişdir. Lakin sarkazm aşkarlanması üzrə nəticə qaydaların aktivləşdirilməsinin bütün göstəricilərdə avtomatik yaxşılaşma yaratmadığını göstərir.

Terminal və Streamlit nəticələri arasında müəyyən fərq müşahidə edilmişdir. Bu fərqin səbəbi tam müəyyən edilmədiyindən nəticələr fərqli icralarda əldə edilmiş göstəricilər kimi qiymətləndirilməli, onların fərqini yalnız modelin deterministik olmaması ilə izah etmək olmaz. Gələcək yoxlamalarda eyni analiz konfiqurasiyasının, prompt-un və model parametrlərinin istifadə olunması təmin edilməlidir.

Yekun olaraq, layihədə hazırlanmış sarkazm qaydaları modelin rəy tonunu və mövzularını müəyyənləşdirməsinə əlavə kontekst verir. Müstəqil test nəticələri sistemin sarkazm aşkarlama qabiliyyətini nümayiş etdirsə də, bəzi dolayı, mübaliğəli və qeyri-rəsmi yazılışlı ifadələrin aşkarlanması üzərində əlavə təkmilləşdirmə aparılmalıdır. Bu nəticələr gələcəkdə qaydaların genişləndirilməsi və modelin müxtəlif dillərdə və ifadə formalarında daha etibarlı işləməsi üçün əsas yaradır.

### 9. Terminal və veb interfeys görüntüləri

Qiymətləndirmə prosesinin və əldə edilmiş nəticələrin təsdiqi üçün terminal və veb interfeys görüntüləri əlavə edilmişdir.

**Şəkil 1.** Baseline modelinin qiymətləndirmə nəticələri.

<img width="977" height="416" alt="Baseline nəticələri" src="https://github.com/user-attachments/assets/49a64705-b0c7-430c-aec7-fc72af8dba2a" />

**Şəkil 2.** Gemini modelinin sarkazm qaydaları aktiv olduqda nəticələri.

<img width="986" height="397" alt="Gemini qaydalar aktiv" src="https://github.com/user-attachments/assets/2420b930-37cb-42bf-ae11-b81400af0db2" />

**Şəkil 3.** Gemini modelinin sarkazm qaydaları deaktiv olduqda nəticələri.

<img width="998" height="402" alt="Gemini qaydalar deaktiv" src="https://github.com/user-attachments/assets/bb1bae45-c342-4c93-81cb-04b393836fb3" />

**Şəkil 4.** Streamlit veb interfeysində `test_set_2.csv` faylının yüklənməsi və toplu analiz nəticəsi (19 rəy sarkazm kimi işarələnmişdir).

<img width="1052" height="782" alt="image" src="https://github.com/user-attachments/assets/c7f17b42-4458-4f98-80d3-e04f9487b4f3" />



### Rus dilinin yoxlanılması

Sistemin rus dilində işləməsini ayrıca yoxlamaq üçün yalnız rus dilli rəylərdən ibarət ayrıca test dəsti hazırlanmışdır: `data/test_set_ru.csv`.

####  Dataset-in mənbəyi və tərkibi

Dataset-in əsas hissəsi (26 rəy) rus dilində açıq e-ticarət rəyləri datasetindən (**RuReviews**, `sismetanin/rureviews`) götürülmüşdür. Bu rəylər real müştəri rəyləridir və təbii üslubda yazılmışdır: qarışıq tonlu, qeyri-rəsmi, durğu işarəsi və yazılış səhvləri olan mətnlər. Real rəylərdə sarkazm nadir rast gəlindiyindən sarkazm nümunələrini təmin etmək üçün 12 sarkastik rəy əl ilə əlavə edilmişdir.

RuReviews-də yalnız ton etiketi var və o, ulduz reytinqindən avtomatik çıxarılıb. Mövzu (`topics`) və sarkazm (`is_sarcastic`) etiketləri əl ilə verilmişdir.

Dataset-də cəmi **38 rəy** var: **13 sarkastik** və **25 sarkastik olmayan**.

| Kateqoriya | Say | Təsvir |
|---|---:|---|
| `sarcasm` | 13 | Zahirən tərif kimi görünən, əslində narazılıq bildirən rəylər (12 əl ilə yazılmış, 1 real) |
| `praise_control` | 8 | Səmimi müsbət real rəylər |
| `mixed_control` | 6 | Həm müsbət, həm mənfi cəhətləri olan qarışıq tonlu real rəylər (`neutral`) |
| `negative_control` | 11 | Sarkazm ehtiva etməyən mənfi real rəylər |

`negative_control` qrupuna "спасибо" sözü olan, lakin sarkastik olmayan iki real rəy də daxildir (məsələn, pulun geri qaytarılmasına görə səmimi təşəkkür). Bu nümunələr sistemin yalnız müsbət sözə görə sarkazm təyin edib-etmədiyini yoxlayır.

#### Testin icra edilməsi

Qiymətləndirmə eyni qaydada, aşağıdakı komanda ilə aparılmışdır:

```powershell
python evaluate.py --mode all --data data/test_set_ru.csv
```

Nəticələr `results/metrics.json` və `results/ground_truth.csv` fayllarında saxlanılmışdır.

#### Qiymətləndirmə nəticələri

| Göstərici | Baseline | Gemini: qaydalar aktiv | Gemini: qaydalar deaktiv |
|---|---:|---:|---:|
| Sentiment Accuracy | 15.8% | 89.5% | 92.1% |
| Sentiment Macro F1 | 0.091 | 0.861 | 0.902 |
| Topic Micro F1 | 0.000 | 0.945 | 0.937 |
| Topic Exact Match | 0.0% | 84.2% | 81.6% |
| Sarcasm Accuracy | 65.8% | 97.4% | 97.4% |

**Kateqoriyalar üzrə sentiment dəqiqliyi:**

Bu göstərici hər kateqoriyada **tonun** düzgün təyin edilmə faizidir. Bu, sarkazm aşkarlanması göstəricisi deyil, onun üçün yuxarıdakı Sarcasm Accuracy göstəricisi istifadə olunur.

| Kateqoriya | Rəy sayı | Baseline | Gemini: qaydalar aktiv | Gemini: qaydalar deaktiv |
|---|---:|---:|---:|---:|
| Sarkazm (`sarcasm`) | 13 | 0% | 100% | 100% |
| Praise Control (`praise_control`) | 8 | 0% | 100% | 100% |
| Mixed Control (`mixed_control`) | 6 | 100% | 66.7% | 83.3% |
| Negative Control (`negative_control`) | 11 | 0% | 81.8% | 81.8% |

####  Veb interfeysdə (Streamlit) yoxlama

Eyni `test_set_ru.csv` faylı Streamlit tətbiqinə yüklənərək toplu analiz də aparılmışdır. Tətbiq 38 rəydən **12-ni sarkazm kimi** işarələmişdir.

| Göstərici | Nəticə |
|---|---:|
| Dataset-də həqiqi sarkastik rəy | 13 |
| Sarkazm kimi işarələnən rəy | 12 |
| Düzgün tapılan sarkastik rəy | 12 |
| Yanlış həyəcan (sarkastik olmayan rəyin sarkazm kimi işarələnməsi) | 0 |
| Buraxılmış sarkastik rəy | 1 |
| Sarcasm Precision | 100% (12/12) |
| Sarcasm Recall | 92.3% (12/13) |
| Sarcasm F1 | 0.960 |
| Sarcasm Accuracy | 97.4% (37/38) |
| Sentiment Accuracy | 89.5% (34/38) |

**Buraxılmış sarkastik rəy** (tonu düzgün olaraq `NEGATIVE` təyin edilmişdir, lakin sarkazm qeydi qoyulmamışdır): *"Юбка пришла вся в пятнах. Я конечно понимаю что размер универсальный, только наверное на детей. Подойдет ребенку 10 лет"*. Bu, datasetdəki yeganə real sarkastik rəydir və sarkazm burada zahirən müsbət sözlərlə deyil, dolayı və yüngül istehza ilə ifadə olunmuşdur.

**Sentiment səhvləri:** 4 rəyin tonu səhv təyin edilmişdir:

- №5 ("по составу 100% полиэстер, хотя в описании указано полиэстер и хлопок") və №19 ("блуза отличная, но брюки - кошмар") `neutral` əvəzinə `NEGATIVE`;
- №11 ("заказ так и не пришел, деньги вернули, за это спасибо") və №34 ("Товар не получила. Но спасибо, что вернули деньги") `negative` əvəzinə `NEUTRAL`.

Bu rəylərin hamısı qarışıq tonludur və heç biri sarkazm kimi işarələnməmişdir.

#### Nəticələrin təhlili

**Baseline.** Açar sözlərə əsaslanan baseline rus dilində işləmir. O, 38 rəyin hamısına `neutral` demiş və heç bir mövzu təyin edə bilməmişdir (Topic F1 = 0). Sarcasm Accuracy göstəricisi (65.8%) real aşkarlamanı əks etdirmir, çünki bu rəqəm sarkastik olmayan rəylərin payına (25/38) bərabərdir, yəni bütün rəylərə "sarkastik deyil" deməyin nəticəsidir. `mixed_control` qrupundakı 100% də eyni səbəbdəndir: baseline hər şeyə `neutral` dediyindən neytral rəyləri təsadüfən "düzgün" təyin etmişdir.

**Sarkazmın aşkarlanması.** Gemini rus dilində sarkazmı yüksək dəqiqliklə aşkarlayır: Sarcasm Accuracy hər iki konfiqurasiyada 97.4% (37/38) olmuşdur. Bütün 13 sarkastik rəyin tonu (`negative`) düzgün müəyyən edilmiş, səmimi tərif rəylərinin hamısı müsbət kimi tanınmışdır. Veb interfeysdə Precision 100%, Recall 92.3% alınmış, yanlış həyəcan olmamışdır. Xüsusilə vacibdir ki, "спасибо" sözü olan səmimi təşəkkür rəyləri sarkazm kimi işarələnməmişdir.

**Sarkazm qaydalarının təsiri.** Qaydalar aktiv və deaktiv olduqda Sarcasm Accuracy eynidir (97.4%), yəni qaydalar rus dilində sarkazm aşkarlanmasına əlavə artım verməmişdir. Digər göstəricilərdə fərqlər 1 rəyə bərabərdir:

- Sentiment Accuracy qaydalar deaktiv olduqda bir qədər yüksəkdir (92.1% və 89.5%);
- Topic Micro F1 və Topic Exact Match qaydalar aktiv olduqda bir qədər yüksəkdir (0.945 və 0.937; 84.2% və 81.6%).

**Qalan səhvlər.** Bütün sentiment səhvləri sarkazmla bağlı deyil. Onlar qarışıq tonlu rəylərdə baş vermişdir: model bəzi `neutral` rəyləri `negative`, bəzi "pul qaytarıldı, təşəkkür" tipli rəyləri isə `neutral` kimi təsnif etmişdir. Bu rəylər mahiyyətcə birmənalı deyil və RuReviews-dəki ton etiketləri ulduz reytinqindən avtomatik çıxarıldığı üçün bir qədər qeyri-dəqiq ola bilər.

**Terminal və veb nəticələrinin müqayisəsi.** Sarcasm Accuracy üç nəticədə də eynidir (97.4%). Sentiment Accuracy terminalda qaydalar aktiv olduqda 89.5%, deaktiv olduqda 92.1%, veb interfeysdə 89.5% olmuşdur.

**Datasetin xüsusiyyəti.** 13 sarkastik rəydən 12-si əl ilə yazılmışdır və sarkazm aydın ifadə olunmuşdur, real sarkazm isə yalnız 1 nümunədir. Məhz o nümunə buraxılmışdır. Bu, sistemin əsas zəifliyinin dolayı və yüngül sarkazm olduğunu göstərir.

####  Rus dili üzrə ümumi nəticə

- Gemini rus dilində də sarkazmı yüksək dəqiqliklə aşkarlayır (Sarcasm Accuracy 97.4%, Precision 100%, Recall 92.3%);
- sistem səmimi tərifi və adi mənfi rəyləri, o cümlədən "спасибо" sözü olanları, sarkazm kimi yanlış təsnif etmir;
- baseline rus dilində işləmir: Sentiment Accuracy 15.8%, mövzu təyini 0%;
- sarkazm qaydalarının əlavə edilməsi rus dilində də Sarcasm Accuracy-ni artırmamışdır, bu nəticə azərbaycan və ingilis dilləri üzrə nəticə ilə üst-üstə düşür;
- sistemin əsas zəif tərəfi dolayı və yüngül istehzalı sarkazmın buraxılmasıdır.

#### Terminal və veb interfeys görüntüləri

**Şəkil 1.** Rus dili test dəstində Baseline modelinin nəticələri.

<img width="1002" height="427" alt="image" src="https://github.com/user-attachments/assets/27396dd5-a919-45bb-917b-3db9dcc88e07" />


**Şəkil 2.** Rus dili test dəstində Gemini modelinin sarkazm qaydaları aktiv olduqda nəticələri.

<img width="967" height="427" alt="image" src="https://github.com/user-attachments/assets/b2211095-34a0-447c-971d-71c6260d9cde" />


**Şəkil 3.** Rus dili test dəstində Gemini modelinin sarkazm qaydaları deaktiv olduqda nəticələri.

<img width="1017" height="426" alt="image" src="https://github.com/user-attachments/assets/cd8a57d5-18c7-4d06-95fe-bb9c45a45881" />


**Şəkil 4.** Streamlit veb interfeysində `test_set_ru.csv` faylının yüklənməsi və toplu analiz nəticəsi (12 rəy sarkazm kimi işarələnmişdir).
<img width="1220" height="797" alt="image" src="https://github.com/user-attachments/assets/9d17cdf8-98ea-499d-95a3-ed1a901e2477" />


**İstifadə olunan model:** `gemini-3.5-flash-lite` (Google Gemini API). Qaydalar aktiv və deaktiv konfiqurasiyalarda eyni model istifadə edilmiş, yalnız əlavə sarkazm qaydalarının tətbiqi dəyişdirilmişdir.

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

