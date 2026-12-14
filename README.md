# 💬 Smart Feedback Analyzer

Müştəri rəylərinin **tonunu** (Positive / Neutral / Negative) və **mövzusunu** (qiymət, xidmət, keyfiyyət, çatdırılma) müəyyən edən, toplu analiz və ümumi statistika verən AI aləti. Azərbaycan dili (diakritiksiz yazı daxil), English və Русский dəstəklənir.

> NV ProjectLab · AI Engineering qəbul tapşırığı (NVPL-AI-01)

📸 **Ekran görüntüsü:** `docs/screenshot.png` *(buraya öz ekran görüntünü əlavə et)*
🌐 **Canlı demo:** *(Streamlit Cloud linki, varsa)*

## Nümunə çıxış

```json
{
  "text": "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
  "sentiment": "neutral",
  "topics": ["delivery", "quality"],
  "confidence": 0.82,
  "is_sarcastic": false
}
```

## Funksiyalar

- ✅ Tək rəy analizi (ton + mövzu + confidence)
- ✅ Toplu analiz: CSV yükləmə və ya siyahı yapışdırma
- ✅ Ümumi statistika: ton faizləri, mövzu sayları, ən çox qeyd olunan mövzu, orta confidence
- ✅ Nəticə həm interfeysdə, həm JSON, həm CSV kimi
- ➕ Azərbaycan dili, diakritiksiz mətn, sarkazm aşkarlanması, confidence score, qrafiklər
- ➕ Etibarlılıq: boş/uzun mətn, API xətası olanda proqram çökmür; toplu analizdə bir rəy səhv olsa qalanı davam edir

## Arxitektura

```
Rəy mətni → preprocess.py → analyzer.py (Gemini + Pydantic yoxlaması) → nəticə → stats.py → app.py
              (təmizləmə,      (prompt, JSON, retry, keş)                  (ton %, mövzu sayı)
               dil)
```

```
├── app.py            # Streamlit interfeysi
├── evaluate.py       # test setində dəqiqlik, baseline və ablation
├── src/
│   ├── preprocess.py # təmizləmə, yoxlama, dilin təyini
│   ├── analyzer.py   # Gemini çağırışı, prompt, JSON parse
│   ├── baseline.py   # açar söz qaydaları (müqayisə üçün)
│   ├── schemas.py    # Pydantic sxemi (icazəli ton və mövzular)
│   └── stats.py      # ümumi statistika
├── data/             # test_set.csv (20 nümunə), sample_reviews.csv (demo)
├── tests/            # pytest (LLM mock edilir)
└── results/          # evaluate.py nəticələri
```

## Quraşdırma və işə salma

```bash
git clone https://github.com/<istifadəçi-adı>/smart-feedback-analyzer.git
cd smart-feedback-analyzer

python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

copy .env.example .env         # macOS/Linux: cp .env.example .env
# .env faylına GEMINI_API_KEY yazın (https://aistudio.google.com/apikey)

streamlit run app.py           # http://localhost:8501
```

API açarı yoxdursa, interfeysdə sol menyudan **Baseline** rejimini seçib alətə baxmaq olar.

**Testlər və dəqiqlik yoxlaması:**
```bash
pytest                              # vahid testlər (API lazım deyil)
python evaluate.py                  # baseline + Gemini + sarkazm ablation
python evaluate.py --mode baseline  # yalnız baseline (açar lazım deyil)
```

> API açarı yalnız `.env` faylındadır və `.gitignore` ilə GitHub-a yüklənmir. Streamlit Cloud-da açar **Settings → Secrets** bölməsinə `GEMINI_API_KEY = "..."` kimi yazılır.

## Model seçimi və səbəbi

**Seçim: LLM API (Google Gemini, `temperature=0`, JSON çıxış rejimi).**

| Səbəb | İzah |
|---|---|
| Azərbaycan dili | Ayrıca Azərbaycan modelini öyrətməyə ehtiyac yoxdur, LLM diakritiksiz və danışıq dilini də başa düşür |
| Bir sorğu, üç nəticə | Ton, mövzu və confidence eyni sorğuda gəlir |
| Sarkazm | Prompt və few-shot ilə idarə edilir (aşağıya bax). Klassik modellərdə bu mümkün deyil |
| Sürətli qurulma | Etiketli böyük dataset və öyrətmə tələb etmir |

**Rədd edilən alternativlər.** *scikit-learn (TF-IDF + LogReg)*: yaxşı Azərbaycanca etiketli dataset yoxdur, əlimizdəki dataset tərcümə edilmiş və etiketləri səliqəsizdir. *Hugging Face çoxdilli modellər*: Azərbaycan dilində və 4 mövzu təyinində zəifdir, mövzu üçün ayrıca model lazım olardı.

**Çatışmazlıqlar (dürüst):** internet və API açarı asılılığı, gecikmə və xərc, free tier limitləri (429 xətası: kod gözləyib təkrarlayır), nəticələrin tam deterministik olmaması (temperature 0 bunu azaldır, sıfırlamır).

**Baseline.** `src/baseline.py` sadə açar söz qaydalarıdır. Eyni test setində LLM ilə müqayisə üçün istifadə olunur.

## Nəticələrin yoxlanılması

Test seti: `data/test_set.csv`, **20 əl ilə etiketlənmiş nümunə** (9 Azərbaycanca, 3 English, 2 diakritiksiz, 4 sarkazm, 2 qarışıq). Etiketlər modeli işlətməzdən **əvvəl** yazılıb. Test nümunələri promptdakı few-shot nümunələrlə üst-üstə düşmür, bir istisna ilə: *"Əla, sifarişim cəmi 3 həftəyə gəldi"* tapşırığın öz nümunəsidir və promptda da var, ona görə sarkazm nəticəsinə bu nümunə ilə birlikdə baxmaq lazımdır.

> `python evaluate.py` işlədib aşağıdakı cədvəli **öz real nəticələrinlə** doldur. Rəqəmləri uydurma.

| Model | Sentiment accuracy | Macro F1 | Mövzu F1 (micro) | Sarkazm üzrə accuracy |
|---|---|---|---|---|
| Baseline (açar sözlər) | ... | ... | ... | ... |
| Gemini, sarkazm qaydaları **olmadan** | ... | ... | ... | ... |
| Gemini, sarkazm qaydaları **ilə** | ... | ... | ... | ... |

**Confusion matrix və səhv təhlili:** *(evaluate.py çıxışından köçür: model hansı nümunələrdə niyə səhv etdi?)*

**Confidence yoxlaması:** düzgün cavablarda orta confidence = ..., səhv cavablarda = ... *(Səhvdə də yüksəkdirsə, bunu açıq yaz: confidence tam etibarlı deyil.)*

## Düşünmə hissəsi: sarkazmı necə idarə edirik?

*"Əla, sifarişim cəmi 3 həftəyə gəldi"* mətnində "əla" müsbət söz olsa da real məna mənfidir. Sözlərə baxan sistemlər (baseline daxil) burada səhv edir. Qatlı yanaşma:

1. **Prompt qaydası:** model müsbət sözə yox, təsvir olunan **faktlara** (3 həftə gecikmə, heç kim cavab vermir) baxır. Few-shot nümunələr var, o cümlədən əks nümunə ("Əla, sifarişim 2 günə gəldi" səmimidir).
2. **`is_sarcastic` sahəsi:** model niyyəti ayrıca müəyyən edir, ton real mənaya görə qoyulur.
3. **Etibarlılıq limiti:** sarkazm halında confidence ≤ 0.85 olur, sarkastik və ya confidence < 0.6 olan rəylər interfeysdə **"əl ilə yoxla"** xəbərdarlığı ilə işarələnir.
4. **Ablation testi:** `python evaluate.py --mode ablation` promptdan sarkazm qaydasını çıxarıb fərqi ölçür (interfeysdəki *Sarkazm qaydaları* düyməsi ilə də canlı göstərmək olar).
5. **Qalan məhdudiyyətlər:** ironiya mədəniyyətə və kontekstə bağlıdır; tək cümləyə baxan model bütün sarkazmı tuta bilməz. Test seti yalnız 4 sarkazm nümunəsidir, nəticə statistik cəhətdən zəifdir. Real tətbiqdə insan yoxlaması və daha böyük test seti lazımdır.

## Məhdudiyyətlər

- Test seti kiçikdir (20), nəticələr istiqamət göstərir, dəqiq ölçü deyil.
- Neytral sinfin qaydası subyektivdir: "qarışıq rəy = neutral" qəbul edilib.
- Dil təyini sadə qayda ilə işləyir və yalnız göstərmək üçündür.
- Bir sorğuda bir neçə rəy göndərildiyi üçün (xərc və limit qənaəti) çox nadir hallarda model hansısa rəyi buraxa bilər: bu halda həmin rəy tək-tək yenidən yoxlanılır.

## Gələcək təkmilləşdirmələr

Daha böyük, əl ilə etiketlənmiş Azərbaycanca dataset · confidence kalibrasiyası · Hugging Face modeli ilə lokal alternativ · FastAPI endpoint · istifadəçi düzəlişlərinin saxlanması.
