<div dir="rtl">

<div align="center">

# ورقة (Waraqa)

**أداة سريعة للتعرف الضوئي على الكتب العربية المطبوعة والتراثية دون إنترنت، بحجم 24 MB على المعالج المركزي.**

العربية | **[English](README.md)**

[![الرخصة](https://img.shields.io/badge/License-Apache_2.0-0f766e.svg)](https://github.com/ieasybooks/waraqa/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://github.com/ieasybooks/waraqa/blob/main/pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/waraqa.svg)](https://pypi.org/project/waraqa/)
[![ONNX CPU](https://img.shields.io/badge/Reader-24_MB_ONNX_CPU-18181b.svg)](#models)
[![Hugging Face](https://img.shields.io/badge/Models-ieasybooks--org%2Fwaraqa-f59e0b.svg)](https://huggingface.co/ieasybooks-org/waraqa)

<br />

<img src="https://raw.githubusercontent.com/ieasybooks/waraqa/main/assets/example.png" alt="نموذج لتحويل صفحة من كتاب عربي تراثي مصوّر بأداة ورقة v1" width="100%" />

</div>

<br />

تحوّل «ورقة» ملفات PDF العربية المصوّرة وصور السطور النصية إلى كتب منظَّمة بصيغ **EPUB** و**Word (`.docx`)** و**Markdown** و**HTML** وملفات **JSONL** و**TXT** لكل صفحة، و**PDF قابل للبحث**، وتعمل محلياً على المعالج المركزي العادي دون بطاقة رسوميات ولا `PyTorch` ولا مفاتيح واجهات برمجية.

- **حجم صغير وعمل على المعالج المركزي وحده:** قارئ سطور بصيغة ONNX حجمه `24 MB` (مع خيار `INT8` بحجم `14 MB`؛ ويبلغ الإجمالي نحو `224 MB` عند التنزيل التلقائي لنماذج التخطيط والجداول عند أول تحويل لكتاب PDF).
- **سرعة على الأجهزة المعتادة:** نحو `80 ms` لكل سطر على مسار واحد، أو نحو `2–3` ثوانٍ لكل صفحة عند تحويل كتاب PDF كامل بالخيار `--workers 4`.
- **أمانة للصفحة المطبوعة:** تحفظ التشكيل المطبوع، وتفرّق بين `ي` و`ى`، وبين `ة` و`ه`، وبين `٠-٩` و`0-9`، وتحفظ الرموز القرآنية والنبوية (`﴾ ﴿ ﷺ`).
- **وعي ببنية الكتاب الكامل:** تميّز العناوين والمتن والشرح والحواشي الجانبية والهوامش السفلية وأبيات الشعر والجداول والصفحات المائلة أو المدورة.
- **بلا حجب أو رفض:** تعمل دون إنترنت بالكامل، فلا تعترضها قيود السحابة (`RECITATION`/`SAFETY`)، ولا يعلق قارئ CTC في تكرار النص كما يحدث في النماذج التوليدية.

---

## التثبيت

```bash
pip install waraqa
```

<details>
<summary>التثبيت من الشفرة المصدرية عبر <code>uv</code></summary>

```bash
git clone https://github.com/ieasybooks/waraqa.git
cd waraqa
uv venv && source .venv/bin/activate
uv pip install -e .
```

</details>

---

## البدء السريع

### سطر الأوامر

```bash
# تحويل كتاب PDF مصوّر إلى EPUB وDOCX وMarkdown وHTML وJSONL وTXT وPDF قابل للبحث
waraqa book.pdf -o out/

# استثمار عدة أنوية للمعالج وحفظ فواصل الصفحات الدقيقة في DOCX وMD وHTML وEPUB
waraqa book.pdf -o out/ --workers 4 --page-breaks

# قراءة صورة سطر نصي واحد (أو أضف --page لقراءة صورة صفحة كاملة)
waraqa line.png
```

خيارات نافعة: `--pages 1-20`، و`--title "عنوان الكتاب"`، و`--page-breaks`، و`--page-separator "--- ص {page} ---"`، و`--version v1-int8` (النموذج الأصغر بحجم `14 MB`).

### بايثون

```python
from waraqa import Waraqa

ocr = Waraqa.from_hub("v1")
print(ocr.read("line.png"))
```

```python
from waraqa.book import convert

result = convert("book.pdf", "out/", workers=4, page_breaks=True)
for page in result.pages:
    print(page.page_number, page.parts()["footnotes"])
```

---

## قياسات الأداء

قِيس الإصدار `v1` من «ورقة» (الحزمة `0.1.2`، الإيداع `03920c5`) على **المجموعات العامة الكاملة**: مجموعات `KITAB-Bench` الثلاث عشرة كلها (`3,760` عنصراً)، وصفحات `Misraj-DocOCR` الأربعمائة كلها، وصفحات `KITAB-PDF` المراجَعة الاثنين والستين كلها، إضافة إلى دراسة حالة على 50 صفحة من كتاب تراثي (`Al-Ghayah-50`)، مقابل `Nuqta-0.8B` و`Nuqta-4B` و`Qari-0.4.0` و`Gemini 3.8 Flash` و`Tahweel` و`Tesseract 5`، باستعمال مقاييس التقييم الأصلية دون تعديل. وتُفصَّل الجداول الكاملة وفترات الثقة بنسبة 95% وطريقة قياس السرعة وسائر الانحرافات عن الخطة المعلَنة في **[BENCHMARKS.md](BENCHMARKS.md)**، كما يُفصَّل فحص تداخل بيانات التدريب في **[CONTAMINATION.md](CONTAMINATION.md)**.

وتُحفظ مشغّلات المنافسين في [`eval/competitors/`](eval/competitors/)، والمخرجات الفردية وإعدادات التشغيل وملفات النتائج في [إصدار v0.1.2](https://github.com/ieasybooks/waraqa/releases/tag/v0.1.2)، ويبيّن [`eval/REPRODUCE.md`](eval/REPRODUCE.md) كيفية إعادة التشغيل والتقييم. ويمكن استعراض مقارنة بصرية لصفحات حقيقية ومخرجاتها الحرفية عبر [هذا العارض](https://9pnhlfpc845l957oi543doi5fdb94plx.pastehtml.dev/).

> في مجموعات النصوص العربية المطبوعة آلياً (`KITAB Printed-5`، عدد العناصر `1,750`)، تحقق «ورقة» (`224.1 MB` للخط الكامل على المعالج المركزي) **معدل خطأ حروف (CER) قدره 2.22%**، متقدمةً بـ **0.38 نقطة مئوية** على `Nuqta-4B` (`2.60%`، `9.75 GB GPU`؛ فترة ثقة 95% `[-0.67, -0.12]` نقطة مئوية). وأما خارج نطاقها (خط اليد، والمخطوطات، والمطبوع العتيق، ولافتات الشوارع، بواقع 8 مجموعات و`2,010` عناصر)، فيحقق `Nuqta-4B` خطأً أقل (`26.13%` مقابل `39.93%`)، غير أن الفارق ليس ذا دلالة إحصائية (`Δ = +13.79` نقطة مئوية، فترة ثقة 95% `[-3.62, +25.23]`).

| النظام | حجم النموذج | `KITAB Printed-5` CER ↓ | `KITAB All-13` CER ↓ | `Misraj` plain CER ↓ | `KITAB-PDF` plain CER ↓ | `Al-Ghayah` CER ↓ | وسيط ثانية/صفحة ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Waraqa v1 (CPU)` | `224.1 MB` | `2.22%` | `25.42%` | `19.68%` | `19.21%` | `1.07%` | `1.21 s` |
| `Nuqta-0.8B (GPU)` | `1.82 GB` | `3.03%` | `12.10%` | `10.34%` | `13.49%` | `0.63%` | `3.99 s` |
| `Nuqta-4B (GPU)` | `9.75 GB` | `2.60%` | `17.08%` | `12.18%` | `11.19%` | `0.49%` | `8.14 s` |
| `Qari-0.4.0 (GPU)` | `9.19 GB` | `23.44%` | — | `50.18%` | `24.17%` | `1.53%` | `9.45 s` |
| `Gemini 3.8 Flash (cloud)` | سحابي | `91.87%`† | — | `10.94%` | `12.50%` | `4.76%` | — |
| `Tahweel (cloud)` | سحابي | `2.84%` | — | `20.87%` | `17.64%` | `3.80%` | — |
| `Tesseract 5 (CPU)` | `12.6 MB` | `16.74%` | — | `25.82%` | `24.61%` | `6.90%` | `0.40 s` |

<sub>† يقرأ Gemini معظم الصفحات المطبوعة بدقة عالية (وسيط CER للصفحة بين `0.00%` و`5.36%`)؛ وارتفاع المتوسط عائد إلى 42 إجابة مطوّلة تضم استدلالاً بالإنجليزية بدلاً من النقل الحرفي، وإلى 212 حالة رفض فارغة (`RECITATION`/`SAFETY`) حُسبت خطأً كاملاً. وتفصيل القياسات الإحصائية وقواعد القص وتباين العتاد مذكور كاملاً في <a href="README.md#benchmarks">النسخة الإنجليزية</a> وفي <a href="BENCHMARKS.md">BENCHMARKS.md</a>.</sub>

<img src="https://raw.githubusercontent.com/ieasybooks/waraqa/main/assets/benchmarks_pareto.svg" alt="مخطط مقارنة خطأ KITAB مقابل حجم النموذج لكل نظام" width="100%" />

### ملفات النماذج <a id="models"></a>

| الملف | الحجم | `KITAB Printed-5` CER | `Al-Ghayah-50` CER | وسيط ثانية/صفحة | ملاحظات |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `models/v1.onnx` *(أوزان FP16، الافتراضي)* | `24.3 MB` | `2.22%` | `1.07%` | `1.21 s` | القارئ الافتراضي |
| `models/v1-int8.onnx` *(QInt8)* | `14.4 MB` | `2.22%` | `1.07%` | `1.03 s` | تنزيل أصغر حجماً |
| `pytorch/v1.safetensors` *(FP32)* | `47.1 MB` | — | — | — | للضبط الدقيق والبحث |

<sub>الأحجام المذكورة هي ملفات قارئ السطور وحده؛ أما مسار الكتاب الكامل فينزّل نماذج التخطيط والجداول عند أول تشغيل PDF (نحو `224 MB` في المجموع).</sub>

---

## الحدود المعروفة

صُمِّم الإصدار `v1` من «ورقة» للكتب العربية المطبوعة تحديداً، وهو أضعف حالياً في المواضع الآتية:

- **خط اليد، والمخطوطات، والطبعات العتيقة، ونصوص اللافتات:** لأن التدريب اقتصر على الحرف المطبوع (`39.93%` متوسط CER على المجموعات الثماني خارج النطاق مقابل `17.77%` لـ `Nuqta-0.8B`).
- **المستندات المختلطة والجداول الكثيفة** (`Misraj-DocOCR` و`KITAB-PDF`): `19.68%` plain CER على `Misraj-DocOCR` مقابل `10.34%` لـ `Nuqta-0.8B`، مع ضعف نسبي في بنية الجداول.
- **الاستمارات الثنائية اللغة المثقَلة بالعلامات المائية** (مثل الشهادات العربية والفرنسية).

[اختبار الجداول العربية الاصطناعي](eval/tables/README.md) يتيح قياس بنية الجدول ومواضع السطور وترتيب القراءة والتعرف والتصدير كلًّا على حدة.

---

## البنية وإعادة الإنتاج

<details>
<summary>كيف يعمل مسار المعالجة</summary>

- **قارئ السطور (`11.78M` معامل، ارتفاع `H=64`):** شبكة التفافية غير متماثلة (`8×` عمودياً و`4×` أفقياً) + ترميز موضعي بـ `Conv1d` عميق + محوّل من 6 طبقات (`d=384` و`6` رؤوس) + مفكك `CTC` بالترتيب البصري (`224` فئة) + إعادة ترتيب ثنائي الاتجاه وفق معيار `UAX #9 BiDi`.
- **نماذج الكتاب الكامل بصيغة ONNX:** كاشف سطور `PaddleOCR PP-OCRv5` (`lines.onnx`)، وكاشف تخطيط تراثي `Docling Heron` ذو 20 فئة (`layout.onnx`)، وشبكة جداول `SLANet+` (`tables.onnx`)، ومحوّل إقران أبيات الشعر (`couplets.onnx`)، وقارئ لاتيني احتياطي عند الحاجة (`english.onnx`).

</details>

<details>
<summary>أوامر إعادة إعداد البيانات والتدريب والتكميم والتقييم</summary>

```bash
uv pip install -e ".[dev,data,train,bench]"

# 1. الخطوط ومدوّنة النصوص العربية
python data/fetch_fonts.py --out data/fonts --core-only
python data/build_corpus.py --out-corpus data/corpus.txt

# 2. محاذاة سطور الكتب الحقيقية
python data/build_real_lines.py seemorg --checkpoint runs/seed.safetensors --pages 1600 --out data/real_seemorg
python data/align_books.py prepare --pdf book.pdf --epub book.epub --reader runs/seed.onnx --work-dir data/work/book1

# 3. تدريب القارئ وتصدير ملفات ONNX المضغوطة
python train/reader.py \
  --base v9 --data data/real_seemorg --synth-corpus data/corpus.txt --fonts-dir data/fonts \
  --synth-ratio 0.35 --val-data data/val_lines --d 384 --heads 6 --line-height 64 --amp \
  --out runs/v1/waraqa-fp32.onnx --name v1

python train/quantize.py --src runs/v1/waraqa-fp32.onnx --out runs/v1/v1.onnx --mode fp16w --version v1
python train/quantize.py --src runs/v1/waraqa-fp32.onnx --out runs/v1/v1-int8.onnx --mode int8 --version v1-int8

# 4. التقييم والاختبار
python eval/benchmark.py lines --model runs/v1/v1.onnx --data data/test_lines
ruff check . && ruff format --check . && pytest -q
```

</details>

---

## الشكر والرخصة

الرخصة: Apache-2.0 — انظر [LICENSE](https://github.com/ieasybooks/waraqa/blob/main/LICENSE) و[NOTICE](https://github.com/ieasybooks/waraqa/blob/main/NOTICE).

بُنيت «ورقة» على معمارية ومسار تحويل الكتب في [Ketab OCR](https://github.com/iw4p/ketab-ocr) (Apache-2.0)، مع الاستفادة من [Docling Heron](https://huggingface.co/ds4sd/docling-layout-heron) (Apache-2.0)، و[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0)، و[seemorg/books-ocr](https://huggingface.co/datasets/seemorg/books-ocr) (MIT).

</div>
