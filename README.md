# FINAL FINAL — تسليم مشروع تسعير وترشيح الهواتف

ده مجلد تجميع للملفات الجاهزة اللي وصلت بتاريخ 30 نوفمبر 2026. ملف التقرير هو المرجع لنتائج التدريب؛ وجود ملف هنا لا يعني وحده إن التطبيق مربوط بالموديل أو إن إعادة التشغيل كاملة.

## محتويات المجلد

- `inference_config4.json`: إعدادات النسخة 4، Iteration 15، وقائمة الخصائص.
- `artifacts/final_catboost.cbm`: ملف CatBoost المرفق، منقول للمسار الذي يذكره الإعداد.
- `data/phone_specs_by_model_clean.csv`: جدول المواصفات المنظف (817 مفتاحًا). كان اسمه الأصلي ينتهي بـ`.csv.xls`، ومحتواه CSV نصي؛ لذلك اتعدل الامتداد هنا فقط.
- `data/model_market_summary4.csv`: ملخص 281 موديلًا، منقول من ملف CSV ذي امتداد `.csv.xls`.
- `reports/final_engineering_report4.md`: التقرير الكامل للدورات والتقييم والتسرب والقيود.
- `reports/dev_trackA_predictions4.csv`: توقعات Dev لـ1,249 صفًا لمراجعة المقاييس والأخطاء، وليس بيانات تدريب.
- `reference/offline_online_workflow.jpeg`: مخطط مراحل الـoffline والـonline المرفق.
- `WORKFLOW_STATUS.md`: حالة التسليم والخطوات العملية المتبقية.

## نقطة مهمة لإعادة التشغيل

الإعداد يشير أيضًا إلى ملفات غير مرفقة هنا: `artifacts/final_hierarchical_maps.joblib` و`artifacts/final_tfidf_ridge.joblib` و`data/phone_specs_by_model.csv`. كذلك لا يوجد في هذا المجلد كود feature engineering والتنبؤ الذي يقرأ الإعداد ويعيد بناء الميزات بالترتيب نفسه. لذلك الـCatBoost وحده ليس حزمة inference مكتملة حتى الآن. لا تغيّري مسارات الإعداد أو تنقلي الملف إلى التطبيق قبل تجميع هذه التبعيات وربطها.

المجلد `PhoneWorkflowLab` الموجود في جذر المشروع يحتوي نموذجًا وبياناتًا وواجهة أقدم ببنية مختلفة؛ لا يُفترض أنه يشغّل ملفات Iter 15 مباشرة.

## الكود الجاري في هذا المجلد

- `src/features.py`: فحص أسماء الخصائص وترتيبها مقابل ملف CatBoost والإعدادات.
- `src/pricing.py`: واجهة تقدير سعر **على مستوى الموديل من OOF summary** إلى أن تصل تبعيات CatBoost الناقصة.
- `src/ranker.py` و`src/market.py`: ترشيح موديلات من ملخص السوق؛ لا يدعيان توفر إعلانات فردية.
- `features.md` و`DEPENDENCY_AUDIT.md`: خريطة الميزات والتبعيات التي تمنع إعادة inference المطابقة.
- `tests/check_tools.py`: فحص smoke دون تدريب.

شغّلي محليًا بعد تثبيت `requirements.txt` من داخل `FINAL_FINAL`:

```powershell
python -m pip install -r requirements.txt
python tests/check_tools.py
```

التقدير الحالي من summary لا يشغّل CatBoost نفسه. الملفات المفقودة التي يشير إليها الإعداد موثقة في `DEPENDENCY_AUDIT.md`.

مثال Tool 2:

```python
from src.market import load_frames, recommend_phones
market, specs = load_frames()
results = recommend_phones(
    market, specs, budget_max=30000, brand="apple",
    min_storage_gb=128, min_ram_gb=6, top_k=5,
)
```

للتجربة من الطرفية دون here-string أو شات بوت:

```powershell
python tests\try_recommend_phones.py --budget-max 50000 --brand apple --min-storage-gb 128 --min-ram-gb 6 --top-k 5
```

ويمكن تمرير dict أيضًا: `recommend_phones({"budget_max_egp": 30000, "brand": "apple", "top_k": 5})`.

لتجربة Tool 1 من الطرفية:

```powershell
python tests\try_estimate_phone_price.py --model "iPhone 13 128GB"
python tests\try_estimate_phone_price.py --model "سامسونج A56" --storage-gb 256 --condition 2 --battery-health 86
python tests\test_pricing.py
```

تقدير Tool 1 الحالي مصدره متوسطات OOF في ملخص السوق، ولا يشغّل CatBoost حتى تصل المكونات الناقصة المذكورة في `DEPENDENCY_AUDIT.md`.

## تشغيل المساعد متعدد الأدوار

أضيفت طبقة محادثة إلى المشروع الحالي مع الاحتفاظ بأسماء الخانات `budget_max`, `min_storage_gb`, `min_ram_gb`, `model_name`, `storage_gb`, `ram_gb`, `condition`, و`battery_health`. تستخرج طبقة LLM الخانات من العربية والإنجليزية، بينما الأسئلة التالية والأدوات والنتائج تبقى محكومة بكود Python. حالة المحادثة محفوظة في `session_state` ويجب على العميل إرجاعها مع الرسالة التالية.

إعدادات Gemini الموجودة في `.env` تُقرأ من جذر `FINAL_FINAL`؛ لا تنسخي المفتاح إلى ملفات الكود أو تشاركي `.env`. ملف `.env.example` يوضح أسماء الإعدادات فقط.

بعد تثبيت الاعتماديات (`python -m pip install -r requirements.txt`) شغّلي واحدًا من:

```powershell
# محادثة تفاعلية من الطرفية
python run_chat.py

# واجهة ويب RTL محلية
python gradio_serve.py

# API محلي، في نافذة طرفية مستقلة
python serve.py
```

واجهة API على `http://127.0.0.1:8000`، والتوثيق التفاعلي على `http://127.0.0.1:8000/docs`. نقطة `/chat` تستقبل `{"message": "...", "session_state": {}}` وتعيد الرد والحالة الجديدة مع حقلي `llm_used` و`llm_reply_used`. كما تتوفر أداتا السعر والترشيح مستقلتين عبر `/tools/estimate_phone_price` و`/tools/recommend_phones`. لا يتطلب التطبيق إعادة تدريب.

في الشراء يسأل المساعد عن الميزانية أولًا، ثم البراند والتخزين والرام التي لم تذكرها العميلة؛ يمكن الإجابة بـ«أي ماركة/أي مساحة/أي رام». عند اكتمالها يرشح موديلات فقط من الداتا الحالية، بميزانية مبنية على وسيط سعر الطلب وبحد أدنى خمسة إعلانات في الملخص. لا توجد إعلانات فردية أو روابط شراء في الداتا.

في البيع يجمع المساعد الموديل والتخزين والرام والحالة وصحة البطارية قبل التقدير. تفاصيل التخزين/الرام والحالة والبطارية تُجمع وتُمرر، لكن ملخص OOF الحالي لا يعدل السعر بها؛ الرد يوضح ذلك. إذا طلبت العميلة صراحة تقديرًا مبدئيًا، يمكن المتابعة بالمعلومات الناقصة مع ظهور القيود. تقدير السعر ما زال من ملخص السوق على مستوى الموديل، ولا يشغّل CatBoost إلى أن تتوفر ملفات الـstack وfeature builder المذكورة أعلاه.
