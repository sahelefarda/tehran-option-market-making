# راهنمای کامل مخزن بک‌تست بازارگردانی بورس تهران (`tehran-option-market-making`)

این مخزن یک چارچوب **پژوهشی و آفلاین/تاریخی** برای شبیه‌سازی بازارگردانی روی:
1. **سهام بورس تهران** (`tehran_mm.py`)
2. **اختیار معامله تکی با هج دلتا** (`options_mm.py`)
3. **جفت اختیار Call/Put دلتا-خنثی** (`option_pair_mm.py`)

> **هشدار مهم:** این کدها **سیستم معاملاتی زنده یا ارسال سفارش به کارگزاری نیستند**. صف‌بندی واقعی کارگزاری، اعتبار/وجه تضمین، توقف نماد، حراج ناپیوسته و قوانین تسویه لحظه‌ای در این مدل شبیه‌سازی نشده‌اند. واحد پولی در محاسبات مطابق داده‌های ورودی **ریال** است.

---

## ۱. ساختار فایل‌ها و نقش هر ماژول

| فایل | نقش |
| :--- | :--- |
| `heston_model.py` | هسته قیمت‌گذاری اروپایی با مدل نوسان تصادفی هستون (`HestonParams`) و محاسبه دلتا با تفاضل محدود مرکزی روی قیمت پایه. |
| `tehran_mm.py` | نرمال‌سازی دفتر سفارش و معاملات، بک‌تست بازارگردانی سهم، دریافت داده از `finpy-tse` (با پیش‌فرض تاریخ جلالی) و خروجی `results/`. |
| `options_mm.py` | بک‌تست بازارگردانی اختیار تکی با مدل هستون (و امکان fallback به بلک‌شولز)، هج دلتا روی دارایی پایه و خروجی `option-results/`. |
| `option_pair_mm.py` | بک‌تست جفت اتمیک Call/Put دلتا-خنثی، پر شدن هم‌زمان دو ضلع در یک بازه، کارمزد تفکیکی خرید/فروش و خروجی `pair-results/`. |
| `calibrate_heston.py` | برازش اولیه `HestonParams` روی قیمت‌های بازار با وزن‌دهی (`none`، `mid`، `vega`)، جریمه نرم شرط فلر و خروجی JSON. |
| `test_tehran_mm.py` | تست‌های واحد `pytest` برای ماژول سهم. |
| `test_options_mm.py` | تست‌های واحد `pytest` برای ماژول اختیار تکی و بلک‌شولز/هستون. |
| `test_option_pair_mm.py` | تست‌های واحد `pytest` برای منطق جفت‌سازی دلتا-خنثی و CLI. |
| `requirements.txt` | وابستگی‌های پایتون (`pandas`، `numpy`، `finpy-tse`، `scipy`، `pytest`). |

---

## ۲. منطق برنامه (Engine Logic)

1. **ساخت مظنه و اعمال محدودیت‌ها:** در هر گام زمانی بین دو اسنپ‌شات دفتر سفارش، ابتدا ارزش منصفانه و دلتا محاسبه می‌شوند؛ سپس با `inventory_skew` مرکز مظنه جابه‌جا شده، عرض اسپرد با کف تیک و نوسان تعدیل می‌شود و در نهایت به `tick_size`، محدوده `best_ask`/`best_bid` و دامنه‌های مجاز (`day_ll` / `day_ul`) محدود می‌گردد. اگر مظنه پس از این قیود کراس یا نامعتبر شود، آن گام رد شده و در `skipped_crossed_quotes` شمرده می‌شود.
2. **قانون پر شدن (`trade-through`):** معاملات تاریخیِ درون بازه فقط زمانی سفارش شبیه‌سازی‌شده را پر می‌کنند که قیمت معامله از مظنه عبور کرده باشد (`trade_price < bid` برای خرید، `trade_price > ask` برای فروش) و حجم قابل‌اجرا با `execution_fraction`، `lot_size`، باقیمانده مظنه و سقف موجودی هم‌تراز شود.
3. **هج دلتا در `options_mm.py`:** پیش از ثبت مظنه هر بازه (و یک بار در پایان)، هدف سهم هج از `option_position * delta * multiplier` محاسبه و با توجه به `hedge_lot_size`، `allow_short_hedge` و حجم موجود در بهترین مظنه دارایی پایه متعادل می‌شود.
4. **اجرای اتمیک در `option_pair_mm.py`:** یک معامله جفتی فقط وقتی ثبت می‌شود که در یک بازه مشترک، هر دو ضلع Call و Put از مظنه‌های متناظر خود عبور کرده باشند؛ اندازه Put با `delta_neutral_put_position` برای خنثی‌سازی دلتای Call پس از تغییر تعیین می‌شود.
5. **مدل هستون و برازش:** `heston_model.py` قیمت Call اروپایی را با انتگرال‌گیری سیمپسون روی تابع مشخصه هستون می‌سنجد، Put را از رابطه برابری Put-Call می‌گیرد و دلتا را با تفاضل محدود مرکزی روی `spot` تخمین می‌زند. `calibrate_heston.py` پارامترها را با حداقل مربعات وزن‌دار و جریمه نرم برای انحراف از شرط فلر برازش می‌دهد.

---

## ۳. خلاصه اصلاحات کلیدی اعمال‌شده

* **هم‌خوانی تقویم جلالی و میلادی:** در توابع دریافت `finpy-tse`، مقدار پیش‌فرض `jalali_date=True` تنظیم شد و سوییچ `--gregorian` برای تاریخ‌های میلادی اضافه گردید.
* **اصلاح منطق جفت‌سازی در `_pair_order_size`:** بررسی ظرفیت و علامت Put با `allow_short_pairs` اصلاح شد تا خرید جفت‌های دلتا-خنثی به‌درستی ارزیابی شود.
* **جایگزینی هسته قیمت‌گذاری:** در `options_mm.py` و `option_pair_mm.py` مدل **هستون** به‌عنوان پیش‌فرض قرار گرفت و بلک‌شولز با `--pricing-model bs` در دسترس ماند.
* **پایداری داده‌ها و خروجی‌ها:** چک خالی بودن DataFrame، گرد کردن تیک با دقت کنترل‌شده، استفاده از لیست‌های موازی به جای `iloc` در حلقه‌های داخلی و افزودن `skipped_crossed_quotes` به `summary.json`.

---

## ۴. محدودیت‌های مدل و داده‌ها

* **ساختار دفتر سفارش و صف:** اولویت صف، لغو/تغییر سفارش و تاثیر حجم واقعی صف روی پر شدن جزئی مدل نشده‌اند.
* **تشخیص جهت معامله:** سمت مهاجم (خریدار/فروشنده آغازگر) از نوار معاملات استخراج نمی‌شود.
* **فرض‌های مالی و تسویه:** وجه تضمین، کارمزدهای پلکانی/ثابت واقعی، توقف‌های نماد، حراج‌های ناپیوسته و تفاوت‌های احتمالی اعمال زودهنگام/تسویه در بازار مشتقه لحاظ نشده‌اند.
* **دقت عددی و هم‌زمانی:** استفاده از اعشار شناور برای مبالغ بزرگ ریالی، ناهماهنگی زمانی بین اسنپ‌شات‌های `finpy-tse` و وابستگی دلتای عددی هستون به کیفیت کالیبراسیون می‌تواند روی `net_pnl` و `residual_delta` اثر بگذارد.

---

## ۵. نصب و راه‌اندازی محیط

```bash
python -m venv .venv
source .venv/bin/activate        # ویندوز: .venv\Scripts\activate
pip install -r requirements.txt
pytest -v
```
اگر در اجرای pytest خطای مسیر ایمپورت دیدید:
```
PYTHONPATH=. pytest -v
```

. برازش اولیه پارامترهای مدل هستون (calibrate_heston.py)
​فرمت CSV ورودی
​فایل ورودی باید ستون‌های زیر را داشته باشد (مقادیر به ریال):
​spot: قیمت لحظه‌ای دارایی پایه
​strike: قیمت اعمال
​time_years: زمان باقیمانده تا سررسید به سال (مثلاً days / 365.0)
​option_type: call یا put
​market_price: قیمت مشاهده‌شده در بازار
​دستور اجرا
```
python calibrate_heston.py \
  --input chain_quotes.csv \
  --risk-free-rate 0.25 \
  --weighting mid \
  --feller-penalty 0.05 \
  --max-nfev 80 \
  --output results/heston_params.json
```
کنترل کیفیت برازش
​rmse و mae را نسبت به اسپرد بازار بسنجید.
​مقدار feller_satisfied را بررسی کنید؛ در مدل هستون شرط 2\kappa\theta > \sigma^2 به حفظ مثبت بودن واریانس کمک می‌کند.
​۷. اجرای بک‌تست‌ها و نمونه فرمان‌ها
​۷.۱. بازارگردانی سهم (tehran_mm.py)
```
python tehran_mm.py \
  --symbol فولاد \
  --start-date 1404-10-01 \
  --end-date 1404-10-02 \
  --tick-size 1.0 \
  --order-size 100 \
  --max-inventory 1000 \
  --lot-size 1 \
  --fee-rate 0.004 \
  --output results/folad

```
۷.۲. اختیار تکی با هج دلتا (options_mm.py)
```
python options_mm.py \
  --option-symbol ضخود1 \
  --underlying-symbol خودرو \
  --option-type call \
  --strike 5000 \
  --expiry 2026-06-20 \
  --multiplier 1000 \
  --start-date 1404-10-01 \
  --end-date 1404-10-02 \
  --pricing-model heston \
  --heston-v0 0.12 \
  --heston-kappa 2.0 \
  --heston-theta 0.12 \
  --heston-sigma 0.5 \
  --heston-rho -0.6 \
  --risk-free-rate 0.25 \
  --option-tick-size 1.0 \
  --max-inventory 10 \
  --fee-rate 0.001 \
  --output option-results/khodro_call
```
۷.۳. جفت اختیار Call/Put دلتا-خنثی (option_pair_mm.py)
```
python option_pair_mm.py \
  --call-symbol ضخودC \
  --put-symbol ضخودP \
  --underlying-symbol خودرو \
  --strike 5000 \
  --expiry 2026-06-20 \
  --multiplier 1000 \
  --start-date 1404-10-01 \
  --end-date 1404-10-02 \
  --pricing-model heston \
  --risk-free-rate 0.25 \
  --call-tick-size 1.0 \
  --put-tick-size 1.0 \
  --max-inventory 10 \
  --buy-fee-rate 0.001 \
  --sell-fee-rate 0.0015 \
  --allow-short-pairs \
  --output pair-results/khodro_pair
```
. تفسیر فایل‌های خروجی
​quotes.csv / pair_quotes.csv: مظنه‌های شبیه‌سازی‌شده (bid/ask)، ارزش منصفانه، دلتا، موجودی و دلتای باقیمانده در هر بازه.
​fills.csv / option_fills.csv / paired_fills.csv: معاملات پرشده صرفاً بر اساس عبور معامله بازار از مظنه‌ها، همراه با کارمزد و موجودی پس از معامله.
​underlying_hedges.csv: سفارش‌های هج انجام‌شده روی دارایی پایه در options_mm.py.
​summary.json: جمع‌بندی نهایی شامل pricing_model، net_pnl، cash، fees، موجودی‌های پایانی، skipped_crossed_quotes و نسخه‌برداری از config.
​۹. عیب‌یابی سریع
​تعداد معاملات (fill_count / paired_fill_count) صفر است: عرض اسپرد (min_half_spread_ticks یا volatility_spread_multiplier) را بررسی کنید یا ببینید skipped_crossed_quotes بالاست یا خیر.
​هج انجام نمی‌شود (hedge_count == 0): اگر پوزیشن اختیار شورت است و سهم پایه اجازه فروش شورت ندارد، با allow_short_hedge=False سفارش هج رد می‌شود.
​خطای عدم پوشش زمانی پایه: تاریخ شروع دفتر سفارش دارایی پایه باید مساوی یا زودتر از اولین مظنه اختیار باشد.
