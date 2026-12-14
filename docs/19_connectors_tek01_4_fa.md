# 19 — قرارداد کانکتورهای بیرونی (TEK01.4 فاز ۶)

> وضعیت: `IMPLEMENTED AND VERIFIED` (فقط قرارداد + آزمون — عمداً غیرفعال)
> ماژول: `teka_brain/ai/connectors.py` · نسخهٔ انگلیسی: `docs/en/connectors_tek01_4.md`

## ۱. هدف

TEK01.4 رابط‌های پایدار برای کانکتورهای آیندهٔ زبان، بینایی و صوت را آماده می‌کند
بدون فعال‌کردن هیچ‌کدام. هیچ مدل بیرونی واقعی صدا زده نمی‌شود، هیچ داده‌ای از فرآیند
خارج نمی‌شود و هیچ چیزی حق نوشتن در سیاست یا دانشِ مورد اطمینان را ندارد. مرز معماری
TEK01.3 حفظ شده است: مدل بیرونی «اختیاری» است، آفلاین-محور است و همیشه پشت دروازهٔ
اعتبارسنجی می‌ماند.

## ۲. اجزا

- **`BaseConnector`** — قرارداد مشترک: `describe()` فراداده + `invoke(payload, auth)`
  که همیشه `AdapterResponse` ساخت‌یافته برمی‌گرداند. در حالت آفلاین، پاسخِ ردِ
  ساخت‌یافته (`ok=False`، `error="offline_mode_no_network"`، `content=None`) بدون هیچ
  تماس شبکه‌ای.
- **`LanguageConnector` / `VisionConnector` / `AudioConnector`** — زیرکلاس‌های با
  قابلیت مشخص (`language` / `vision` / `audio`)، همه به‌صورت پیش‌فرض غیرفعال.
- **`AuthorizationToken`** — مجوز صریح (`granted`، `scope: read | write-external`)؛
  هیچ اجازهٔ ضمنی وجود ندارد و توکنِ `granted=False` اصلاً قابل ثبت نیست
  (`AuthorizationDenied`).
- **`ConnectorRegistry`** — نقطهٔ واحد توصیف و فراخوانی قابلیت‌های بیرونی. ثبتِ
  کانکتور یعنی «قابل توصیف»، نه «مجاز»؛ فراخوانی بدون توکن صریح
  `error="no_authorization"` می‌دهد.

## ۳. تضمین‌ها (آزمون‌شده)

| تضمین | آزمون |
|---|---|
| همهٔ کانکتورها به‌صورت پیش‌فرض غیرفعال‌اند | `test_connectors_inactive_by_default` |
| فراخوانی بدون مجوز ردِ ساخت‌یافته می‌دهد، هیچ تماسی رخ نمی‌دهد | `test_invoke_without_authorization_refused` |
| توکن باید با قابلیت کانکتور مطابق باشد | `test_invoke_wrong_capability_token_refused` |
| توکن مجاز + حالت آفلاین ⇒ ردِ ساخت‌یافته و `content=None` | `test_invoke_with_grant_but_offline_refused` |
| توکنِ `granted=False` اصلاً ثبت نمی‌شود | `test_ungranted_token_rejected` |
| قابلیت ناشناخته ⇒ ردِ ساخت‌یافته | `test_unknown_connector_refused` |
| در TEK01.4 هیچ داده‌ای از مرز عبور نمی‌کند | `test_connector_never_returns_content_offline` |

## ۴. در نسخهٔ بعد چه تغییری می‌کند

فعال‌سازی هر کانکتور نیازمند: (۱) مجوز صریح کاربر به‌ازای هر قابلیت، (۲) پیاده‌سازی
واقعی انتقال در `invoke()`، (۳) مسیر خروجی از `ValidationGate` و
`ExternalKnowledgeBroker` همان TEK01.3 — یعنی دانش بیرونی فقط با
`origin="external"` و `validation_status="unverified"` وارد حافظه می‌شود و هرگز
نمی‌تواند مستقیماً جدول Q یا واقعیت‌های تأییدشده را بنویسد.

## ۵. مراجع

- `tests/test_transfer_connectors_tek01_4.py` (بخش کانکتورها)
- `teka_brain/ai/adapter.py` — لایهٔ سازگار TEK01.3 (بدون تغییر)
- `docs/09_limitations_ethics.md` — چارچوب اخلاق علمی
