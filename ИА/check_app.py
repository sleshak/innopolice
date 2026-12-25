"""Смоук-тест Streamlit-приложения через AppTest (без браузера).

Запуск:  python check_app.py
Проверяет, что все страницы открываются без исключений и что интерактив
(форма прогноза, ползунки порога) пересчитывает страницу без ошибок.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = [
    "app.py",
    "pages/1_Данные.py",
    "pages/2_Результаты_моделей.py",
    "pages/3_Прогноз.py",
    "pages/4_Очередь_алертов.py",
]


ALERT_BANNER = "Алерт"   # страница «Прогноз» намеренно показывает алерт через st.error


def report(title: str, at: AppTest) -> int:
    """Считает только неожиданные ошибки: баннеры «Алерт» — штатный вывод модели."""
    alerts = [e for e in at.error if ALERT_BANNER in str(e.value)]
    errors = [e for e in at.error if ALERT_BANNER not in str(e.value)]
    print(f"{title}: исключений={len(at.exception)}, ошибок st.error={len(errors)}, "
          f"баннеров «Алерт»={len(alerts)}")
    for exc in at.exception:
        print("   !!!", exc.value)
    for err in errors:
        print("   !!! st.error:", err.value)
    return len(at.exception) + len(errors)


failures = 0

for page in PAGES:
    at = AppTest.from_file(str(PROJECT_DIR / page), default_timeout=120)
    at.run()
    failures += report(f"{page} (метрик={len(at.metric)}, dataframe={len(at.dataframe)})", at)

# интерактив: форма прогноза
at = AppTest.from_file(str(PROJECT_DIR / "pages/3_Прогноз.py"), default_timeout=120)
at.run()
at.button[0].click().run()            # «Подставить реальный объект»
at.button[1].click().run()            # submit формы «Оценить»
labels = [m.label for m in at.metric]
failures += report("после сабмита формы: метрики=" + str(labels[:3]), at)
if "Вероятность оружия" not in labels:
    failures += 1
    print("   !!! форма «Оценить» не показала вероятность оружия")

# интерактив: ползунок порога на странице результатов моделей
at2 = AppTest.from_file(str(PROJECT_DIR / "pages/2_Результаты_моделей.py"), default_timeout=120)
at2.run()
at2.slider[0].set_value(0.3).run()
failures += report("страница результатов, порог 0.3", at2)

# интерактив: ползунок порога в очереди алертов
at3 = AppTest.from_file(str(PROJECT_DIR / "pages/4_Очередь_алертов.py"), default_timeout=120)
at3.run()
at3.slider[0].set_value(0.5).run()
failures += report("очередь алертов, порог 0.5", at3)

print("\nИТОГО ошибок:", failures)
sys.exit(1 if failures else 0)
