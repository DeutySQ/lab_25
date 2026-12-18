# ЛР 25 — Обучение на своих данных и перенос знаний

**Дисциплина:** ДУП.03 «Введение в технологии искусственного интеллекта»
**Группа:** ИИ-13
**Студент:** <Фамилия Имя>
**Преподаватель:** Дрыгваль Валерия Станиславовна

## Цель работы

Сравнить обучение новой модели с переносом признаков (feature extraction),
сохранить веса и честно оценить результат на отдельном тесте.
Разобраться, чем перенос признаков отличается от fine-tuning.

## Команды запуска

```bash
python -m venv .venv
# Windows PowerShell:
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe main.py
# Linux / macOS:
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python main.py