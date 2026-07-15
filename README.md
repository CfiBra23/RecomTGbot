# ML Game Build Recommender Bot

Телеграм-бот, использующий TF-IDF и косинусное сходство (Cosine Similarity) из библиотеки `scikit-learn` для рекомендации оптимальных игровых билдов на основе введенного инвентаря.

## Поддерживаемые игры
* CS:GO / CS2
* Genshin Impact
* Hollow Knight: Silksong
* Zenless Zone Zero
* Hearthstone

## Установка и запуск

1. **Распакуйте архив** с проектом.
2. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```
3. Установите ваш токен телеграм-бота в переменную окружения:
   * **Linux/macOS**:
     ```bash
     export BOT_TOKEN="ваш_токен"
     ```
   * **Windows (PowerShell)**:
     ```powershell
     $env:BOT_TOKEN="ваш_токен"
     ```
   *(Также можно временно вписать его в `config.py` в поле `BOT_TOKEN`)*
4. Запустите бота:
   ```bash
   python bot.py
   ```
