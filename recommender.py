from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dataset import BUILDS_DATA

class BuildRecommender:
    def __init__(self, data=BUILDS_DATA):
        self.data = data

    def _custom_tokenizer(self, text: str):
        """
        Токенизирует строку, удаляя лишние пробелы и приводя к нижнему регистру.
        Разделение происходит по запятым или пробелам.
        """
        tokens = []
        for part in text.replace(',', ' ').split():
            cleaned = part.strip().lower()
            if cleaned:
                tokens.append(cleaned)
        return tokens

    def recommend(self, game: str, goal: str, user_items: str, top_n: int = 3):
        """
        Метод ранжирования сборок на основе косинусного сходства векторов TF-IDF.
        """
        # Фильтрация базы данных под конкретную игру и цель
        filtered_builds = [
            b for b in self.data 
            if b["game"].lower() == game.lower() and b["goal"].lower() == goal.lower()
        ]

        if not filtered_builds:
            return []

        # Формирование списка текстов для векторизации
        build_texts = [b["required_items"] for b in filtered_builds]
        all_texts = build_texts + [user_items]

        # Обучение векторайзера на динамической выборке
        vectorizer = TfidfVectorizer(tokenizer=self._custom_tokenizer, token_pattern=None)
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        # Выделение векторов билдов и вектора пользователя
        builds_vectors = tfidf_matrix[:-1]
        user_vector = tfidf_matrix[-1:]

        # Расчет косинусного сходства
        similarities = cosine_similarity(user_vector, builds_vectors).flatten()

        # Формирование результатов
        results = []
        for idx, score in enumerate(similarities):
            # Фильтр: добавляем только те сборки, у которых совпадение строго больше 0
            if float(score) > 0.0:
                results.append({
                    "build_name": filtered_builds[idx]["build_name"],
                    "required_items": filtered_builds[idx]["required_items"],
                    "description": filtered_builds[idx]["description"],
                    "match_score": float(score)
                })

        # Если для всех доступных сборок совпадение составило 0.0%
        if not results:
            return []

        # Сортировка по убыванию релевантности
        results = sorted(results, key=lambda x: x["match_score"], reverse=True)
        return results[:top_n]