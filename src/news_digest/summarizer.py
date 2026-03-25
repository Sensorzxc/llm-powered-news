"""Суммаризация статей через Claude API (stuff — все статьи в один запрос)."""

from __future__ import annotations

import logging

import anthropic

from news_digest.config import SummarizerConfig
from news_digest.storage import Article

logger = logging.getLogger(__name__)

# Промпт для отбора важных статей (Haiku — дёшево)
FILTER_PROMPT = """Вот список заголовков новостных статей. Выбери {top_n} самых важных и интересных.

Критерии важности:
- Масштаб влияния (сколько людей затронет)
- Размер сделки / инвестиции
- Технологический прорыв
- Неожиданность (не рутинная новость)

Статьи:
{titles_list}

Верни ТОЛЬКО номера выбранных статей через запятую, без пояснений. Например: 1,3,7,12,15"""

# Системный промпт для генерации дайджеста
DIGEST_SYSTEM = """Ты — редактор новостного дайджеста. Твоя задача — составить связный обзор новостей.

Правила:
- Пиши на {language}
- Группируй новости по темам с заголовками-эмодзи (например: 🤖 AI, 💰 Бизнес, 🔬 Наука)
- Объясняй почему новость важна и как связана с другими
- Не просто пересказывай — анализируй
- Начни с вступления (1-2 предложения: что сегодня главное)
- В конце каждой темы — ссылки на источники
- Общий объём — до 3000 символов
- Формат: простой текст с эмодзи, без markdown-разметки
- Компактно, но информативно"""

DIGEST_PROMPT = """Составь новостной дайджест из следующих статей:

{articles_text}

---

Сгруппируй по темам, выдели главное, добавь анализ."""

RAG_ANSWER_PROMPT = """На основе найденных статей ответь на вопрос пользователя.

Статьи:
{context}

Вопрос: {question}

Правила:
- Отвечай на {language}
- Ссылайся на конкретные статьи и источники
- Если информации недостаточно — скажи об этом
- Формат: простой текст, без markdown-разметки
- Компактно, по делу"""


class DigestSummarizer:
    """Генерация дайджестов и RAG-ответов через Claude API."""

    def __init__(self, api_key: str, config: SummarizerConfig) -> None:
        """Инициализация клиента Claude API.

        Args:
            api_key: ключ API (Anthropic или AITunnel)
            config: параметры суммаризации
        """
        self.client = anthropic.Anthropic(
            api_key=api_key,
            base_url=config.api_base_url,
            # AITunnel ожидает Authorization: Bearer, а не x-api-key
            default_headers={"Authorization": f"Bearer {api_key}"},
        )
        self.config = config

    def generate_digest(self, articles: list[Article]) -> str:
        """Генерирует дайджест: фильтрация важных (Haiku) → суммаризация (Sonnet).

        1. Haiku выбирает топ-15 самых важных статей по заголовкам (дёшево)
        2. Sonnet генерирует дайджест из отобранных статей (качество)

        Args:
            articles: список статей для дайджеста

        Returns:
            готовый текст дайджеста для Telegram
        """
        if not articles:
            return "Сегодня новых статей не найдено."

        # Ограничиваем входной пул
        articles = articles[: self.config.max_articles_per_digest]
        logger.info("Всего статей для отбора: %d", len(articles))

        # Шаг 1: Haiku отбирает топ-15 по заголовкам
        if len(articles) > 15:
            articles = self._filter_important(articles, top_n=15)
            logger.info("После фильтрации: %d статей", len(articles))

        # Шаг 2: Sonnet генерирует дайджест
        articles_parts: list[str] = []
        for i, article in enumerate(articles, 1):
            content_short = article.content[:800]
            date_str = article.published_at.strftime("%Y-%m-%d %H:%M") if article.published_at else "?"
            articles_parts.append(
                f"[{i}] {article.title}\n"
                f"Источник: {article.source} | Дата: {date_str}\n"
                f"URL: {article.url}\n"
                f"{content_short}\n"
            )

        articles_text = "\n---\n".join(articles_parts)
        system = DIGEST_SYSTEM.format(language=self.config.language)
        prompt = DIGEST_PROMPT.format(articles_text=articles_text)

        response = self.client.messages.create(
            model=self.config.final_model,
            max_tokens=4000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def _filter_important(self, articles: list[Article], top_n: int = 15) -> list[Article]:
        """Отбирает самые важные статьи по заголовкам через Haiku.

        Args:
            articles: полный список статей
            top_n: сколько статей отобрать

        Returns:
            отфильтрованный список статей
        """
        # Формируем нумерованный список заголовков
        titles_list = "\n".join(
            f"{i}. [{a.source}] {a.title}" for i, a in enumerate(articles, 1)
        )

        prompt = FILTER_PROMPT.format(top_n=top_n, titles_list=titles_list)

        try:
            response = self.client.messages.create(
                model=self.config.refine_model,  # Haiku — дёшево
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            # Парсим номера из ответа: "1,3,7,12,15"
            text = response.content[0].text.strip()
            indices = []
            for part in text.replace(" ", "").split(","):
                try:
                    idx = int(part) - 1  # 1-based → 0-based
                    if 0 <= idx < len(articles):
                        indices.append(idx)
                except ValueError:
                    continue

            if indices:
                filtered = [articles[i] for i in indices]
                logger.info(
                    "Haiku отобрал %d из %d статей", len(filtered), len(articles)
                )
                return filtered
        except Exception as e:
            logger.warning("Ошибка фильтрации через Haiku: %s, берём все", e)

        # Fallback: если Haiku не смог — берём первые top_n
        return articles[:top_n]

    def answer_question(self, question: str, context_articles: list[dict]) -> str:
        """Отвечает на вопрос пользователя на основе найденных статей (RAG).

        Args:
            question: вопрос пользователя
            context_articles: релевантные статьи из ChromaDB

        Returns:
            ответ на вопрос со ссылками на источники
        """
        if not context_articles:
            return "По этому запросу ничего не нашлось в базе статей."

        # Формируем контекст из найденных статей
        context_parts: list[str] = []
        for i, art in enumerate(context_articles, 1):
            context_parts.append(
                f"[{i}] {art.get('title', 'Без заголовка')}\n"
                f"Источник: {art.get('source', '?')}\n"
                f"URL: {art.get('url', '')}\n"
                f"Дата: {art.get('published_at', '?')}\n"
                f"Текст: {art.get('content', '')[:1000]}\n"
            )

        prompt = RAG_ANSWER_PROMPT.format(
            context="\n---\n".join(context_parts),
            question=question,
            language=self.config.language,
        )

        response = self.client.messages.create(
            model=self.config.final_model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
