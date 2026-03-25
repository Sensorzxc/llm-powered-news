"""Сбор статей из RSS-фидов: feedparser + trafilatura."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from time import mktime

import feedparser
import trafilatura

from news_digest.config import FeedConfig
from news_digest.storage import Article

logger = logging.getLogger(__name__)

# User-Agent чтобы фиды не блокировали запросы
USER_AGENT = "NewsDigestBot/1.0 (Python; feedparser)"


def fetch_feeds(
    feeds: list[FeedConfig],
    max_age_hours: int = 24,
) -> list[Article]:
    """Собирает статьи из списка RSS-фидов.

    Args:
        feeds: список фидов для парсинга
        max_age_hours: максимальный возраст статьи в часах (по умолчанию 24)

    Returns:
        список уникальных статей, отсортированных по дате
    """
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
    articles: list[Article] = []
    seen_urls: set[str] = set()

    for feed_cfg in feeds:
        feed_articles = _fetch_single_feed(feed_cfg, cutoff, seen_urls)
        articles.extend(feed_articles)
        logger.info("Фид '%s': получено %d статей", feed_cfg.name, len(feed_articles))

    # Сортируем по дате (свежие первыми)
    articles.sort(key=lambda a: a.published_at or datetime.min, reverse=True)
    logger.info("Всего собрано %d статей из %d фидов", len(articles), len(feeds))
    return articles


def _fetch_single_feed(
    feed_cfg: FeedConfig,
    cutoff: datetime,
    seen_urls: set[str],
) -> list[Article]:
    """Парсит один RSS-фид и извлекает полный текст статей.

    Args:
        feed_cfg: конфигурация фида
        cutoff: минимальная дата публикации
        seen_urls: множество уже обработанных URL (для дедупликации)

    Returns:
        список статей из этого фида
    """
    try:
        parsed = feedparser.parse(feed_cfg.url, agent=USER_AGENT)
    except Exception as e:
        logger.warning("Не удалось распарсить фид '%s': %s", feed_cfg.name, e)
        return []

    if parsed.bozo and not parsed.entries:
        logger.warning("Фид '%s' вернул ошибку: %s", feed_cfg.name, parsed.bozo_exception)
        return []

    articles: list[Article] = []
    for entry in parsed.entries:
        url = entry.get("link", "")
        if not url or url in seen_urls:
            continue

        # Парсим дату публикации
        published = _parse_entry_date(entry)
        if published and published < cutoff:
            continue

        # Извлекаем полный текст
        content = _extract_content(url, entry)
        if not content:
            continue

        seen_urls.add(url)
        articles.append(
            Article(
                url=url,
                title=entry.get("title", "Без заголовка"),
                source=feed_cfg.name,
                published_at=published,
                content=content,
            )
        )

    return articles


def _parse_entry_date(entry: feedparser.FeedParserDict) -> datetime | None:
    """Извлекает дату публикации из записи RSS.

    Args:
        entry: запись из feedparser

    Returns:
        datetime с timezone UTC или None
    """
    time_struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if time_struct:
        try:
            return datetime.fromtimestamp(mktime(time_struct), tz=timezone.utc)
        except (ValueError, OverflowError):
            pass
    return None


def _extract_content(url: str, entry: feedparser.FeedParserDict) -> str:
    """Извлекает полный текст статьи через trafilatura, с fallback на RSS summary.

    Args:
        url: URL статьи
        entry: запись из feedparser (для fallback)

    Returns:
        текст статьи или пустая строка
    """
    # Пробуем trafilatura
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded)
            if text and len(text) > 100:
                return text
    except Exception as e:
        logger.debug("trafilatura не смог извлечь '%s': %s", url, e)

    # Fallback: берём summary из RSS
    summary = entry.get("summary", "")
    if summary:
        # Убираем HTML-теги грубо (trafilatura не помог, значит берём что есть)
        from trafilatura import extract

        clean = extract(f"<html><body>{summary}</body></html>")
        return clean or summary

    return ""
