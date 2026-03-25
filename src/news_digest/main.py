"""Точка входа: инициализация компонентов и запуск бота."""

from __future__ import annotations

import logging
import sys

from news_digest.bot import NewsBot
from news_digest.config import load_config
from news_digest.embeddings import ArticleIndex
from news_digest.storage import ArticleDB
from news_digest.summarizer import DigestSummarizer

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Главная функция: загрузка конфига, инициализация компонентов, запуск бота."""
    try:
        config = load_config()
    except (FileNotFoundError, ValueError) as e:
        logger.error("Ошибка конфигурации: %s", e)
        sys.exit(1)

    logger.info("Конфиг загружен: %d фидов", len(config.feeds))

    # Инициализация компонентов
    db = ArticleDB(config.storage.sqlite_path)
    index = ArticleIndex(config.storage.chroma_path)
    summarizer = DigestSummarizer(config.anthropic_api_key, config.summarizer)

    # Запуск бота (блокирующий вызов)
    bot = NewsBot(config, db, index, summarizer)
    try:
        bot.run()
    except KeyboardInterrupt:
        logger.info("Бот остановлен")
    finally:
        db.close()


if __name__ == "__main__":
    main()
