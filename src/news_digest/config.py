"""Загрузка конфигурации из config.yaml и .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv


@dataclass
class FeedConfig:
    """Один RSS-фид."""

    name: str
    url: str


@dataclass
class ScheduleConfig:
    """Расписание отправки дайджеста."""

    digest_hour: int = 8
    digest_minute: int = 0
    timezone: str = "Europe/Moscow"


@dataclass
class SummarizerConfig:
    """Параметры суммаризации."""

    refine_model: str = "claude-haiku-4.5"
    final_model: str = "claude-sonnet-4"
    max_articles_per_digest: int = 30
    language: str = "ru"
    # Base URL для API-провайдера (AITunnel, Anthropic и т.д.)
    api_base_url: str = "https://api.aitunnel.ru"


@dataclass
class StorageConfig:
    """Пути к хранилищам."""

    sqlite_path: str = "./data/articles.db"
    chroma_path: str = "./data/chroma"


@dataclass
class Config:
    """Главный конфиг приложения."""

    feeds: list[FeedConfig] = field(default_factory=list)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    summarizer: SummarizerConfig = field(default_factory=SummarizerConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    # Секреты из .env
    anthropic_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""


def load_config(config_path: str = "config.yaml", env_path: str = ".env") -> Config:
    """Загружает конфиг из YAML-файла и секреты из .env.

    Args:
        config_path: путь к config.yaml
        env_path: путь к .env файлу

    Returns:
        Config с загруженными параметрами

    Raises:
        FileNotFoundError: если config.yaml не найден
        ValueError: если отсутствуют обязательные секреты
    """
    # Загружаем .env
    load_dotenv(env_path)

    # Читаем YAML
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Конфиг не найден: {config_path}")

    with open(config_file, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    # Парсим фиды
    feeds = [FeedConfig(name=f["name"], url=f["url"]) for f in raw.get("feeds", [])]

    # Парсим секции
    schedule_raw = raw.get("schedule", {})
    schedule = ScheduleConfig(**schedule_raw)

    summarizer_raw = raw.get("summarizer", {})
    summarizer = SummarizerConfig(**summarizer_raw)

    storage_raw = raw.get("storage", {})
    storage = StorageConfig(**storage_raw)

    # Секреты из окружения
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

    if not api_key or api_key == "your-api-key-here":
        raise ValueError("ANTHROPIC_API_KEY не задан в .env")
    if not bot_token or bot_token == "your-bot-token-here":
        raise ValueError("TELEGRAM_BOT_TOKEN не задан в .env")

    return Config(
        feeds=feeds,
        schedule=schedule,
        summarizer=summarizer,
        storage=storage,
        anthropic_api_key=api_key,
        telegram_bot_token=bot_token,
        telegram_chat_id=chat_id,
    )
