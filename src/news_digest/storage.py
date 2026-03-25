"""SQLite хранилище для статей и дайджестов."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class Article:
    """Статья из RSS-фида."""

    url: str
    title: str
    source: str
    published_at: datetime | None
    content: str
    summary: str = ""
    is_processed: bool = False

    @property
    def id(self) -> str:
        """Уникальный ID — hash от URL."""
        return hashlib.sha256(self.url.encode()).hexdigest()[:16]


class ArticleDB:
    """Обёртка над SQLite для хранения статей и дайджестов."""

    def __init__(self, db_path: str = "./data/articles.db") -> None:
        """Инициализация БД, создание таблиц если не существуют.

        Args:
            db_path: путь к файлу SQLite
        """
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        """Создаёт таблицы articles и digests."""
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS articles (
                id TEXT PRIMARY KEY,
                url TEXT UNIQUE NOT NULL,
                title TEXT,
                source TEXT,
                published_at DATETIME,
                fetched_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                content TEXT,
                summary TEXT DEFAULT '',
                is_processed BOOLEAN DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS digests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                content TEXT,
                articles_count INTEGER
            );
        """)
        self.conn.commit()

    def save_articles(self, articles: list[Article]) -> int:
        """Сохраняет статьи в БД, дубликаты игнорируются.

        Args:
            articles: список статей для сохранения

        Returns:
            количество новых (реально вставленных) статей
        """
        inserted = 0
        for article in articles:
            try:
                self.conn.execute(
                    """INSERT OR IGNORE INTO articles
                       (id, url, title, source, published_at, content, summary)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        article.id,
                        article.url,
                        article.title,
                        article.source,
                        article.published_at.isoformat() if article.published_at else None,
                        article.content,
                        article.summary,
                    ),
                )
                if self.conn.total_changes:
                    inserted += 1
            except sqlite3.Error:
                continue
        self.conn.commit()
        return inserted

    def get_unprocessed(self) -> list[Article]:
        """Возвращает статьи, ещё не включённые в дайджест."""
        rows = self.conn.execute(
            "SELECT * FROM articles WHERE is_processed = 0 ORDER BY published_at DESC"
        ).fetchall()
        return [self._row_to_article(row) for row in rows]

    def mark_processed(self, article_ids: list[str]) -> None:
        """Помечает статьи как обработанные (включены в дайджест).

        Args:
            article_ids: список ID статей
        """
        if not article_ids:
            return
        placeholders = ",".join("?" for _ in article_ids)
        self.conn.execute(
            f"UPDATE articles SET is_processed = 1 WHERE id IN ({placeholders})",
            article_ids,
        )
        self.conn.commit()

    def save_digest(self, content: str, articles_count: int) -> int:
        """Сохраняет сгенерированный дайджест.

        Args:
            content: текст дайджеста
            articles_count: количество статей в дайджесте

        Returns:
            ID созданного дайджеста
        """
        cursor = self.conn.execute(
            "INSERT INTO digests (content, articles_count) VALUES (?, ?)",
            (content, articles_count),
        )
        self.conn.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    def _row_to_article(self, row: sqlite3.Row) -> Article:
        """Конвертирует строку из БД в Article."""
        published = None
        if row["published_at"]:
            try:
                published = datetime.fromisoformat(row["published_at"])
            except ValueError:
                pass

        return Article(
            url=row["url"],
            title=row["title"] or "",
            source=row["source"] or "",
            published_at=published,
            content=row["content"] or "",
            summary=row["summary"] or "",
            is_processed=bool(row["is_processed"]),
        )

    def close(self) -> None:
        """Закрывает соединение с БД."""
        self.conn.close()
