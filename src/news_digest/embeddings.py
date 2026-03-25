"""ChromaDB индексация и RAG-поиск по статьям."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import chromadb

from news_digest.storage import Article

logger = logging.getLogger(__name__)


class ArticleIndex:
    """Векторный индекс статей на базе ChromaDB.

    Используется для RAG-запросов: поиск по смыслу с фильтрацией по дате.
    Эмбеддинги — встроенная модель ChromaDB (all-MiniLM-L6-v2).
    """

    COLLECTION_NAME = "articles"

    def __init__(self, chroma_path: str = "./data/chroma") -> None:
        """Инициализация ChromaDB persistent client.

        Args:
            chroma_path: путь к директории с данными ChromaDB
        """
        Path(chroma_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB инициализирован, статей в индексе: %d",
            self.collection.count(),
        )

    def add_articles(self, articles: list[Article]) -> int:
        """Добавляет статьи в векторный индекс.

        Индексируется: title + первые 500 слов контента.
        Дубликаты (по article.id) автоматически пропускаются ChromaDB (upsert).

        Args:
            articles: список статей для индексации

        Returns:
            количество добавленных статей
        """
        if not articles:
            return 0

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        for article in articles:
            # Формируем текст для эмбеддинга: заголовок + начало статьи
            words = article.content.split()[:500]
            doc_text = f"{article.title}\n\n{' '.join(words)}"

            # Метаданные для фильтрации
            meta: dict = {
                "source": article.source,
                "url": article.url,
                "title": article.title,
            }
            if article.published_at:
                meta["published_at"] = article.published_at.isoformat()
                # Timestamp для числовой фильтрации по дате
                meta["published_ts"] = int(article.published_at.timestamp())

            ids.append(article.id)
            documents.append(doc_text)
            metadatas.append(meta)

        # Upsert — если статья уже есть, обновится
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info("Добавлено/обновлено %d статей в индексе", len(ids))
        return len(ids)

    def search(
        self,
        query: str,
        n_results: int = 10,
        since: datetime | None = None,
    ) -> list[dict]:
        """Семантический поиск по индексу статей.

        Args:
            query: текстовый запрос
            n_results: максимальное количество результатов
            since: фильтр по дате — только статьи после этой даты

        Returns:
            список словарей с ключами: id, title, source, url, published_at, content, distance
        """
        where_filter = None
        if since:
            where_filter = {"published_ts": {"$gte": int(since.timestamp())}}

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error("Ошибка поиска в ChromaDB: %s", e)
            return []

        # Собираем результаты в удобный формат
        items: list[dict] = []
        if not results["ids"] or not results["ids"][0]:
            return items

        for i, doc_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            items.append({
                "id": doc_id,
                "title": meta.get("title", ""),
                "source": meta.get("source", ""),
                "url": meta.get("url", ""),
                "published_at": meta.get("published_at", ""),
                "content": results["documents"][0][i] if results["documents"] else "",
                "distance": results["distances"][0][i] if results["distances"] else 0,
            })

        return items
