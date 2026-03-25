"""Telegram-бот: ежедневный дайджест + RAG-ответы на вопросы."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from news_digest.config import Config
from news_digest.embeddings import ArticleIndex
from news_digest.fetcher import fetch_feeds
from news_digest.storage import ArticleDB
from news_digest.summarizer import DigestSummarizer

logger = logging.getLogger(__name__)

# Лимит Telegram на длину сообщения
TG_MESSAGE_LIMIT = 4096


class NewsBot:
    """Telegram-бот для новостного дайджеста."""

    def __init__(
        self,
        config: Config,
        db: ArticleDB,
        index: ArticleIndex,
        summarizer: DigestSummarizer,
    ) -> None:
        """Инициализация бота.

        Args:
            config: конфигурация приложения
            db: хранилище статей
            index: векторный индекс для RAG
            summarizer: суммаризатор
        """
        self.config = config
        self.db = db
        self.index = index
        self.summarizer = summarizer
        self.app = Application.builder().token(config.telegram_bot_token).build()

        # Регистрируем обработчики
        self.app.add_handler(CommandHandler("start", self._cmd_start))
        self.app.add_handler(CommandHandler("digest", self._cmd_digest))
        self.app.add_handler(CommandHandler("ask", self._cmd_ask))
        self.app.add_handler(CommandHandler("sources", self._cmd_sources))
        # Любой текст без команды — обрабатываем как вопрос
        self.app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_question))

    def run(self) -> None:
        """Запускает бота с ежедневным расписанием и фоновым сбором RSS."""
        job_queue = self.app.job_queue
        if job_queue:
            from datetime import time as dt_time

            # Ежедневный дайджест
            digest_time = dt_time(
                hour=self.config.schedule.digest_hour,
                minute=self.config.schedule.digest_minute,
                tzinfo=timezone.utc,  # TODO: поддержать timezone из конфига
            )
            job_queue.run_daily(self._scheduled_digest, time=digest_time)
            logger.info(
                "Ежедневный дайджест запланирован на %02d:%02d UTC",
                self.config.schedule.digest_hour,
                self.config.schedule.digest_minute,
            )

            # Фоновый сбор RSS каждые 2 часа (+ сразу при старте через 10 сек)
            job_queue.run_repeating(
                self._background_fetch, interval=7200, first=10,
            )
            logger.info("Фоновый сбор RSS каждые 2 часа")

        logger.info("Бот запущен")
        self.app.run_polling()

    async def _cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Обработчик /start — приветствие и сохранение chat_id."""
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        logger.info("Новый пользователь: chat_id=%d", chat_id)

        await update.message.reply_text(  # type: ignore[union-attr]
            "👋 Привет! Я новостной дайджест-бот.\n\n"
            "Что умею:\n"
            "• /digest — сгенерировать дайджест прямо сейчас\n"
            "• /ask <вопрос> — спросить по базе статей\n"
            "• /sources — список RSS-фидов\n"
            "• Просто напиши вопрос — я найду ответ в статьях\n\n"
            f"Ежедневный дайджест приходит в {self.config.schedule.digest_hour}:00"
        )

    async def _cmd_digest(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Обработчик /digest — принудительная генерация дайджеста."""
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        await update.message.reply_text("⏳ Собираю и анализирую новости...")  # type: ignore[union-attr]

        try:
            digest = await asyncio.to_thread(self._generate_digest_sync)
            await self._send_long_message(chat_id, digest, context)
        except Exception as e:
            logger.error("Ошибка генерации дайджеста: %s", e)
            await update.message.reply_text(f"❌ Ошибка: {e}")  # type: ignore[union-attr]

    async def _cmd_ask(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Обработчик /ask — RAG-запрос по базе статей."""
        if not context.args:
            await update.message.reply_text("Использование: /ask <вопрос>")  # type: ignore[union-attr]
            return

        question = " ".join(context.args)
        await self._process_question(update, question)

    async def _cmd_sources(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Обработчик /sources — список подключённых RSS-фидов."""
        lines = ["📡 Подключённые RSS-фиды:\n"]
        for feed in self.config.feeds:
            lines.append(f"• {feed.name}: {feed.url}")
        await update.message.reply_text("\n".join(lines))  # type: ignore[union-attr]

    async def _handle_question(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Обработчик текстовых сообщений — интерпретируем как вопрос."""
        question = update.message.text  # type: ignore[union-attr]
        if question:
            await self._process_question(update, question)

    async def _process_question(self, update: Update, question: str) -> None:
        """Обрабатывает вопрос через RAG: поиск в ChromaDB + ответ Claude.

        Args:
            update: Telegram update
            question: текст вопроса
        """
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        context_obj = self.app  # для доступа к bot

        await update.message.reply_text("🔍 Ищу в базе статей...")  # type: ignore[union-attr]

        try:
            # Поиск релевантных статей
            results = await asyncio.to_thread(self.index.search, question, 10)

            # Генерация ответа
            answer = await asyncio.to_thread(
                self.summarizer.answer_question, question, results
            )
            await self._send_long_message(
                chat_id, answer, None, bot=self.app.bot
            )
        except Exception as e:
            logger.error("Ошибка RAG-ответа: %s", e)
            await update.message.reply_text(f"❌ Ошибка: {e}")  # type: ignore[union-attr]

    async def _scheduled_digest(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Callback для ежедневной генерации и отправки дайджеста."""
        chat_id = self.config.telegram_chat_id
        if not chat_id:
            logger.warning("TELEGRAM_CHAT_ID не задан, дайджест не отправлен")
            return

        logger.info("Запуск запланированного дайджеста...")
        try:
            digest = await asyncio.to_thread(self._generate_digest_sync)
            await self._send_long_message(int(chat_id), digest, context)
        except Exception as e:
            logger.error("Ошибка запланированного дайджеста: %s", e)

    async def _background_fetch(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Фоновый сбор RSS: скачивает статьи и складывает в БД + ChromaDB."""
        logger.info("Фоновый сбор RSS...")
        try:
            articles = await asyncio.to_thread(fetch_feeds, self.config.feeds)
            if articles:
                new_count = self.db.save_articles(articles)
                self.index.add_articles(articles)
                logger.info("Фоновый сбор: %d новых из %d статей", new_count, len(articles))
            else:
                logger.info("Фоновый сбор: новых статей нет")
        except Exception as e:
            logger.error("Ошибка фонового сбора: %s", e)

    def _generate_digest_sync(self) -> str:
        """Синхронный пайплайн генерации дайджеста из накопленных статей.

        Берёт необработанные статьи за последние 24 часа.
        Если их больше лимита — Haiku отберёт важные.

        Returns:
            текст дайджеста
        """
        # 1. Свежий fetch (на случай если фоновый ещё не отработал)
        articles = fetch_feeds(self.config.feeds)
        if articles:
            new_count = self.db.save_articles(articles)
            self.index.add_articles(articles)
            logger.info("Сохранено %d новых статей в БД", new_count)

        # 2. Берём необработанные за последние 24 часа
        unprocessed = self.db.get_unprocessed()
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        recent = [
            a for a in unprocessed
            if a.published_at and a.published_at > cutoff
        ]

        if not recent:
            # Если за 24ч ничего — берём все необработанные (лучше чем ничего)
            recent = unprocessed

        if not recent:
            return "📭 Новых статей не найдено."

        # 3. Генерируем дайджест (Haiku отфильтрует если статей > 15)
        digest = self.summarizer.generate_digest(recent)

        # 4. Помечаем ВСЕ необработанные как обработанные (не только recent)
        self.db.mark_processed([a.id for a in unprocessed])
        self.db.save_digest(digest, len(recent))

        return digest

    async def _send_long_message(
        self,
        chat_id: int,
        text: str,
        context: ContextTypes.DEFAULT_TYPE | None = None,
        bot=None,
    ) -> None:
        """Отправляет длинное сообщение, разбивая на части если нужно.

        Args:
            chat_id: ID чата в Telegram
            text: текст сообщения
            context: контекст Telegram (для scheduled jobs)
            bot: объект бота (альтернатива context)
        """
        send_bot = context.bot if context else (bot or self.app.bot)

        # Разбиваем по лимиту Telegram
        chunks = self._split_message(text)
        for chunk in chunks:
            await send_bot.send_message(chat_id=chat_id, text=chunk)
            if len(chunks) > 1:
                await asyncio.sleep(0.5)  # Пауза между частями (rate limit)

    @staticmethod
    def _split_message(text: str, limit: int = TG_MESSAGE_LIMIT) -> list[str]:
        """Разбивает текст на части по лимиту, стараясь резать по абзацам.

        Args:
            text: текст для разбивки
            limit: максимальная длина одной части

        Returns:
            список частей текста
        """
        if len(text) <= limit:
            return [text]

        chunks: list[str] = []
        while text:
            if len(text) <= limit:
                chunks.append(text)
                break

            # Ищем ближайший перенос строки до лимита
            split_pos = text.rfind("\n\n", 0, limit)
            if split_pos == -1:
                split_pos = text.rfind("\n", 0, limit)
            if split_pos == -1:
                split_pos = limit

            chunks.append(text[:split_pos])
            text = text[split_pos:].lstrip("\n")

        return chunks
