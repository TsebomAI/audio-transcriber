"""Оркестрация: входной каталог -> диаризация + ASR -> фразы с персонажами."""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from .alignment import (
    apply_speaker_names,
    assign_speakers,
    build_phrases,
    smooth_speaker_boundaries,
)
from .asr import load_model, transcribe_words
from .audio import convert_to_wav, find_audio_files
from .config import Config, ConfigError, load_config
from .diarize import diarize, load_pipeline
from .formatters import format_json, format_srt, format_txt, format_vtt

logger = logging.getLogger("audio-transcriber")


def _render(fmt: str, phrases, source_name: str, language: str | None) -> str:
    if fmt == "txt":
        return format_txt(phrases)
    if fmt == "srt":
        return format_srt(phrases)
    if fmt == "vtt":
        return format_vtt(phrases)
    if fmt == "json":
        return format_json(phrases, source=source_name, language=language)
    raise ValueError(f"Неизвестный формат вывода: {fmt}")


def process_file(audio_path: Path, config: Config, whisper_model, pipeline) -> list[Path]:
    """Обрабатывает один файл и возвращает список созданных файлов результата."""
    logger.info("=" * 70)
    logger.info("Обработка: %s", audio_path.name)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="audio-transcriber-") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio-16k.wav"
        convert_to_wav(audio_path, wav_path)
        turns = diarize(wav_path, pipeline, config)

    words = transcribe_words(whisper_model, audio_path, config)
    if not words:
        logger.warning("Речь в файле %s не обнаружена", audio_path.name)

    assigned = assign_speakers(words, turns)
    if config.smooth_boundaries:
        assigned = smooth_speaker_boundaries(assigned)
    phrases = build_phrases(
        assigned,
        pause_gap=config.pause_gap,
        max_duration=config.max_phrase_duration,
    )
    named = apply_speaker_names(phrases, config.speaker_names)

    language = config.language if config.language != "auto" else None
    outputs: list[Path] = []
    for fmt in config.output_formats:
        target = config.output_dir / f"{audio_path.stem}.{fmt}"
        target.write_text(_render(fmt, named, audio_path.name, language), encoding="utf-8")
        outputs.append(target)
        logger.info("Записано: %s (фраз: %d)", target, len(named))
    return outputs


def _process_directory(config: Config, whisper_model, pipeline) -> int:
    files = find_audio_files(config.input_dir, config.audio_extensions)
    if not files:
        logger.warning(
            "В каталоге %s нет аудиофайлов (ожидаются: %s)",
            config.input_dir,
            ", ".join(config.audio_extensions),
        )
        return 0

    logger.info("Найдено файлов: %d", len(files))
    failed = 0
    for audio_path in files:
        try:
            process_file(audio_path, config, whisper_model, pipeline)
        except Exception:  # noqa: BLE001 — ошибка одного файла не ломает остальных
            failed += 1
            logger.exception("Ошибка при обработке %s", audio_path.name)

    if failed:
        logger.error("Не удалось обработать файлов: %d из %d", failed, len(files))
    return 1 if failed else 0


def _watch(config: Config, whisper_model, pipeline) -> int:
    """Режим наблюдения: каждые WATCH_INTERVAL секунд обрабатывать новые файлы."""
    logger.info(
        "Режим наблюдения: проверка каталога %s каждые %.0f c (Ctrl+C — выход)",
        config.input_dir,
        config.watch_interval,
    )
    processed: dict[Path, tuple[float, int]] = {}
    exit_code = 0
    while True:
        try:
            files = find_audio_files(config.input_dir, config.audio_extensions)
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            return 2

        for audio_path in files:
            try:
                stat = audio_path.stat()
            except OSError:
                continue
            signature = (stat.st_mtime, stat.st_size)
            if processed.get(audio_path) == signature:
                continue
            try:
                process_file(audio_path, config, whisper_model, pipeline)
            except Exception:  # noqa: BLE001
                exit_code = 1
                logger.exception("Ошибка при обработке %s", audio_path.name)
            else:
                processed[audio_path] = signature

        time.sleep(config.watch_interval)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(
        prog="audio-transcriber",
        description=(
            "Расшифровка аудиофайлов (MP3) с разделением по персонажам. "
            "Настройки — через переменные окружения (см. .env.example)."
        ),
    )
    parser.add_argument("--input", help="каталог с аудиофайлами (перекрывает INPUT_DIR)")
    parser.add_argument("--output", help="каталог для результатов (перекрывает OUTPUT_DIR)")
    parser.add_argument("--language", help="язык: auto, en, de, … (перекрывает LANGUAGE)")
    parser.add_argument("--model", help="модель Whisper (перекрывает WHISPER_MODEL)")
    args = parser.parse_args(argv)

    try:
        config = load_config()
    except ConfigError as exc:
        logger.error("Ошибка конфигурации: %s", exc)
        return 2

    if args.input:
        config = replace(config, input_dir=Path(args.input).expanduser())
    if args.output:
        config = replace(config, output_dir=Path(args.output).expanduser())
    if args.language:
        config = replace(config, language=args.language.lower())
    if args.model:
        config = replace(config, whisper_model=args.model)

    if not config.input_dir.is_dir():
        logger.error(
            "Каталог %s не существует. Смонтируйте его в контейнер "
            "(см. docker-compose.yml) или укажите --input.",
            config.input_dir,
        )
        return 2

    try:
        config.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Не удалось создать каталог вывода %s: %s", config.output_dir, exc)
        return 2

    try:
        pipeline = load_pipeline(config)
        whisper_model = load_model(config)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 2

    try:
        if config.watch_interval > 0:
            return _watch(config, whisper_model, pipeline)
        return _process_directory(config, whisper_model, pipeline)
    except KeyboardInterrupt:
        logger.info("Остановлено пользователем")
        return 130