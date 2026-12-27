"""Интеграционные тесты оркестрации (тяжёлые зависимости заменены заглушками)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import main as app_main
from app.alignment import Word
from app.config import Config, SpeakerNames


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    monkeypatch.setenv("INPUT_DIR", str(input_dir))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return {"input_dir": input_dir, "output_dir": tmp_path / "output"}


class TestProcessFile:
    def test_end_to_end_with_stubs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        audio = input_dir / "talk.mp3"
        audio.write_bytes(b"fake mp3")
        output_dir = tmp_path / "output"

        turns = [(0.0, 2.0, "SPEAKER_00"), (2.5, 5.0, "SPEAKER_01")]
        words = [
            Word(0.2, 0.8, "Hello"),
            Word(1.0, 1.8, "there."),
            Word(3.0, 3.5, "Hallo"),
            Word(3.6, 4.5, "Welt."),
        ]

        monkeypatch.setattr(app_main, "convert_to_wav", lambda src, dst: dst.write_bytes(b"RIFF"))
        monkeypatch.setattr(app_main, "diarize", lambda wav, pipeline, cfg: turns)
        monkeypatch.setattr(app_main, "transcribe_words", lambda model, path, cfg: words)

        config = Config(
            input_dir=input_dir,
            output_dir=output_dir,
            output_formats=("txt", "json"),
            speaker_names=SpeakerNames(ordered=("Анна",)),
        )
        outputs = app_main.process_file(audio, config, None, None)

        assert outputs == [output_dir / "talk.txt", output_dir / "talk.json"]

        txt = (output_dir / "talk.txt").read_text(encoding="utf-8")
        assert "[00:00:00.200 --> 00:00:01.800] Анна: Hello there." in txt
        assert "[00:00:03.000 --> 00:00:04.500] Персонаж 2: Hallo Welt." in txt

        payload = json.loads((output_dir / "talk.json").read_text(encoding="utf-8"))
        assert len(payload["phrases"]) == 2
        assert payload["phrases"][0]["speaker"] == "Анна"


class TestMainErrorPaths:
    def test_missing_input_dir(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        monkeypatch.setenv("INPUT_DIR", str(tmp_path / "nope"))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        assert app_main.main([]) == 2

    def test_missing_token_fails_before_heavy_imports(
        self, env: dict, monkeypatch: pytest.MonkeyPatch
    ):
        # без HF_TOKEN контейнер обязан выйти с понятной ошибкой (код 2),
        # не пытаясь импортировать pyannote
        assert app_main.main([]) == 2

    def test_bad_config(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("NUM_SPEAKERS", "много")
        assert app_main.main([]) == 2