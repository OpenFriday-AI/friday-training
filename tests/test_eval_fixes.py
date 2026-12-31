from __future__ import annotations

import json
import math
import struct
import sys
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

_EVALS_DIR = Path(__file__).resolve().parent.parent / "evals"
if str(_EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(_EVALS_DIR))

from run_benchmarks import (  # noqa: E402
    _encode_pcm16_wav_bytes,
    count_unresolved_errors,
    extract_mc_letter,
    load_audio_array,
    load_wav_bytes,
    parse_xy_coord,
    score_bbh_answer,
    strip_thinking,
    summarize_records,
)
from serve_lfm3_loop import split_thinking  # noqa: E402


def test_split_and_strip_thinking() -> None:
    assert split_thinking("") == ("", "")
    assert split_thinking("plain answer") == ("", "plain answer")
    assert split_thinking("<think>step 1\nstep 2</think>Answer: C") == ("step 1\nstep 2", "Answer: C")
    assert split_thinking("some reasoning</think>\nB") == ("some reasoning", "B")
    assert strip_thinking("reasoning</think>  Yes, plausible. ") == "Yes, plausible."
    assert strip_thinking("no tag here") == "no tag here"


def test_extract_mc_letter_avoids_english_a_and_handles_think() -> None:
    assert extract_mc_letter("and a root system (panel D).\n\nTherefore the correct option is **D**.\n\nD", "ABCD") == "D"
    assert extract_mc_letter("The poison gland is at label C.</think>C", "ABCD") == "C"
    assert extract_mc_letter("I think this is tricky.\nAnswer: H", "ABCDEFGHIJ") == "H"
    assert extract_mc_letter("Let us evaluate options.\nFinal answer is (B).", "ABCD") == "B"
    assert extract_mc_letter("Hence \\boxed{C}", "ABCD") == "C"
    assert extract_mc_letter("There is a clear difference between these.", "ABCD") == ""


def test_parse_xy_coord_recovers_malformed_xml_grounding() -> None:
    # Standard clean XML
    clean = "<tool_call>\n<function=click>\n<parameter=x>\n71\n</parameter>\n<parameter=y>\n75\n</parameter>\n</function>\n</tool_call>"
    assert parse_xy_coord({"content": clean}) == (71.0, 75.0)

    # Comma pair stuffed into <parameter=x>
    pair = "<tool_call>\n<function=click>\n<parameter=x>\n48, 85\n</parameter>\n<parameter=y>\n85\n</parameter>\n</function>\n</tool_call>"
    assert parse_xy_coord({"content": pair}) == (48.0, 85.0)

    # 4-number bbox stuffed into <parameter=x>
    bbox = "<tool_call>\n<function=click>\n<parameter=x>\n485, 871, 600, 999\n</parameter>\n<parameter=y>\n900\n</parameter>\n</function>\n</tool_call>"
    assert parse_xy_coord({"content": bbox}) == (542.5, 935.0)

    # Stray trailing bracket inside <parameter=x>
    bbox_bracket = "<tool_call>\n<function=click>\n<parameter=x>\n200, 300, 400, 500]\n</parameter>\n<parameter=y>\n400\n</parameter>\n</function>\n</tool_call>"
    assert parse_xy_coord({"content": bbox_bracket}) == (300.0, 400.0)

    # Missing <parameter=y> when x holds a pair
    no_y = "<tool_call>\n<function=click>\n<parameter=x>\n120, 340\n</parameter>\n</function>\n</tool_call>"
    assert parse_xy_coord({"content": no_y}) == (120.0, 340.0)

    # Plain click(x, y) and unparseable text
    assert parse_xy_coord({"content": "click(626, 915)"}) == (626.0, 915.0)
    assert parse_xy_coord({"content": "I cannot find that button."}) is None


def test_score_bbh_answer_avoids_substring_no_in_not() -> None:
    ok, pred, gt = score_bbh_answer(
        "It is not a common term.</think>Yes, the sentence is plausible.",
        "no",
    )
    assert not ok
    assert gt == "no"
    assert pred == "yes, the sentence is plausible"

    ok2, _, _ = score_bbh_answer("Reasoning...\n**Final answer: True**", "true")
    assert ok2

    ok3, _, _ = score_bbh_answer("Sorting done.</think>appliance\nimpede\npulitzer\nsuperior", "appliance impede pulitzer superior")
    assert not ok3  # multi-line output should stay on final line, not crash

    ok4, _, _ = score_bbh_answer("Reasoning</think>Final answer: no", "no")
    assert ok4


def test_audio_decoding_without_ffmpeg(tmp_path: Path) -> None:
    # Build a synthetic 8 kHz sine WAV and confirm resampling to 16 kHz works without ffmpeg
    wav_path = tmp_path / "tone_8k.wav"
    sr = 8000
    n = 800
    samples = [int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(n)]
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *samples))

    with patch("run_benchmarks.subprocess.run", side_effect=FileNotFoundError("ffmpeg")):
        arr, out_sr = load_audio_array(wav_path, target_sr=16000)
        assert out_sr == 16000
        assert arr.dtype == np.float32
        assert abs(len(arr) - 1600) <= 2

        encoded = _encode_pcm16_wav_bytes(arr, out_sr)
        assert encoded[:4] == b"RIFF"

    # Also verify real FLAC decoding if soundfile is installed and a benchmark sample exists
    flac_dir = Path(__file__).resolve().parent.parent / "data/benchmarks/tier2/librispeech_clean/media"
    flacs = sorted(flac_dir.glob("*.flac"))
    if flacs:
        try:
            import soundfile  # noqa: F401
        except ImportError:
            pytest.skip("soundfile not installed in local venv")
        with patch("run_benchmarks.subprocess.run", side_effect=FileNotFoundError("ffmpeg")):
            arr, out_sr = load_audio_array(flacs[0], target_sr=16000)
            wav_bytes = load_wav_bytes(flacs[0])
        assert out_sr == 16000
        assert len(arr) > 1000
        assert wav_bytes[:4] == b"RIFF"


def test_count_unresolved_errors_and_summary(tmp_path: Path) -> None:
    jsonl = tmp_path / "librispeech_clean.jsonl"
    rows = [
        {"id": "ls_0", "error": "FileNotFoundError: ffmpeg"},
        {"id": "ls_1", "error": "FileNotFoundError: ffmpeg"},
        {"id": "ls_1", "score": 0.9, "correct": True},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    done = {"ls_1": {"id": "ls_1", "score": 0.9, "completion_tokens": 10, "prompt_tokens": 50, "latency_sec": 0.2}}
    unresolved = count_unresolved_errors(jsonl, done)
    assert unresolved == 1

    summary = summarize_records("librispeech_clean", "1-wer", list(done.values()), errors=unresolved)
    assert summary["n"] == 1
    assert summary["errors"] == 1
    assert summary["score"] == 0.9

    empty_summary = summarize_records("librispeech_clean", "1-wer", [], errors=200)
    assert empty_summary["n"] == 0
    assert empty_summary["errors"] == 200
    assert empty_summary["score"] == 0.0
