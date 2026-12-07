#!/usr/bin/env python3
import importlib.util
import math
import tempfile
import unittest
import wave
from unittest.mock import patch
from array import array
from pathlib import Path


MODULE = Path(__file__).with_name("voiceprint_demo.py")
SPEC = importlib.util.spec_from_file_location("voiceprint_demo", MODULE)
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


class VoiceprintDemoTests(unittest.TestCase):
    def test_cli_rejects_non_finite_threshold(self):
        with patch("sys.argv", [str(MODULE), "identify", "--wav", "missing.wav",
                                "--model", "missing.onnx", "--threshold", "nan"]):
            self.assertEqual(demo.main(), 2)

    def test_cosine_and_invalid_dimensions(self):
        self.assertAlmostEqual(demo.cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(demo.cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(demo.cosine([1], [1, 2]), 0.0)
        self.assertEqual(demo.cosine([0, 0], [1, 0]), 0.0)

    def test_read_samples_accepts_expected_pcm_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "speech.wav"
            pcm = array("h", [1200, -1200] * (demo.SAMPLE_RATE * 2))
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(demo.SAMPLE_RATE)
                wav.writeframes(pcm.tobytes())
            result = demo.read_samples(path)
            self.assertEqual(len(result), len(pcm))
            self.assertGreater(math.sqrt(sum(x * x for x in result) / len(result)), 80)

    def test_read_samples_rejects_wrong_sample_rate_and_short_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(48_000)
                wav.writeframes(b"\x01\x00" * 48_000)
            with self.assertRaises(demo.DemoError):
                demo.read_samples(path)

            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(demo.SAMPLE_RATE)
                wav.writeframes(b"\x01\x00" * demo.SAMPLE_RATE)
            with self.assertRaises(demo.DemoError):
                demo.read_samples(path)

    def test_speaker_name_is_confined_to_safe_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(demo.speaker_file(root, "小瑞_01"), root / "小瑞_01.json")
            with self.assertRaises(demo.DemoError):
                demo.speaker_file(root, "../other")


if __name__ == "__main__":
    unittest.main()
