#!/usr/bin/env python3
"""Queued, multi-voice TTS using MediaPipe's Kokoro model.

Usage (when importing to other scripts):
    from main import speak
    speak("Your text here.")
"""

import datetime
import os
import queue
import random
import subprocess
import tempfile
import threading

import numpy as np
from mediapipe.tasks.python.audio import text_to_speech
from mediapipe.tasks.python.core import base_options

import atexit

BaseOptions = base_options.BaseOptions
Delegate = BaseOptions.Delegate

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kokoro_int8_gpu_fp16.litertlm")

# Every available voice (used by the test function).
VOICES = ["af_alloy", "af_aoede", "af_heart", "af_kore", "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_puck", "bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis"]

_STOP = object()  # sentinel to shut down worker threads


def _is_xmas(today=None):
  """True from December 1st through December 25th (inclusive)."""
  today = today or datetime.date.today()
  return today.month == 12 and today.day <= 25


def _create_tts(delegate_name):
  options = text_to_speech.TextToSpeechOptions(
      base_options=BaseOptions(
          model_asset_path=MODEL_PATH, delegate=Delegate[delegate_name]),
      default_voice_id=VOICES[0],
      speaking_rate=1.05,
      cache_directory=os.path.join(tempfile.gettempdir(), "mediapipe_tts_cache"),
  )
  return text_to_speech.TextToSpeech.create_from_options(options)


def _to_pcm16(samples):
  """float32 [-1, 1] -> raw 16-bit little-endian mono PCM bytes."""
  return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class Speaker:
  """Queue text with say(); it is synthesized and played back-to-back.

  Two worker threads form a pipeline: while one clip is playing, the next
  string is already being synthesized, so there is minimal gap between them.
  Audio is streamed to `paplay` over stdin, so no .wav file is written.
  """

  def __init__(self, voices=VOICES, delegate="GPU"):
    self.voices = list(voices)
    self._last_voice = None

    try:
      self.tts = _create_tts(delegate)
    except RuntimeError as e:
      if delegate == "CPU":
        raise
      print(f"GPU is not available ({e}), falling back to CPU.")
      delegate = "CPU"
      self.tts = _create_tts("CPU")
    self.delegate = delegate

    self._text_q = queue.Queue()   # (text, voice) -> synth thread
    self._audio_q = queue.Queue(maxsize=4)  # (pcm, rate) -> playback thread
    self._synth_t = threading.Thread(target=self._synth_loop, daemon=True)
    self._play_t = threading.Thread(target=self._play_loop, daemon=True)
    self._synth_t.start()
    self._play_t.start()

  # -- public API ---------------------------------------------------------

  def say(self, text, voice=None):
    """Queue a string to be spoken (returns immediately).

    `voice` forces a specific voice id, overriding the random/Santa logic.
    """
    self._text_q.put((text, voice))

  def wait(self):
    """Block until everything queued so far has been synthesized and played."""
    self._text_q.join()
    self._audio_q.join()

  def close(self):
    self.wait()
    self._text_q.put(_STOP)
    self._synth_t.join()
    self._audio_q.put(_STOP)
    self._play_t.join()
    self.tts.close()

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()

  # -- internals ----------------------------------------------------------

  def _pick_voice(self):
    if _is_xmas():
      return "am_santa"
    choices = [v for v in self.voices if v != self._last_voice] or self.voices
    self._last_voice = random.choice(choices)
    return self._last_voice

  def _synth_loop(self):
    while True:
      item = self._text_q.get()
      if item is _STOP:
        self._text_q.task_done()
        return
      text, voice = item
      try:
        voice = voice or self._pick_voice()
        if voice == "am_santa" and random.random() < 0.1:
          text = f"Ho | ho | ho! {text}"
        print(f"[{voice}] {text}")
        result = self.tts.synthesize(text, voice_id=voice)
        self._audio_q.put((_to_pcm16(result.samples), result.sample_rate_hz))
      except Exception as e:  # keep the queue alive on a bad string
        print(f"TTS error for {text!r}: {e}")
      finally:
        self._text_q.task_done()

  def _play_loop(self):
    while True:
      item = self._audio_q.get()
      if item is _STOP:
        self._audio_q.task_done()
        return
      pcm, rate = item
      try:
        subprocess.run(
            ["paplay", "--raw", f"--rate={rate}", "--channels=1", "--format=s16le"],
            input=pcm,
            check=True,
        )
      except Exception as e:
        print(f"Playback error: {e}")
      finally:
        self._audio_q.task_done()

_speaker = None
_speaker_lock = threading.Lock()

# Speak function used when importing text-2-speech into other scripts
def speak(text, voice=None):
  """Queue text to be spoken. Non-blocking; safe to call from anywhere."""
  global _speaker
  with _speaker_lock:
    if _speaker is None:                 # model loads on first call only
      _speaker = Speaker()
      atexit.register(_speaker.close)    # drain the queue when the program exits
  _speaker.say(text, voice)


# Below is used for testing
if __name__ == "__main__":
  print(f"Model: {os.path.basename(MODEL_PATH)} "
        f"({os.path.getsize(MODEL_PATH) / 1e6:.0f} MB)")

  with Speaker() as speaker:
    print(f"TextToSpeech is ready (delegate: {speaker.delegate}).")
    number = random.randint(1, 13)
    speaker.say(f"Uhm, hm. I thought that I might let you know... It seems as though SM{number} might be incoming!")