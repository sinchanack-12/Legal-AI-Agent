"""
Voice input helper.

Converts recorded audio (bytes, e.g. from the browser mic via
audio_recorder_streamlit) into text using SpeechRecognition.

Uses Google's free Web Speech API by default (no key needed, fine for demos).
For production, swap `recognize_google` for `recognize_whisper` (local, offline,
better with legal terminology) or a paid engine — see the commented option below.
"""
import io
import speech_recognition as sr
from pydub import AudioSegment


def transcribe_audio_bytes(audio_bytes: bytes, source_format: str = "wav") -> str:
    """
    audio_bytes: raw bytes from the recorder widget
    source_format: format the recorder gives you (wav/mp3/webm) — audio_recorder_streamlit gives wav
    Returns transcribed text, or "" on failure.
    """
    try:
        # Normalize to a clean WAV the recognizer can read
        audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format=source_format)
        wav_io = io.BytesIO()
        audio_segment.export(wav_io, format="wav")
        wav_io.seek(0)

        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_io) as source:
            audio_data = recognizer.record(source)

        text = recognizer.recognize_google(audio_data)

        # --- Production alternative (offline, better legal-vocabulary accuracy) ---
        # import whisper
        # model = whisper.load_model("base.en")
        # audio_segment.export("temp.wav", format="wav")
        # result = model.transcribe("temp.wav")
        # text = result["text"]

        return text.strip()
    except sr.UnknownValueError:
        return ""
    except Exception as e:
        return f"__ERROR__: {e}"
