import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import whisper
import pyttsx3

# Load tiny model (important for Pi later)
model = whisper.load_model("tiny")

tts_engine = pyttsx3.init()

def record_audio(filename="input.wav", duration=3, fs=16000):
    print("[VOICE] Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()

    audio = np.squeeze(audio)
    wav.write(filename, fs, audio)
    return filename

def speech_to_text(filename="input.wav"):
    print("[VOICE] Transcribing...")
    result = model.transcribe(filename, language="en")
    text = result["text"].strip()
    print("[VOICE] Heard:", text)
    return text

def speak(text):
    print("[TTS]:", text)
    tts_engine.say(text)
    tts_engine.runAndWait()

def listen_once(duration=3):
    file = record_audio(duration=duration)
    text = speech_to_text(file)
    return text
