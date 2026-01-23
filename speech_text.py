import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import whisper
import pyttsx3
import ollama

from commands import open_chrome

# ✅ Load whisper model once
model = whisper.load_model("base")  # use "tiny" for faster speed

# ✅ TTS engine
tts_engine = pyttsx3.init()


def record_audio(filename="input.wav", duration=4, fs=16000):
    print("[INFO] Recording audio...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()

    audio = np.squeeze(audio)
    wav.write(filename, fs, audio)

    print(f"[INFO] Audio saved -> {filename}")
    return filename


def speech_to_text(filename="input.wav"):
    print("[INFO] Whisper converting speech -> text...")
    result = model.transcribe(filename, language="en")  # ✅ force english
    return result["text"].strip()


def speak(text):
    print("[TTS] Speaking:", text)
    tts_engine.say(text)
    tts_engine.runAndWait()


def handle_commands(user_text: str):
    """
    Executes local commands.
    Returns: (executed: bool, reply: str|None)
    """
    text = user_text.lower().strip()

    if "open chrome" in text or "open google chrome" in text:
        success = open_chrome()
        if success:
            return True, "Opening Chrome now."
        else:
            return True, "Sorry, I could not find Chrome on this system."

    return False, None


def get_response(user_text: str):
    user_text = user_text.strip()

    if user_text.lower() in ["exit", "stop", "quit", "bye"]:
        return "Okay Bhargav. Stopping voice assistant."

    system_prompt = (
        "You are a voice assistant. "
        "Reply in 1 short sentence. "
        "Be friendly, simple and clear."
    )

    response = ollama.chat(
        model="llama3:instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}
        ]
    )

    return response["message"]["content"]


def run_stt_assistant(duration=4):
    """
    STT -> (Command Execution OR Llama3 Response) -> TTS
    """
    audio_file = record_audio(duration=duration)
    user_text = speech_to_text(audio_file)

    print("[USER]:", user_text)

    # ✅ Command mode first
    executed, cmd_reply = handle_commands(user_text)
    if executed:
        print("[ASSISTANT]:", cmd_reply)
        speak(cmd_reply)
        return user_text, cmd_reply

    # ✅ Otherwise LLM response
    reply = get_response(user_text)
    print("[ASSISTANT]:", reply)
    speak(reply)

    return user_text, reply


if __name__ == "__main__":
    run_stt_assistant(duration=4)
