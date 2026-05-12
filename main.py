import sys
import threading
from dotenv import load_dotenv
from PyQt6.QtWidgets import QApplication

from retriever import ContextRetriever
from llm import Coach
from overlay import Overlay, hide_from_screen_capture

load_dotenv()


class AppState:
    is_listening = False

def toggle_listen(overlay: Overlay):
    AppState.is_listening = not AppState.is_listening
    if AppState.is_listening:
        overlay.signals.status.emit("● listening")
    else:
        overlay.signals.status.emit("⏸ paused")

def handle_question(text: str, coach: Coach, overlay: Overlay):
    """Shared handler for both audio-transcribed and typed questions."""
    if not text or len(text) < 4:
        overlay.signals.status.emit("● listening")
        return
    
    print(f"\n--- Question Detected ---\nQ: {text}")
    overlay.signals.status.emit("● thinking")
    
    # Add a separator before new questions if there is already history
    separator = "\n\n---\n\n"
    overlay.signals.append.emit(f"{separator}Q: {text}\n\n")
    
    for delta in coach.respond(text):
        print(delta, end="", flush=True)
        overlay.signals.append.emit(delta)
    
    print("\n-------------------------\n")
    overlay.signals.status.emit("● listening")


def audio_worker(overlay: Overlay, coach: Coach):
    """Audio capture loop. Only runs if BlackHole + my_voice.wav are available."""
    try:
        from audio_capture import AudioCapture
        from speaker_filter import SpeakerFilter
        from transcriber import Transcriber
    except Exception as e:
        overlay.signals.status.emit(f"● audio disabled: {e}")
        return

    try:
        capture = AudioCapture(device_name="BlackHole")
    except RuntimeError as e:
        overlay.signals.status.emit("● no loopback device — type below")
        return

    try:
        spk_filter = SpeakerFilter("my_voice.wav")
    except Exception as e:
        overlay.signals.status.emit("● no voice sample — type below")
        return

    transcriber = Transcriber(model_size="small.en")
    speculative_text = None

    for event in capture.stream():
        if not AppState.is_listening:
            continue
            
        kind = event["type"]

        if kind == "cancel":
            speculative_text = None
            overlay.signals.status.emit("● listening")
            continue

        audio = event["audio"]

        if not spk_filter.is_other_speaker(audio):
            overlay.signals.status.emit("● (you)")
            continue

        if kind == "speculative":
            overlay.signals.status.emit("● transcribing")
            speculative_text = transcriber.transcribe(audio)
            if speculative_text:
                overlay.signals.speculative.emit(speculative_text)
                print(f"[Speculative] {speculative_text}")
            continue

        # kind == "final"
        text = speculative_text or transcriber.transcribe(audio)
        speculative_text = None
        overlay.signals.speculative.emit("")  # Clear speculative text
        
        if text and len(text) >= 4:
            print(f"[Final] {text}")
            
        handle_question(text, coach, overlay)


def chat_worker(text: str, coach: Coach, overlay: Overlay):
    """Handle a typed question in a background thread."""
    handle_question(text, coach, overlay)


def main():
    app = QApplication(sys.argv)

    overlay = Overlay()
    overlay.show()
    hide_from_screen_capture(overlay)

    # Init retriever + coach (needs OPENAI_API_KEY)
    try:
        retriever = ContextRetriever()
        coach = Coach(retriever, model="gpt-5.4-nano")
    except Exception as e:
        overlay.signals.status.emit(f"● init error: {e}")
        sys.exit(app.exec())

    # Wire up listen toggle
    overlay.signals.toggle_listen.connect(lambda: toggle_listen(overlay))

    # Wire up chat input
    overlay.signals.chat_submitted.connect(
        lambda text: threading.Thread(
            target=chat_worker, args=(text, coach, overlay), daemon=True
        ).start()
    )

    # Start audio in background (gracefully degrades)
    threading.Thread(target=audio_worker, args=(overlay, coach), daemon=True).start()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
