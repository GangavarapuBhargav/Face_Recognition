import cv2
import numpy as np
import face_recognition
import time
import threading
from db_utils import load_faces

from speech_text import run_stt_assistant, speak


def load_data():
    return load_faces()


assistant_running = False


def start_voice_assistant():
    global assistant_running
    assistant_running = True
    try:
        speak("You can speak now.")
        run_stt_assistant(duration=4)
    finally:
        assistant_running = False


def main():
    global assistant_running

    known_face_names, known_face_encodings = load_data()

    if not known_face_encodings:
        print("[ERROR] No encodings found! Run face collection first.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Camera not accessible")
        return

    # Performance tuning
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    process_this_frame = True
    face_locations = []
    face_names = []

    print("[INFO] Face recognition started. Press 'q' to quit.")

    last_trigger_time = 0
    trigger_cooldown = 8  # seconds
    greeted_users = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        if process_this_frame:
            face_locations = face_recognition.face_locations(rgb_small)
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            face_names = []
            for face_encoding in face_encodings:
                distances = face_recognition.face_distance(known_face_encodings, face_encoding)

                if len(distances) == 0:
                    face_names.append("Unknown")
                    continue

                best_match = np.argmin(distances)

                if distances[best_match] < 0.5:
                    face_names.append(known_face_names[best_match])
                else:
                    face_names.append("Unknown")

        process_this_frame = not process_this_frame

        # Draw results
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 2
            right *= 2
            bottom *= 2
            left *= 2

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        current_time = time.time()
        recognized = [n for n in face_names if n != "Unknown"]

        # ✅ Trigger assistant only for recognized users
        if recognized:
            name = recognized[0]

            if name not in greeted_users:
                greeted_users.add(name)
                speak(f"Hello {name}. Face recognized.")

            if (not assistant_running) and (current_time - last_trigger_time > trigger_cooldown):
                last_trigger_time = current_time

                t = threading.Thread(target=start_voice_assistant)
                t.daemon = True
                t.start()

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
