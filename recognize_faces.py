import cv2
import numpy as np
import face_recognition
import time

from db_utils import load_faces
from speech_text import speak, listen_once
from commands import handle_simple_command


def main():

    known_face_names, known_face_encodings = load_faces()

    if not known_face_encodings:
        print("[ERROR] No encodings found. Run collect_faces.py first.")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Camera not accessible")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    process_this_frame = True
    last_seen_name = None  # 🔥 prevents greeting spam

    print("[INFO] Face Recognition Started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for speed
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        if process_this_frame:
            face_locations = face_recognition.face_locations(rgb_small)
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            face_names = []

            for face_encoding in face_encodings:
                distances = face_recognition.face_distance(
                    known_face_encodings, face_encoding
                )

                if len(distances) == 0:
                    face_names.append("Unknown")
                    continue

                best_match = np.argmin(distances)

                if distances[best_match] < 0.5:
                    face_names.append(known_face_names[best_match])
                else:
                    face_names.append("Unknown")

        process_this_frame = not process_this_frame

        # Draw green boxes
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 2
            right *= 2
            bottom *= 2
            left *= 2

            cv2.rectangle(frame, (left, top), (right, bottom),
                          (0, 255, 0), 2)

            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0), 2)

        recognized = [n for n in face_names if n != "Unknown"]

        if recognized:
            name = recognized[0]

            # 🔥 Only greet once per appearance
            if last_seen_name != name:
                speak(f"Hi {name}")
                last_seen_name = name

            # Listen for command
            user_text = listen_once(duration=3)

            if user_text:
                handle_simple_command(user_text)

            time.sleep(1)

        else:
            # Reset if face leaves frame
            last_seen_name = None

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
