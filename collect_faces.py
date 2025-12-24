import cv2
import face_recognition
import time
from db_utils import save_face


def collect_face_encodings():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Camera not accessible")
        return

    # Reduce camera resolution for smooth FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    name = input("Enter name for this person: ").strip()

    if name == "":
        print("[ERROR] Name cannot be empty")
        cap.release()
        return

    print("[INFO] Look at the camera. Capturing in 3 seconds...")

    start_time = None
    frame_skip = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame")
            break

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        frame_skip += 1

        # Skip heavy processing on some frames
        if frame_skip % 5 != 0:
            cv2.imshow("Face Capture", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        face_locations = face_recognition.face_locations(rgb_small)

        if len(face_locations) == 1:
            if start_time is None:
                start_time = time.time()

            elapsed = int(time.time() - start_time)
            remaining = max(0, 3 - elapsed)

            cv2.putText(
                frame,
                f"Hold still... {remaining}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            if elapsed >= 3:
                face_encoding = face_recognition.face_encodings(
                    rgb_small, face_locations
                )[0]

                # 🔥 SAVE FACE TO DATABASE
                save_face(name, face_encoding)

                print(f"[INFO] Face captured and saved for '{name}'")
                break

        else:
            start_time = None
            cv2.putText(
                frame,
                "Ensure ONE face in frame",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("Face Capture", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    collect_face_encodings()