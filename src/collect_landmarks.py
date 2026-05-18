from pathlib import Path
import csv

import cv2
import mediapipe as mp


DATA_PATH = Path("data/hand_landmarks.csv")
KEY_TO_LABEL = {
    ord("u"): "up",
    ord("d"): "down",
    ord("r"): "right",
    ord("l"): "left",
}


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    header = []
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.append("label")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera could not be opened.")

    print("Collect hand gesture samples:")
    print("  u: up")
    print("  d: down")
    print("  r: right")
    print("  l: left")
    print("  q: quit")

    with DATA_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(header)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        image,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                    )

            cv2.imshow("Hand Landmark Collection", image)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key in KEY_TO_LABEL:
                if not results.multi_hand_landmarks:
                    print("No hand detected. Sample was not saved.")
                    continue

                hand_landmarks = results.multi_hand_landmarks[0]
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])

                label = KEY_TO_LABEL[key]
                csv_writer.writerow([*landmarks, label])
                print(f"Saved sample: {label}")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"Dataset saved to {DATA_PATH}")


if __name__ == "__main__":
    main()
