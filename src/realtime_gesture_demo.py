from pathlib import Path
import json

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf


MODEL_PATH = Path("models/gesture_mlp_model.h5")
LABEL_MAP_PATH = Path("models/label_map.json")


def load_label_map() -> dict[int, str]:
    if LABEL_MAP_PATH.exists():
        raw_map = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
        return {int(key): value for key, value in raw_map.items()}

    return {0: "down", 1: "left", 2: "right", 3: "up"}


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} was not found. Run src/train_model.py first."
        )

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    model = tf.keras.models.load_model(MODEL_PATH)
    class_map = load_label_map()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera could not be opened.")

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
                mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])

                features = np.array(landmarks).reshape(1, -1)
                predictions = model.predict(features, verbose=0)
                predicted_class = int(np.argmax(predictions, axis=1)[0])
                confidence = float(np.max(predictions))
                label = class_map.get(predicted_class, "unknown")

                cv2.putText(
                    image,
                    f"{label} ({confidence:.2f})",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

        cv2.imshow("Real-Time Hand Gesture Recognition", image)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
