# Dataset

Place the collected landmark dataset here:

```text
data/hand_landmarks.csv
```

The dataset can be generated with:

```bash
python src/collect_landmarks.py
```

Each row contains 21 MediaPipe hand landmarks with `x`, `y`, `z` coordinates, followed by a gesture label.

---

# Veri Seti

Toplanan landmark veri seti buraya eklenmelidir:

```text
data/hand_landmarks.csv
```

Veri setini oluşturmak için:

```bash
python src/collect_landmarks.py
```

Her satırda 21 MediaPipe el landmark noktası için `x`, `y`, `z` koordinatları ve en sonda hareket etiketi bulunur.
