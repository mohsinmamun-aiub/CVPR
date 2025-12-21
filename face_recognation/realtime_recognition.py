import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import os

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load trained CNN model
model = load_model(os.path.join(script_dir, "face_recognition_cnn.h5"))

# Load label map
with open(os.path.join(script_dir, "labels.pkl"), "rb") as f:
    labels = pickle.load(f)
labels = {v: k for k, v in labels.items()}

# Haar cascade (preprocessing only)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open webcam
cap = cv2.VideoCapture(0)

CONFIDENCE_THRESHOLD = 0.85  # 🔥 95%

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces[:1]:  # use first face only
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (128, 128))
        face = face / 255.0
        face = face.reshape(1, 128, 128, 1)

        prediction = model.predict(face, verbose=0)
        confidence = np.max(prediction)

        if confidence < CONFIDENCE_THRESHOLD:
            label_text = "Unidentified"
            color = (0, 0, 255)  # red
        else:
            label = labels[np.argmax(prediction)]
            label_text = f"{label} ({confidence*100:.1f}%)"
            color = (0, 255, 0)  # green

        # Display result
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            label_text,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    cv2.imshow("Face Recognition (CNN)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
