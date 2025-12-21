import cv2
import numpy as np
from keras.models import load_model


model = load_model("mnist_digit_model.h5")

cap = cv2.VideoCapture(0)

print("Write digit with BLACK pen on WHITE paper")
print("Press 'c' to capture | Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    
    x1, y1, x2, y2 = 100, 100, 300, 300
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    cv2.putText(frame, "Put digit inside box & press 'c'",
                (10,30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255,0,0), 2)

    cv2.imshow("Digit Recognition", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
     roi = frame[y1:y2, x1:x2]

     gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
     gray = cv2.GaussianBlur(gray, (7,7), 0)

     _, thresh = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
     )

    # Remove noise
     kernel = np.ones((3,3), np.uint8)
     thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

     thresh = cv2.resize(thresh, (28,28))
     thresh = thresh.astype("float32") / 255.0
     thresh = thresh.reshape(1, 784)

     pred = model.predict(thresh)
     digit = np.argmax(pred)
     confidence = pred[0][digit]

     print(f"Prediction: {digit}, Confidence: {confidence:.2f}")
     cv2.imshow("Processed Digit", thresh.reshape(28,28))


    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
