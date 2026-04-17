import pickle
import cv2
import numpy as np

data = {
    0: 'Angry',
    1: 'Disgusted',
    2: 'Fearful',
    3: 'Happy',
    4: 'Neutral',
    5: 'Sad',
    6: 'Surprised'
}

with open('mod.pkl', 'rb') as file:
    model = pickle.load(file)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

if face_cascade.empty():
    print("Face cascade not loaded")
    exit()

cam = cv2.VideoCapture(0)

IMG_SIZE = 96

while True:
    ret, frame = cam.read()
    if not ret:
        break

    display_frame = frame.copy()

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        roi = frame[y:y + h, x:x + w]  # already BGR (3 channels)
        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        roi = roi / 255.0
        roi = np.reshape(roi, (1, IMG_SIZE, IMG_SIZE, 3))

        pred = np.argmax(model.predict(roi, verbose=0))
        text = data[pred]

        color = (0, 0, 255) if pred == 1 else (0, 255, 0)

        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)

        cv2.putText(display_frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("emotion Classification", display_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()