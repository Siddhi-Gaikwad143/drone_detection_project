import cv2, numpy as np, os
from tensorflow.keras.models import load_model
from collections import deque

MODELS = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\models'

model      = load_model(os.path.join(MODELS, 'cnn_best.h5'))
LABELS     = ['Cloudy', 'Sunny', 'Low-light']
COLORS_BGR = [(50, 200, 100), (50, 180, 255), (200, 80, 80)]
smooth_buf = deque(maxlen=7)

# Change 0 to video file path to test on a video
# Example: cv2.VideoCapture(r'D:\test_video.mp4')
cap = cv2.VideoCapture(0)

print('Press Q to quit')
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    inp   = cv2.resize(frame, (128, 128)) / 255.0
    inp   = np.expand_dims(inp, axis=0)
    probs = model.predict(inp, verbose=0)[0]

    smooth_buf.append(probs)
    avg   = np.mean(smooth_buf, axis=0)
    cls   = int(avg.argmax())
    conf  = avg[cls] * 100
    color = COLORS_BGR[cls]

    cv2.rectangle(frame, (8, 8), (320, 52), (0, 0, 0), -1)
    cv2.putText(frame, f'{LABELS[cls]}  {conf:.1f}%',
                (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2)

    cv2.imshow('Drone Environment Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()