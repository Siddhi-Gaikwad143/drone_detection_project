import numpy as np, os, cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.models import load_model

DATA   = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\data'
MODELS = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\models'

SEQ_LEN  = 10
IMG_SIZE = (128, 128)
CLASSES  = {'cloudy': 0, 'sunny': 1, 'low_light': 2}
PROC_DIR = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\data\processed'

def is_image(fname):
    return fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))

def load_sequences(data_dir):
    X_seq, y_seq = [], []
    for cls, label in CLASSES.items():
        folder = os.path.join(data_dir, cls)
        if not os.path.exists(folder):
            print(f'  WARNING: folder missing: {folder}')
            continue
        files = sorted([f for f in os.listdir(folder) if is_image(f)])
        print(f'  {cls}: found {len(files)} files in {folder}')
        frames = []
        for fname in files:
            full_path = os.path.join(folder, fname)
            img = cv2.imdecode(
                np.fromfile(full_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f'    SKIP (unreadable): {fname}')
                continue
            frames.append(cv2.resize(img, IMG_SIZE) / 255.0)
        count = 0
        for i in range(0, len(frames) - SEQ_LEN, 5):
            X_seq.append(frames[i:i+SEQ_LEN])
            y_seq.append(label)
            count += 1
        print(f'  {cls}: {len(frames)} frames loaded -> {count} sequences')
    return np.array(X_seq, dtype=np.float32), np.array(y_seq)

print('Loading sequences...')
X_seq, y_seq = load_sequences(PROC_DIR)
print(f'Total sequences: {len(X_seq)}')

if len(X_seq) == 0:
    print('ERROR: No sequences loaded. Check your processed folder paths.')
    exit()

X_tr, X_te, y_tr, y_te = train_test_split(
    X_seq, y_seq, test_size=0.20, random_state=42)

print('Loading CNN and building encoder...')
cnn_full = load_model(os.path.join(MODELS, 'cnn_best.h5'))

inp = Input(shape=(128, 128, 3))
x   = inp
for layer in cnn_full.layers[:-2]:
    x = layer(x)
encoder = models.Model(inputs=inp, outputs=x)
encoder.trainable = False
print(f'Encoder output shape: {encoder.output_shape}')

print('Extracting CNN features from sequences...')
N, T, H, W, C = X_tr.shape
F_tr = encoder.predict(
    X_tr.reshape(N*T, H, W, C), batch_size=64, verbose=1).reshape(N, T, -1)

N2   = len(X_te)
F_te = encoder.predict(
    X_te.reshape(N2*T, H, W, C), batch_size=64, verbose=1).reshape(N2, T, -1)

print(f'Feature shape: {F_tr.shape}')

bilstm = models.Sequential([
    layers.Bidirectional(
        layers.LSTM(64, return_sequences=True),
        input_shape=(F_tr.shape[1], F_tr.shape[2])),
    layers.Bidirectional(layers.LSTM(32)),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(3, activation='softmax')
])

bilstm.compile(optimizer='adam',
               loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])
bilstm.summary()

bilstm.fit(F_tr, y_tr,
           epochs=30,
           batch_size=32,
           validation_split=0.15,
           callbacks=[
               EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
               ModelCheckpoint(os.path.join(MODELS, 'bilstm_best.h5'),
                               save_best_only=True, verbose=1)
           ])

loss, acc = bilstm.evaluate(F_te, y_te, verbose=0)
print(f'BiLSTM Test Accuracy: {acc*100:.2f}%')
print(f'Done. Model saved to {MODELS}')