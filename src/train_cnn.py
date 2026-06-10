import numpy as np, os
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

DATA   = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\data'
MODELS = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\models'
os.makedirs(MODELS, exist_ok=True)

print('Loading data...')
X = np.load(os.path.join(DATA, 'X.npy'))
y = np.load(os.path.join(DATA, 'y.npy'))
print(f'Loaded {len(X)} images')
print(f'Class counts - cloudy:{np.sum(y==0)}  sunny:{np.sum(y==1)}  low_light:{np.sum(y==2)}')

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)
print(f'Train:{len(X_tr)}  Val:{len(X_val)}  Test:{len(X_te)}')

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(128,128,3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),

    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint(os.path.join(MODELS, 'cnn_best.h5'), save_best_only=True, verbose=1),
    ReduceLROnPlateau(factor=0.5, patience=3, verbose=1)
]

print('Training CNN...')
model.fit(X_tr, y_tr,
          epochs=30,
          batch_size=32,
          validation_data=(X_val, y_val),
          callbacks=callbacks)

loss, acc = model.evaluate(X_te, y_te, verbose=0)
print(f'Test Accuracy: {acc*100:.2f}%')

np.save(os.path.join(DATA, 'X_test.npy'), X_te)
np.save(os.path.join(DATA, 'y_test.npy'), y_te)
print(f'Done. Model saved to {MODELS}')