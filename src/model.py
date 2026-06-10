import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():
    model = models.Sequential()

    # -------- CNN --------
    model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)))
    model.add(layers.MaxPooling2D(2,2))

    model.add(layers.Conv2D(64, (3,3), activation='relu'))
    model.add(layers.MaxPooling2D(2,2))

    model.add(layers.Conv2D(128, (3,3), activation='relu'))
    model.add(layers.MaxPooling2D(2,2))

    # -------- Convert to Sequence --------
    model.add(layers.Reshape((-1, 128)))

    # -------- BiLSTM --------
    model.add(layers.Bidirectional(layers.LSTM(64)))

    # -------- Dense --------
    model.add(layers.Dense(64, activation='relu'))

    # Two outputs combined
    model.add(layers.Dense(6, activation='softmax'))  
    # Example:
    # [Drone, NoDrone, Urban, Forest, Desert, Water]

    # -------- Compile --------
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model