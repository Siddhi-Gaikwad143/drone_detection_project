import matplotlib
matplotlib.use('Agg')  # Fix TclError — must be before pyplot import

import numpy as np, os
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

DATA   = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\data'
MODELS = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\models'
LABELS = ['Cloudy', 'Sunny', 'Low-light']

X_te = np.load(os.path.join(DATA, 'X_test.npy'))
y_te = np.load(os.path.join(DATA, 'y_test.npy'))

# ── Diagnostic: check data before predicting ──────────────────────────────────
print(f'X_test shape : {X_te.shape}')
print(f'y_test shape : {y_te.shape}')
print(f'y_test distribution: {np.bincount(y_te.astype(int))}')

model = load_model(os.path.join(MODELS, 'cnn_best.h5'))

raw_preds = model.predict(X_te, verbose=0)
y_pred    = raw_preds.argmax(axis=1)

# ── Diagnostic: check predictions ────────────────────────────────────────────
print(f'\nRaw prediction sample (first 5):\n{raw_preds[:5]}')
print(f'Predicted distribution: {np.bincount(y_pred)}')

# ── Classification report ─────────────────────────────────────────────────────
print('\n===== CNN Results =====')
print(classification_report(y_te, y_pred, target_names=LABELS, zero_division=0))

# ── Confusion matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_te, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=LABELS, yticklabels=LABELS)
plt.title('CNN Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()

cm_path = os.path.join(MODELS, 'confusion_matrix.png')
plt.savefig(cm_path)
plt.close()  # Use close() instead of show() — works without a display
print(f'Confusion matrix saved to {cm_path}')