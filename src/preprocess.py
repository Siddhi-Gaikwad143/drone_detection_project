import cv2, os, numpy as np
from sklearn.model_selection import train_test_split

IMG_SIZE = (128, 128)
CLASSES  = {'cloudy': 0, 'sunny': 1, 'low_light': 2}

BASE = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\data\processed'
SAVE = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\data'

def load_images(data_dir):
    X, y = [], []
    for cls, label in CLASSES.items():
        folder = os.path.join(data_dir, cls)
        if not os.path.exists(folder):
            print(f'WARNING: folder not found: {folder}')
            continue
        files = [f for f in os.listdir(folder)
                 if f.lower().endswith(('.jpg','.png','.jpeg'))]
        print(f'  {cls}: {len(files)} images found')
        loaded = 0
        for fname in files:
            img = cv2.imread(os.path.join(folder, fname))
            if img is None: continue
            img = cv2.resize(img, IMG_SIZE) / 255.0
            X.append(img)
            y.append(label)
            loaded += 1
        print(f'  {cls}: {loaded} images loaded successfully')
    return np.array(X, dtype=np.float32), np.array(y)

if __name__ == '__main__':
    os.makedirs(SAVE, exist_ok=True)
    print(f'Loading from: {BASE}')
    X, y = load_images(BASE)
    print(f'Total loaded: {len(X)} images, shape: {X.shape}')
    np.save(os.path.join(SAVE, 'X.npy'), X)
    np.save(os.path.join(SAVE, 'y.npy'), y)
    print('Saved X.npy and y.npy successfully')