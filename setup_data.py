import cv2, os, shutil, numpy as np, random

RAW_DIRS = [r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\data\raw\drone-yolo-detection\Database1']
OUT_BASE = r'D:\Third Year-Sem 2\Machine Learning and Deep Learning\drone_detection_project\data\processed'
CLASSES  = ['cloudy', 'sunny', 'low_light']
random.seed(42)

for cls in CLASSES:
    path = os.path.join(OUT_BASE, cls)
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)

def classify_by_brightness(img_path):
    # skip empty files
    if os.path.getsize(img_path) == 0:
        return None
    raw = np.fromfile(img_path, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = np.mean(gray)
    std  = np.std(gray)
    if mean < 85:
        return 'low_light'
    elif mean > 130 or std < 40:
        return 'cloudy'
    else:
        return 'sunny'

buckets = {'cloudy': [], 'sunny': [], 'low_light': []}

for raw_dir in RAW_DIRS:
    files = [f for f in os.listdir(raw_dir)
             if os.path.splitext(f)[1].upper() in ('.JPG', '.JPEG', '.PNG')
             and os.path.getsize(os.path.join(raw_dir, f)) > 0]
    print(f'Scanning {len(files)} valid images from: {raw_dir}')
    for fname in files:
        src = os.path.join(raw_dir, fname)
        cls = classify_by_brightness(src)
        if cls:
            buckets[cls].append(src)

print(f'Raw counts -> cloudy:{len(buckets["cloudy"])}  sunny:{len(buckets["sunny"])}  low_light:{len(buckets["low_light"])}')

TARGET = 300
counts = {}
for cls, paths in buckets.items():
    selected = paths if len(paths) <= TARGET else random.sample(paths, TARGET)
    for src in selected:
        fname = os.path.basename(src)
        shutil.copy(src, os.path.join(OUT_BASE, cls, fname))
    counts[cls] = len(selected)

print('Done! Final image counts:')
for cls, n in counts.items():
    print(f'  {cls}: {n} images')
print(f'  TOTAL: {sum(counts.values())} images')