import os
from ultralytics import YOLO

# Remove any partial/corrupt download
if os.path.exists('yolov8m.pt'):
    size = os.path.getsize('yolov8m.pt')
    print(f'Existing file: {size/1024/1024:.1f} MB')
    if size < 49_000_000:
        print('Partial download — removing and re-downloading...')
        os.remove('yolov8m.pt')
    else:
        print('File already complete, loading...')

print('Downloading yolov8m.pt...')
model = YOLO('yolov8m.pt')
size_mb = os.path.getsize('yolov8m.pt') / 1024 / 1024
print(f'Download complete: {size_mb:.1f} MB')
print(f'Classes: {len(model.names)}')
print('yolov8m ready!')
