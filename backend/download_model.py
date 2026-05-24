import os
from ultralytics import YOLO

# Remove any partial/corrupt download
if os.path.exists('yolo11m.pt'):
    size = os.path.getsize('yolo11m.pt')
    print(f'Existing file: {size/1024/1024:.1f} MB')
    if size < 38_000_000:
        print('Partial download — removing and re-downloading...')
        os.remove('yolo11m.pt')
    else:
        print('File already complete, loading...')

print('Downloading yolo11m.pt...')
model = YOLO('yolo11m.pt')
size_mb = os.path.getsize('yolo11m.pt') / 1024 / 1024
print(f'Download complete: {size_mb:.1f} MB')
print(f'Classes: {len(model.names)}')
print('yolo11m ready!')
