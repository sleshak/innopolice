import psycopg2
import os
import glob
from datetime import datetime, timedelta
import random

conn = psycopg2.connect(
    host="localhost",
    database="weapon_detection",
    user="postgres",
    password=""
)
cursor = conn.cursor()

dataset_path = r"C:\Users\kames\OneDrive\Рабочий стол\Иннополис\1ППА\Dataset"
images_path = os.path.join(dataset_path, "images")
labels_path = os.path.join(dataset_path, "labels")

if not os.path.exists(images_path):
    print(f"❌ Папка не найдена: {images_path}")
    exit()

if not os.path.exists(labels_path):
    print(f"❌ Папка не найдена: {labels_path}")
    exit()

cameras = [
    ("Camera_01_Entrance", "indoor"),
    ("Camera_02_Lobby", "indoor"),
    ("Camera_03_Parking", "outdoor"),
    ("Camera_04_Street", "outdoor"),
]

print("Добавляем камеры...")
for cam_name, location in cameras:
    cursor.execute(
        "INSERT INTO cameras (camera_name, location_type) VALUES (%s, %s)",
        (cam_name, location)
    )

conn.commit()

cursor.execute("SELECT camera_id FROM cameras")
camera_ids = [row[0] for row in cursor.fetchall()]

image_files = glob.glob(os.path.join(images_path, "*.jpg"))
image_files += glob.glob(os.path.join(images_path, "*.png"))

print(f"Найдено изображений: {len(image_files)}")

processed_count = 0
skipped_count = 0

for idx, img_path in enumerate(image_files):
    img_filename = os.path.basename(img_path)
    label_filename = os.path.splitext(img_filename)[0] + ".txt"
    label_path = os.path.join(labels_path, label_filename)
    
    camera_id = random.choice(camera_ids)
    
    frame_width = 1920
    frame_height = 1080
    
    timestamp = datetime(2026, 8, 1) + timedelta(
        days=random.randint(0, 30),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59)
    )
    
    lighting = random.choice(['good', 'poor', 'night'])
    weather = random.choice(['clear', 'rain', 'fog'])
    quality = random.choice(['high', 'medium', 'low'])
    
    cursor.execute("""
        INSERT INTO frames 
        (camera_id, frame_width, frame_height, timestamp, 
         lighting_condition, weather_condition, resolution_quality)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING frame_id
    """, (camera_id, frame_width, frame_height, timestamp, lighting, weather, quality))
    
    frame_id = cursor.fetchone()[0]
    
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                try:
                    class_id = int(parts[0])
                    center_x = float(parts[1])
                    center_y = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    x_min = int((center_x - width/2) * frame_width)
                    y_min = int((center_y - height/2) * frame_height)
                    x_max = int((center_x + width/2) * frame_width)
                    y_max = int((center_y + height/2) * frame_height)
                    
                    object_classes = {
                        0: 'person',
                        1: 'weapon',
                        2: 'pistol',
                        3: 'knife',
                        4: 'rifle'
                    }
                    object_class = object_classes.get(class_id, 'unknown')
                    
                    confidence = round(random.uniform(0.5, 0.95), 2)
                    
                    cursor.execute("""
                        INSERT INTO detections 
                        (frame_id, camera_id, object_class, confidence_score,
                         bbox_x_min, bbox_y_min, bbox_x_max, bbox_y_max, timestamp)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """, (
                        frame_id, camera_id, object_class, confidence,
                        x_min, y_min, x_max, y_max, timestamp
                    ))
                    
                    processed_count += 1
                except Exception as e:
                    print(f"⚠️ Ошибка в строке {line}: {e}")
                    skipped_count += 1
    else:
        skipped_count += 1
    
    if (idx + 1) % 50 == 0:
        print(f"Обработано: {idx + 1}/{len(image_files)}")

conn.commit()

print(f"\n✅ Готово!")
print(f"Обработано детекций: {processed_count}")
print(f"Пропущено: {skipped_count}")

cursor.execute("SELECT COUNT(*) FROM detections")
print(f"Всего детекций в БД: {cursor.fetchone()[0]}")

cursor.execute("SELECT COUNT(*) FROM frames")
print(f"Всего кадров в БД: {cursor.fetchone()[0]}")

cursor.close()
conn.close()