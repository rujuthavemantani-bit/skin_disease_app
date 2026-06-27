import pandas as pd
import shutil, os

df = pd.read_csv("HAM10000_metadata.csv")

for _, row in df.iterrows():
    label    = row['dx']
    img_name = row['image_id'] + ".jpg"

    for part in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
        src = os.path.join(part, img_name)
        if os.path.exists(src):
            dst = os.path.join("dataset", label)
            os.makedirs(dst, exist_ok=True)
            shutil.copy(src, dst)
            break

print("✅ Dataset sorted into dataset/ folder!")