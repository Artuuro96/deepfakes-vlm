"""Genera 20 imagenes sinteticas + train/test jsonl en data/_fake (solo para smoke tests)."""
import json, random
from pathlib import Path
from PIL import Image, ImageDraw
random.seed(42)
root = Path(__file__).resolve().parent.parent
d = root / "data" / "_fake"; d.mkdir(parents=True, exist_ok=True)
rows = []
for i in range(20):
    fake = i % 2
    img = Image.new("RGB", (224, 224), tuple(random.randint(0, 80) for _ in range(3)))
    dr = ImageDraw.Draw(img)
    dr.ellipse([50, 30, 174, 194], fill=(220, 180, 150))
    dr.ellipse([80, 90, 95, 105], fill=(0, 0, 0)); dr.ellipse([130, 90, 145, 105], fill=(0, 0, 0))
    dr.arc([85, 130, 140, 170], 0, 180, fill=(120, 30, 30), width=3)
    if fake:
        dr.rectangle([60 + random.randint(0, 40), 60, 150, 80 + random.randint(0, 30)], fill=(200, 150, 190))
    p = d / f"{i:02d}.png"; img.save(p)
    rows.append({"image_path": f"data/_fake/{p.name}", "label": "fake" if fake else "real",
                 "manipulation": "Deepfakes" if fake else "original", "video_id": f"{i:03d}",
                 "question": "Is there any blending artifact on the face?",
                 "reference_explanation": "The skin texture around the face boundary looks blended and unnatural." if fake
                 else "The face looks natural with consistent skin texture and lighting."})
for name, part in (("train", rows[:10]), ("test", rows[10:])):
    (d / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in part) + "\n")
print("ok")
