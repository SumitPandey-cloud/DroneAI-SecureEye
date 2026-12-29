import os

from roboflow import Roboflow

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("lovepreet-singh-v1zqw").project("license-plate-zhyqm")
version = project.version(2)
dataset = version.download("yolov8")

print("[✓] Download complete!")
print(f"[✓] Dataset saved at: {dataset.location}")