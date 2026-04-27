import sys
from tkinter import Tk, simpledialog

def get_name():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    name = simpledialog.askstring("Person Name", "Enter person name (no spaces):")
    root.destroy()
    if not name:
        print("[ERROR] No name entered.")
        sys.exit()
    return name.strip().replace(" ", "_")

def main():
    print("=" * 50)
    print("   FACE DATASET COLLECTOR — RTX 3050 GPU")
    print("   InsightFace Buffalo_L | Drone Ready")
    print("=" * 50)
    print("\n[1] Local Images  (pick from PC)")
    print("[2] Camera Capture (webcam)")
    print("[3] Both")
    print("[0] Exit\n")

    choice = input("Select: ").strip()
    if choice == "0":
        sys.exit()

    name = get_name()
    print(f"\n[INFO] Person: {name}\n")

    raw_paths = []

    if choice in ["1","3"]:
        from local_collect import run_local
        raw_paths.extend(run_local(name))

    if choice in ["2","3"]:
        from camera_collect import run_camera
        raw_paths.extend(run_camera(name))

    if not raw_paths:
        print("[ERROR] No images collected.")
        sys.exit()

    from dataset_builder import build_dataset
    build_dataset(name, raw_paths)

if __name__ == "__main__":
    main()