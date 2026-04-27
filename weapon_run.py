# weapon_run.py

import sys

def main():
    while True:
        print("\n" + "="*50)
        print("   WEAPON DETECTION SYSTEM")
        print("   RTX 3050 | YOLOv8 | Drone Ready")
        print("="*50)
        print("  SETUP")
        print("  [1] Prepare Dataset (extract ZIP + augment)")
        print("  [2] Merge New Datasets")
        print("  [3] Train Model")
        print("")
        print("  DETECTION")
        print("  [4] Live Camera Detection")
        print("  [5] Detect From Image")
        print("")
        print("  [0] Exit")
        print("="*50)

        choice = input("Select: ").strip()

        if choice == "1":
            from weapon_prepare import run_prepare
            run_prepare()

        elif choice == "2":
            from weapon_merge import run_merge
            run_merge()

        elif choice == "3":
            from weapon_train import run_training
            run_training()

        elif choice == "4":
            from weapon_detect import live_weapon_detect
            live_weapon_detect()

        elif choice == "5":
            from weapon_detect import image_weapon_detect
            image_weapon_detect()

        elif choice == "0":
            print("Goodbye.")
            break

        else:
            print("[ERROR] Invalid option.")

if __name__ == "__main__":
    main()