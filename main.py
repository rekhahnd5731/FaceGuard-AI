"""
FaceGuard - AI Face Authentication System for Windows 11
=========================================================
Run this file to start the application:
    python main.py

Requirements:
    pip install -r requirements.txt
    (No Visual C++ / dlib / CMake needed!)
"""

import sys
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def check_python():
    if sys.version_info < (3, 8):
        print("[ERROR] Python 3.8+ required.")
        sys.exit(1)


def check_deps():
    missing = []
    for module, pkg in [
        ("cv2",          "opencv-contrib-python"),
        ("numpy",        "numpy"),
        ("PIL",          "Pillow"),
        ("customtkinter","customtkinter"),
    ]:
        try:
            __import__(module)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("[ERROR] Missing packages. Run:")
        print(f"    pip install {' '.join(missing)}")
        sys.exit(1)

    # Check opencv-contrib (needed for LBPH face recognizer)
    import cv2
    if not hasattr(cv2, 'face'):
        print("[ERROR] opencv-contrib-python required (not plain opencv-python).")
        print("    pip install opencv-contrib-python")
        sys.exit(1)


if __name__ == "__main__":
    check_python()
    check_deps()

    from app.gui import FaceGuardApp
    app = FaceGuardApp()
    app.run()
