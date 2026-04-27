import os
import warnings
warnings.filterwarnings("ignore")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["ORT_TENSORRT_FP16_ENABLE"] = "1"

from insightface.app import FaceAnalysis
from config import MODEL_NAME, DET_SIZE, DET_THRESH, GPU_ID

_app = None

def get_model():
    global _app
    if _app is None:
        print("[GPU] Loading buffalo_l on RTX 3050 CUDA...")
        _app = FaceAnalysis(
            name=MODEL_NAME,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        _app.prepare(ctx_id=GPU_ID, det_size=DET_SIZE, det_thresh=DET_THRESH)
        print("[GPU] Model ready on RTX 3050.")
    return _app