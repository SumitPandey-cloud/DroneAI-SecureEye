# run.py — FaceSystem Complete | RTX 3050 | Buffalo_L | Drone Ready

import sys
import os
import pickle
import cv2
import numpy as np
import time
import threading
import queue
import random
import shutil
from pathlib import Path
from tkinter import Tk, simpledialog, messagebox, filedialog
from PIL import Image, ImageEnhance

# ════════════════════════════════════════════════════════════
#  FORCE GPU
# ════════════════════════════════════════════════════════════
os.environ["CUDA_VISIBLE_DEVICES"]      = "0"
os.environ["ORT_TENSORRT_FP16_ENABLE"] = "1"

# ════════════════════════════════════════════════════════════
#  PATHS & CONFIG
# ════════════════════════════════════════════════════════════
BASE        = Path("C:/Users/rajku/Desktop/FaceSystem")
DATASET_DIR = BASE / "dataset"
DB_PATH     = BASE / "face_db.pkl"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

MIN_LOCAL_IMGS = 5
CAPTURE_COUNT  = 10
IMG_SIZE       = (224, 224)
DET_SIZE       = (640, 640)
DET_THRESH     = 0.30
JPEG_QUALITY   = 95
SIM_THRESH     = 0.35
FONT           = cv2.FONT_HERSHEY_SIMPLEX

# ════════════════════════════════════════════════════════════
#  GPU MODEL
# ════════════════════════════════════════════════════════════
_model = None

def get_model():
    global _model
    if _model is None:
        from insightface.app import FaceAnalysis
        print("\n[GPU] Loading InsightFace Buffalo_L on RTX 3050...")
        _model = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider","CPUExecutionProvider"]
        )
        _model.prepare(ctx_id=0, det_size=DET_SIZE, det_thresh=DET_THRESH)
        print("[GPU] Model ready on RTX 3050.\n")
    return _model

# ════════════════════════════════════════════════════════════
#  CLAHE
# ════════════════════════════════════════════════════════════
_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))

def preprocess(frame):
    lab     = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l,a,b   = cv2.split(lab)
    l       = _clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)

# ════════════════════════════════════════════════════════════
#  PERSON DIR HELPERS
# ════════════════════════════════════════════════════════════
def get_dirs(name):
    raw = DATASET_DIR / name / "raw"
    aug = DATASET_DIR / name / "augmented"
    raw.mkdir(parents=True, exist_ok=True)
    aug.mkdir(parents=True, exist_ok=True)
    return raw, aug

def list_persons():
    return [p.name for p in DATASET_DIR.iterdir() if p.is_dir()]

# ════════════════════════════════════════════════════════════
#  FACE UTILS
# ════════════════════════════════════════════════════════════
def detect_faces(img):
    return get_model().get(img)

def best_face_crop(img, pad=0.35):
    faces = detect_faces(img)
    if not faces: return None
    face     = sorted(faces,
                      key=lambda f:(f.bbox[2]-f.bbox[0])*
                      (f.bbox[3]-f.bbox[1]),reverse=True)[0]
    h,w      = img.shape[:2]
    x1,y1,x2,y2 = face.bbox.astype(int)
    bw,bh    = x2-x1,y2-y1
    x1 = max(0,int(x1-pad*bw)); y1 = max(0,int(y1-pad*bh))
    x2 = min(w,int(x2+pad*bw)); y2 = min(h,int(y2+pad*bh))
    crop = img[y1:y2,x1:x2]
    return cv2.resize(crop,IMG_SIZE) if crop.size > 0 else None

def draw_faces_on(img):
    faces = detect_faces(img)
    out   = img.copy()
    for f in faces:
        x1,y1,x2,y2 = f.bbox.astype(int)
        cv2.rectangle(out,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(out,f"{f.det_score:.2f}",(x1,y1-8),
                    FONT,0.6,(0,255,0),2)
    return out, len(faces)

# ════════════════════════════════════════════════════════════
#  MATCHING
# ════════════════════════════════════════════════════════════
def cosine_sim(a,b):
    a = a/(np.linalg.norm(a)+1e-6)
    b = b/(np.linalg.norm(b,axis=1,keepdims=True)+1e-6)
    return np.dot(b,a)

def match(embedding,db):
    best_name  = "Unknown"
    best_score = -1.0
    for name,embs in db.items():
        sims  = cosine_sim(embedding,embs)
        score = float(np.max(sims))
        if score > best_score:
            best_score = score
            best_name  = name
    if best_score < SIM_THRESH:
        return "Unknown",best_score
    return best_name,best_score

def draw_result(frame,face,name,score):
    x1,y1,x2,y2 = face.bbox.astype(int)
    color = (0,255,0) if name != "Unknown" else (0,0,255)
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
    label = f"{name} {score:.2f}"
    (tw,th),_ = cv2.getTextSize(label,FONT,0.65,2)
    cv2.rectangle(frame,(x1,y1-th-10),(x1+tw+6,y1),color,-1)
    cv2.putText(frame,label,(x1+3,y1-5),FONT,0.65,(0,0,0),2)
    if face.kps is not None:
        for kp in face.kps.astype(int):
            cv2.circle(frame,tuple(kp),2,(0,255,255),-1)

# ════════════════════════════════════════════════════════════
#  DATABASE
# ════════════════════════════════════════════════════════════
def load_db():
    if DB_PATH.exists():
        with open(str(DB_PATH),"rb") as f:
            return pickle.load(f)
    return {}

def save_db(db):
    with open(str(DB_PATH),"wb") as f:
        pickle.dump(db,f)

def encode_person(name,db):
    model   = get_model()
    raw_dir = DATASET_DIR/name/"raw"
    images  = list(raw_dir.glob("*.jpg"))+list(raw_dir.glob("*.png"))
    embeddings = []
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None: continue
        faces = model.get(cv2.resize(img,(640,640)))
        if not faces: faces = model.get(img)
        if faces:
            face = sorted(faces,key=lambda f:f.det_score,
                         reverse=True)[0]
            embeddings.append(face.normed_embedding)
    if embeddings:
        db[name] = np.array(embeddings)
        print(f"[ENCODED] {name} → {len(embeddings)} embeddings")
    else:
        print(f"[WARN] No embeddings for {name}")
    return db

def rebuild_full_db():
    print("\n[ENCODE] Rebuilding full database...")
    db = {}
    for person_dir in DATASET_DIR.iterdir():
        if person_dir.is_dir():
            db = encode_person(person_dir.name,db)
    save_db(db)
    print(f"[DONE] Database saved — {len(db)} person(s)\n")
    return db

# ════════════════════════════════════════════════════════════
#  AUGMENTATION ENGINE
# ════════════════════════════════════════════════════════════
_aug_counter = {}

def _save_aug(img,aug_dir,base,tag):
    _aug_counter[base] = _aug_counter.get(base,0)
    path = Path(aug_dir)/f"{base}_{_aug_counter[base]:04d}_{tag}.jpg"
    cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,JPEG_QUALITY])
    _aug_counter[base] += 1

def _pil(img): return Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
def _bgr(p):   return cv2.cvtColor(np.array(p),cv2.COLOR_RGB2BGR)

def augment_all(img,aug_dir,base):
    global _aug_counter
    _aug_counter[base] = 0
    h,w = img.shape[:2]

    for ang in [-45,-30,-20,-10,-5,5,10,20,30,45]:
        M = cv2.getRotationMatrix2D((w//2,h//2),ang,1.0)
        _save_aug(cv2.warpAffine(img,M,(w,h),
                 borderMode=cv2.BORDER_REFLECT),aug_dir,base,f"rot{ang}")
    _save_aug(cv2.flip(img,1),aug_dir,base,"hflip")
    _save_aug(cv2.flip(img,0),aug_dir,base,"vflip")
    for sc in [0.6,0.75,0.85,1.15,1.25,1.4]:
        nw,nh = int(w*sc),int(h*sc)
        scaled = cv2.resize(img,(nw,nh))
        if sc < 1:
            canvas = np.zeros((h,w,3),dtype=np.uint8)
            ox,oy  = (w-nw)//2,(h-nh)//2
            canvas[oy:oy+nh,ox:ox+nw] = scaled
            _save_aug(canvas,aug_dir,base,f"zoomout{int(sc*100)}")
        else:
            cx,cy = (nw-w)//2,(nh-h)//2
            _save_aug(scaled[cy:cy+h,cx:cx+w],aug_dir,base,
                     f"zoomin{int(sc*100)}")
    for tx,ty in [(-30,0),(30,0),(0,-30),(0,30),
                  (-20,-20),(20,20),(-20,20),(20,-20)]:
        M = np.float32([[1,0,tx],[0,1,ty]])
        _save_aug(cv2.warpAffine(img,M,(w,h),
                 borderMode=cv2.BORDER_REFLECT),aug_dir,base,
                 f"trans{tx}_{ty}")
    for sh in [-0.2,-0.1,0.1,0.2]:
        M = np.float32([[1,sh,0],[0,1,0]])
        _save_aug(cv2.warpAffine(img,M,(w,h),
                 borderMode=cv2.BORDER_REFLECT),aug_dir,base,
                 f"shear{int(sh*10)}")
    for i in range(5):
        cx2 = random.randint(0,w//6)
        cy2 = random.randint(0,h//6)
        crop = img[cy2:h-cy2,cx2:w-cx2]
        _save_aug(cv2.resize(crop,(w,h)),aug_dir,base,f"rcrop{i}")
    for pad in [10,20,30]:
        padded = cv2.copyMakeBorder(img,pad,pad,pad,pad,
                                    cv2.BORDER_REFLECT)
        _save_aug(cv2.resize(padded,(w,h)),aug_dir,base,f"pad{pad}")
    p = _pil(img)
    for b in [0.4,0.6,0.8,1.2,1.5,1.8,2.0]:
        _save_aug(_bgr(ImageEnhance.Brightness(p).enhance(b)),
                 aug_dir,base,f"bright{int(b*10)}")
    for c in [0.4,0.7,1.3,1.7,2.2]:
        _save_aug(_bgr(ImageEnhance.Contrast(p).enhance(c)),
                 aug_dir,base,f"contrast{int(c*10)}")
    for s in [0.0,0.5,1.5,2.0,2.5]:
        _save_aug(_bgr(ImageEnhance.Color(p).enhance(s)),
                 aug_dir,base,f"sat{int(s*10)}")
    for sh2 in [0.0,0.5,2.0,3.0]:
        _save_aug(_bgr(ImageEnhance.Sharpness(p).enhance(sh2)),
                 aug_dir,base,f"sharp{int(sh2*10)}")
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    _save_aug(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),
             aug_dir,base,"gray")
    for g in [0.4,0.6,0.8,1.2,1.5,2.0,2.5]:
        lut = np.array([((i/255.0)**(1.0/g))*255
                       for i in range(256)],dtype=np.uint8)
        _save_aug(cv2.LUT(img,lut),aug_dir,base,f"gamma{int(g*10)}")
    hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV).astype(np.int32)
    for hsh in [-40,-20,20,40]:
        h2=hsv.copy(); h2[:,:,0]=(h2[:,:,0]+hsh)%180
        _save_aug(cv2.cvtColor(h2.astype(np.uint8),
                 cv2.COLOR_HSV2BGR),aug_dir,base,f"hue{hsh}")
    for i in range(5):
        jit=img.copy().astype(np.float32)
        jit[:,:,0]*=random.uniform(0.7,1.3)
        jit[:,:,1]*=random.uniform(0.7,1.3)
        jit[:,:,2]*=random.uniform(0.7,1.3)
        _save_aug(np.clip(jit,0,255).astype(np.uint8),
                 aug_dir,base,f"jitter{i}")
    for sigma in [5,10,20,35,50]:
        noise=np.random.normal(0,sigma,img.shape).astype(np.float32)
        _save_aug(np.clip(img.astype(np.float32)+noise,
                 0,255).astype(np.uint8),aug_dir,base,f"gnoise{sigma}")
    for ratio in [0.01,0.03,0.05,0.08]:
        sp=img.copy(); num=int(ratio*h*w)
        ys=np.random.randint(0,h,num); xs=np.random.randint(0,w,num)
        sp[ys[:num//2],xs[:num//2]]=255
        sp[ys[num//2:],xs[num//2:]]=0
        _save_aug(sp,aug_dir,base,f"sp{int(ratio*100)}")
    for i in range(3):
        speckle=np.random.randn(*img.shape).astype(np.float32)*0.15
        _save_aug(np.clip(img+img*speckle,0,255).astype(np.uint8),
                 aug_dir,base,f"speckle{i}")
    for k in [3,5,7,11,15]:
        _save_aug(cv2.GaussianBlur(img,(k,k),0),
                 aug_dir,base,f"gblur{k}")
    for sz in [5,10,15,20]:
        kH=np.zeros((sz,sz)); kH[sz//2,:]=1.0/sz
        _save_aug(cv2.filter2D(img,-1,kH),aug_dir,base,f"mblurH{sz}")
        kV=np.zeros((sz,sz)); kV[:,sz//2]=1.0/sz
        _save_aug(cv2.filter2D(img,-1,kV),aug_dir,base,f"mblurV{sz}")
        kD=np.eye(sz)/sz
        _save_aug(cv2.filter2D(img,-1,kD),aug_dir,base,f"mblurD{sz}")
    for k in [3,5,7]:
        _save_aug(cv2.medianBlur(img,k),aug_dir,base,f"medblur{k}")
    for i in range(5):
        er=img.copy()
        rx,ry=random.randint(0,w-30),random.randint(0,h-30)
        rw2,rh2=random.randint(20,w//3),random.randint(20,h//3)
        er[ry:ry+rh2,rx:rx+rw2]=random.randint(0,255)
        _save_aug(er,aug_dir,base,f"erase{i}")
    for i in range(4):
        co=img.copy()
        for _ in range(random.randint(2,5)):
            cx3,cy3=random.randint(0,w-20),random.randint(0,h-20)
            cs=random.randint(10,40)
            co[cy3:cy3+cs,cx3:cx3+cs]=0
        _save_aug(co,aug_dir,base,f"cutout{i}")
    gm=img.copy()
    for gy in range(0,h,28):
        for gx in range(0,w,28): gm[gy:gy+14,gx:gx+14]=0
    _save_aug(gm,aug_dir,base,"gridmask")
    sg=img.copy(); sg[h//4:h//2,:]=(sg[h//4:h//2,:]*0.15).astype(np.uint8)
    _save_aug(sg,aug_dir,base,"sunglasses")
    mk=img.copy(); mk[h//2:,:]=[200,200,200]
    _save_aug(mk,aug_dir,base,"mask")
    sc2=img.copy(); sc2[:h//3,:]=[180,100,60]
    _save_aug(sc2,aug_dir,base,"scarf")
    for i in range(4):
        sh3=img.copy().astype(np.float32)
        sx=random.randint(w//4,3*w//4)
        sh3[:,:sx]*=random.uniform(0.3,0.6)
        _save_aug(np.clip(sh3,0,255).astype(np.uint8),
                 aug_dir,base,f"shadow{i}")
    for intensity in [0.3,0.5,0.7]:
        fog=img.astype(np.float32)
        fog=fog+(255-fog)*intensity
        _save_aug(np.clip(fog,0,255).astype(np.uint8),
                 aug_dir,base,f"fog{int(intensity*10)}")
    for i in range(3):
        rain=img.copy()
        for _ in range(random.randint(150,400)):
            rx2,ry2=random.randint(0,w-1),random.randint(0,h-20)
            cv2.line(rain,(rx2,ry2),(rx2+2,
                    ry2+random.randint(10,25)),(200,200,200),1)
        _save_aug(rain,aug_dir,base,f"rain{i}")
    for i in range(2):
        glare=img.copy().astype(np.float32)
        gx2,gy2=random.randint(w//4,3*w//4),random.randint(0,h//3)
        Y,X=np.ogrid[:h,:w]
        dist=np.sqrt((X-gx2)**2+(Y-gy2)**2)
        mask=np.clip(1-dist/120,0,1)
        for c in range(3):
            glare[:,:,c]=np.clip(glare[:,:,c]+mask*200,0,255)
        _save_aug(glare.astype(np.uint8),aug_dir,base,f"glare{i}")
    for factor in [2,4,6,8]:
        small=cv2.resize(img,(max(1,w//factor),max(1,h//factor)))
        _save_aug(cv2.resize(small,(w,h),
                 interpolation=cv2.INTER_LINEAR),
                 aug_dir,base,f"lowres{factor}x")
    for q in [5,10,20,40]:
        _,enc=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,q])
        _save_aug(cv2.imdecode(enc,cv2.IMREAD_COLOR),
                 aug_dir,base,f"jpeg{q}")
    for px in [4,8,16]:
        temp=cv2.resize(img,(w//px,h//px),
                       interpolation=cv2.INTER_NEAREST)
        _save_aug(cv2.resize(temp,(w,h),
                 interpolation=cv2.INTER_NEAREST),
                 aug_dir,base,f"pixel{px}")
    for i in range(5):
        ycrcb=cv2.cvtColor(img,cv2.COLOR_BGR2YCrCb).astype(np.float32)
        ycrcb[:,:,1]+=random.uniform(-20,20)
        ycrcb[:,:,2]+=random.uniform(-20,20)
        _save_aug(cv2.cvtColor(np.clip(ycrcb,0,255).astype(np.uint8),
                 cv2.COLOR_YCrCb2BGR),aug_dir,base,f"skin{i}")
    for tilt in [-0.15,-0.1,0.1,0.15,-0.2,0.2]:
        pts1=np.float32([[0,0],[w,0],[0,h],[w,h]])
        pts2=np.float32([[tilt*w,0],[w-tilt*w,0],[0,h],[w,h]])
        M=cv2.getPerspectiveTransform(pts1,pts2)
        _save_aug(cv2.warpPerspective(img,M,(w,h),
                 borderMode=cv2.BORDER_REFLECT),
                 aug_dir,base,f"pose{int(tilt*10)}")
    for i in range(5):
        ox2,oy2=random.randint(-20,20),random.randint(-20,20)
        M=np.float32([[1,0,ox2],[0,1,oy2]])
        _save_aug(cv2.warpAffine(img,M,(w,h),
                 borderMode=cv2.BORDER_REFLECT),
                 aug_dir,base,f"misalign{i}")
    for i in range(5):
        ang2=random.uniform(-10,10); sc3=random.uniform(0.9,1.1)
        M=cv2.getRotationMatrix2D((w//2,h//2),ang2,sc3)
        _save_aug(cv2.warpAffine(img,M,(w,h),
                 borderMode=cv2.BORDER_REFLECT),
                 aug_dir,base,f"align{i}")
    for i in range(10):
        d=img.copy()
        M=cv2.getRotationMatrix2D((w//2,h//2),
                                   random.uniform(-20,20),1.0)
        d=cv2.warpAffine(d,M,(w,h),borderMode=cv2.BORDER_REFLECT)
        k=random.choice([3,5,7]); d=cv2.GaussianBlur(d,(k,k),0)
        n2=np.random.normal(0,random.uniform(5,30),
                            d.shape).astype(np.float32)
        d=np.clip(d.astype(np.float32)+n2,0,255).astype(np.uint8)
        pi=Image.fromarray(cv2.cvtColor(d,cv2.COLOR_BGR2RGB))
        d=cv2.cvtColor(np.array(
            ImageEnhance.Brightness(pi).enhance(
                random.uniform(0.6,1.4))),cv2.COLOR_RGB2BGR)
        _save_aug(d,aug_dir,base,f"dronecombo{i}")

    total = _aug_counter.get(base,0)
    print(f"  [AUG] {base} → {total} images")
    return total

# ════════════════════════════════════════════════════════════
#  BUILD AUGMENTED DATASET
# ════════════════════════════════════════════════════════════
def build_augmented(name,raw_paths):
    _,aug_dir = get_dirs(name)
    print(f"\n[BUILD] Augmenting {len(raw_paths)} images for '{name}'...")
    for i,path in enumerate(raw_paths):
        img = cv2.imread(path)
        if img is None: continue
        base = f"{name}_{i:04d}"
        print(f"[{i+1}/{len(raw_paths)}] {base}")
        augment_all(img,aug_dir,base)
    print(f"[DONE] Augmentation complete for '{name}'\n")

# ════════════════════════════════════════════════════════════
#  COLLECT — LOCAL
# ════════════════════════════════════════════════════════════
def collect_local(name):
    raw_dir,_ = get_dirs(name)
    root = Tk(); root.withdraw(); root.attributes("-topmost",True)
    messagebox.showinfo("Upload Images",
        f"Select minimum {MIN_LOCAL_IMGS} images of '{name}'")
    files = filedialog.askopenfilenames(
        title=f"Select min {MIN_LOCAL_IMGS} images",
        filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    root.destroy()
    if len(files) < MIN_LOCAL_IMGS:
        print(f"[ERROR] Need {MIN_LOCAL_IMGS} minimum. Got {len(files)}.")
        return []
    saved    = []
    existing = len(list(raw_dir.glob("*.jpg")))
    for i,fp in enumerate(files):
        img = cv2.imread(fp)
        if img is None: continue
        face = best_face_crop(img)
        if face is None:
            print(f"[SKIP] No face: {Path(fp).name}"); continue
        idx = existing+i
        out = raw_dir/f"local_{idx:04d}.jpg"
        cv2.imwrite(str(out),face,[cv2.IMWRITE_JPEG_QUALITY,95])
        saved.append(str(out))
        print(f"[SAVED] {out.name}")
    return saved

# ════════════════════════════════════════════════════════════
#  COLLECT — CAMERA
# ════════════════════════════════════════════════════════════
def collect_camera(name):
    raw_dir,_ = get_dirs(name)
    cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    cap.set(cv2.CAP_PROP_FPS,60)
    cap.set(cv2.CAP_PROP_AUTOFOCUS,1)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    if not cap.isOpened():
        print("[ERROR] Camera not found."); return []
    captured = []
    existing = len(list(raw_dir.glob("*.jpg")))
    count    = 0
    print(f"\n[CAMERA] SPACE=capture | ESC=quit | Need {CAPTURE_COUNT}\n")
    while count < CAPTURE_COUNT:
        ret,frame = cap.read()
        if not ret: continue
        display,nf = draw_faces_on(frame)
        h2 = display.shape[0]
        cv2.putText(display,f"Captured:{count}/{CAPTURE_COUNT}",
                    (10,40),FONT,1.0,(0,255,255),2)
        cv2.putText(display,f"Faces:{nf}",
                    (10,80),FONT,1.0,(0,200,255),2)
        cv2.putText(display,"SPACE=Capture  ESC=Quit",
                    (10,120),FONT,0.75,(200,200,200),2)
        cv2.putText(display,f"Person:{name}",
                    (10,h2-15),FONT,0.7,(100,255,100),2)
        cv2.imshow("FaceSystem Camera",display)
        key = cv2.waitKey(1)&0xFF
        if key==27: break
        if key==32:
            if nf==0:
                print("[SKIP] No face detected."); continue
            face = best_face_crop(frame)
            if face is not None:
                idx = existing+count
                out = raw_dir/f"cam_{idx:04d}.jpg"
                cv2.imwrite(str(out),face,
                           [cv2.IMWRITE_JPEG_QUALITY,95])
                captured.append(str(out))
                count+=1
                print(f"[CAPTURED] {count}/{CAPTURE_COUNT}")
                flash=np.ones_like(frame)*255
                cv2.imshow("FaceSystem Camera",flash)
                cv2.waitKey(80)
    cap.release()
    cv2.destroyAllWindows()
    return captured

# ════════════════════════════════════════════════════════════
#  DATASET MANAGEMENT
# ════════════════════════════════════════════════════════════
def add_person():
    root = Tk(); root.withdraw(); root.attributes("-topmost",True)
    name = simpledialog.askstring("Add Person","Enter person name:")
    root.destroy()
    if not name: print("[ERROR] No name."); return
    name = name.strip().replace(" ","_")
    print(f"\n[ADD] Adding: {name}")
    print("[1] Local images\n[2] Camera\n[3] Both")
    ch = input("Select: ").strip()
    raw_paths = []
    if ch in ["1","3"]: raw_paths.extend(collect_local(name))
    if ch in ["2","3"]: raw_paths.extend(collect_camera(name))
    if not raw_paths: print("[ERROR] No images collected."); return
    build_augmented(name,raw_paths)
    db = load_db()
    db = encode_person(name,db)
    save_db(db)
    print(f"[DONE] '{name}' added to database.\n")

def add_images_to_existing():
    persons = list_persons()
    if not persons: print("[INFO] No persons found."); return
    print("\n[ADD IMAGES] Select person:")
    for i,p in enumerate(persons):
        rc = len(list((DATASET_DIR/p/"raw").glob("*.jpg")))
        print(f"  [{i+1}] {p}  (raw:{rc})")
    try: idx = int(input("\nEnter number (0=cancel): ").strip())
    except: return
    if idx==0: return
    if idx<1 or idx>len(persons):
        print("[ERROR] Invalid."); return
    name = persons[idx-1]
    print(f"\n[ADD IMAGES] Adding to '{name}'")
    print("[1] Local images\n[2] Camera\n[3] Both")
    ch = input("Select: ").strip()
    raw_paths = []
    if ch in ["1","3"]: raw_paths.extend(collect_local(name))
    if ch in ["2","3"]: raw_paths.extend(collect_camera(name))
    if not raw_paths: print("[ERROR] No images collected."); return
    build_augmented(name,raw_paths)
    db = load_db()
    db = encode_person(name,db)
    save_db(db)
    print(f"[DONE] Images added for '{name}'.\n")

def delete_person():
    persons = list_persons()
    if not persons: print("[INFO] No persons."); return
    print("\n[DELETE] Persons:")
    for i,p in enumerate(persons):
        rc = len(list((DATASET_DIR/p/"raw").glob("*.jpg")))
        ac = len(list((DATASET_DIR/p/"augmented").glob("*.jpg")))
        print(f"  [{i+1}] {p}  (raw:{rc}  aug:{ac})")
    try: idx = int(input("\nEnter number (0=cancel): ").strip())
    except: return
    if idx==0: return
    if idx<1 or idx>len(persons):
        print("[ERROR] Invalid."); return
    name = persons[idx-1]
    root = Tk(); root.withdraw(); root.attributes("-topmost",True)
    confirm = messagebox.askyesno("Confirm Delete",
        f"Delete ALL data for '{name}'?\nThis cannot be undone.")
    root.destroy()
    if not confirm: print("[CANCEL] Cancelled."); return
    shutil.rmtree(str(DATASET_DIR/name))
    print(f"[DELETED] Folder removed for '{name}'")
    db = load_db()
    if name in db:
        del db[name]; save_db(db)
        print(f"[DELETED] '{name}' removed from database.")
    print(f"[DONE] '{name}' fully deleted.\n")

def view_dataset():
    persons = list_persons()
    db      = load_db()
    print(f"\n{'='*45}")
    print(f"  DATASET — {len(persons)} person(s)")
    print(f"{'='*45}")
    if not persons: print("  Empty. Add a person first.")
    for p in persons:
        rc  = len(list((DATASET_DIR/p/"raw").glob("*.jpg")))
        ac  = len(list((DATASET_DIR/p/"augmented").glob("*.jpg")))
        enc = len(db.get(p,[])) if p in db else 0
        print(f"  {p}")
        print(f"    Raw      : {rc}")
        print(f"    Augmented: {ac}")
        print(f"    Encoded  : {enc} embeddings")
    print(f"{'='*45}\n")

# ════════════════════════════════════════════════════════════
#  LIVE FACE DETECTION
# ════════════════════════════════════════════════════════════
def live_detect():
    db = load_db()
    if not db:
        print("[ERROR] Database empty. Add persons first.")
        return
    model = get_model()
    cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    cap.set(cv2.CAP_PROP_FPS,60)
    cap.set(cv2.CAP_PROP_AUTOFOCUS,1)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    if not cap.isOpened():
        print("[ERROR] Camera not found."); return
    print("\n[LIVE] Running — ESC to quit\n")
    raw_q    = queue.Queue(maxsize=1)
    result_q = queue.Queue(maxsize=1)
    stop_evt = threading.Event()

    def camera_reader():
        while not stop_evt.is_set():
            ret,frame = cap.read()
            if not ret: continue
            if raw_q.full():
                try: raw_q.get_nowait()
                except: pass
            raw_q.put(frame)

    def inference_worker():
        while not stop_evt.is_set():
            try: frame = raw_q.get(timeout=0.1)
            except: continue
            enhanced = preprocess(frame)
            faces    = model.get(enhanced)
            results  = []
            for face in faces:
                name,score = match(face.normed_embedding,db)
                results.append((face,name,score))
            if result_q.full():
                try: result_q.get_nowait()
                except: pass
            result_q.put((frame.copy(),results))

    t1 = threading.Thread(target=camera_reader,    daemon=True)
    t2 = threading.Thread(target=inference_worker, daemon=True)
    t1.start(); t2.start()

    last_frame   = None
    last_results = []
    fps          = 0.0
    fps_time     = time.time()

    while True:
        try: last_frame,last_results = result_q.get_nowait()
        except: pass
        if last_frame is None:
            if cv2.waitKey(1)&0xFF==27: break
            continue
        display = last_frame.copy()
        for face,name,score in last_results:
            draw_result(display,face,name,score)
        now      = time.time()
        fps      = 0.85*fps+0.15*(1.0/max(now-fps_time,1e-6))
        fps_time = now
        h2,w2    = display.shape[:2]
        cv2.putText(display,f"FPS:{fps:.1f}",
                    (10,35),FONT,1.0,(0,255,255),2)
        cv2.putText(display,f"Faces:{len(last_results)}",
                    (10,75),FONT,1.0,(0,200,255),2)
        cv2.putText(display,f"DB:{len(db)} persons",
                    (10,115),FONT,0.7,(200,200,200),2)
        cv2.putText(display,"RTX 3050 | Buffalo_L",
                    (10,h2-15),FONT,0.6,(100,255,100),2)
        cv2.putText(display,"ESC=Quit",
                    (w2-130,35),FONT,0.7,(200,200,200),2)
        cv2.imshow("FaceSystem — Live Detection [RTX 3050]",display)
        if cv2.waitKey(1)&0xFF==27: break

    stop_evt.set()
    cap.release()
    cv2.destroyAllWindows()

# ════════════════════════════════════════════════════════════
#  IMAGE FACE DETECTION
# ════════════════════════════════════════════════════════════
def image_detect():
    db = load_db()
    if not db:
        print("[ERROR] Database empty. Add persons first.")
        return
    model = get_model()
    root  = Tk(); root.withdraw(); root.attributes("-topmost",True)
    path  = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    root.destroy()
    if not path: print("[ERROR] No image selected."); return
    img = cv2.imread(path)
    if img is None: print("[ERROR] Cannot read image."); return
    print(f"\n[IMAGE] Processing: {Path(path).name}")
    start    = time.time()
    enhanced = preprocess(img)
    faces    = model.get(enhanced)
    result   = img.copy()
    if not faces:
        print("[RESULT] No faces detected.")
    else:
        for i,face in enumerate(faces):
            name,score = match(face.normed_embedding,db)
            draw_result(result,face,name,score)
            print(f"  Face {i+1}: {name}  score:{score:.4f}")
    elapsed = time.time()-start
    print(f"[TIME] {elapsed:.3f}s")
    h2 = result.shape[0]
    cv2.putText(result,f"RTX 3050 | {elapsed:.2f}s",
                (10,h2-15),FONT,0.6,(100,255,100),2)
    out = BASE/f"result_{Path(path).stem}.jpg"
    cv2.imwrite(str(out),result,[cv2.IMWRITE_JPEG_QUALITY,95])
    print(f"[SAVED] {out}")
    cv2.imshow("FaceSystem — Image Detection",result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ════════════════════════════════════════════════════════════
#  MAIN MENU
# ════════════════════════════════════════════════════════════
def main():
    while True:
        print("\n" + "="*50)
        print("   FACESYSTEM — RTX 3050 | Buffalo_L")
        print("="*50)
        print("  DATASET")
        print("  [1] Add New Person")
        print("  [2] Add Images to Existing Person")
        print("  [3] Delete Person")
        print("  [4] View Dataset Info")
        print("  [5] Rebuild Full Database")
        print("")
        print("  FACE DETECTION")
        print("  [6] Live Camera Detection")
        print("  [7] Detect From Image File")
        print("")
        print("  COMBINED")
        print("  [8] Face + Weapon Live Detection")
        print("")
        print("  [0] Exit")
        print("="*50)

        choice = input("Select: ").strip()

        if   choice=="1": add_person()
        elif choice=="2": add_images_to_existing()
        elif choice=="3": delete_person()
        elif choice=="4": view_dataset()
        elif choice=="5": rebuild_full_db()
        elif choice=="6": live_detect()
        elif choice=="7": image_detect()
        elif choice=="8":
            from combined_run import run_combined
            run_combined()
        elif choice=="0":
            print("Goodbye."); break
        else:
            print("[ERROR] Invalid option.")

if __name__ == "__main__":
    main()