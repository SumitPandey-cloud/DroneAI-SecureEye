import cv2
import numpy as np
import time
import threading
import queue
import pickle
import os
from pathlib import Path
from collections import Counter

import torch
torch.backends.cudnn.benchmark = True

os.environ["CUDA_VISIBLE_DEVICES"]      = "0"
os.environ["ORT_TENSORRT_FP16_ENABLE"] = "1"

FONT = cv2.FONT_HERSHEY_SIMPLEX
from paths import BASE

WEAPON_CLASSES    = ["gun", "knife", "rifle"]
FACE_SIM_THRESH   = 0.38
WEAPON_CONF       = 0.50
TRACK_LOSE_FRAMES = 20
IOU_THRESH        = 0.10
GPS_LAT           = 0.0
GPS_LON           = 0.0

RECOG_DET_SIZE  = (256, 256)
RECOG_INTERVAL  = 0.7
MOVE_THRESH     = 0.12

_clahe      = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
_clahe_mild = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8))

_recog_cache = {}
_recog_lock  = threading.Lock()

def is_low_light(frame):
    return np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) < 60

def night_vision(frame):
    lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4,4))
    l     = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    lut = np.array([min(255,int((i/255.0)**0.5*255)) for i in range(256)],dtype=np.uint8)
    boosted = cv2.LUT(enhanced,lut)
    night = boosted.copy()
    night[:,:,0] = (night[:,:,0]*0.6).astype(np.uint8)
    night[:,:,2] = (night[:,:,2]*0.6).astype(np.uint8)
    return night

def enhance_feed(frame):
    if is_low_light(frame):
        return night_vision(frame)
    lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l     = _clahe_mild.apply(l)
    e     = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    blur  = cv2.GaussianBlur(e,(0,0),3)
    return cv2.addWeighted(e,1.4,blur,-0.4,0)

def enhance_crop(crop):
    if crop is None or crop.size==0: return crop
    lab   = cv2.cvtColor(crop,cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l     = _clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2BGR)

def get_zoom_crops(frame, bbox, size=(224,224)):
    h,w = frame.shape[:2]
    x1,y1,x2,y2 = [int(v) for v in bbox]
    bw,bh = x2-x1, y2-y1
    crops = {}
    for name,pad in [("tight",0.05),("normal",0.20),("wide",0.40),("context",0.65)]:
        zx1=max(0,int(x1-pad*bw)); zy1=max(0,int(y1-pad*bh))
        zx2=min(w,int(x2+pad*bw)); zy2=min(h,int(y2+pad*bh))
        crop=frame[zy1:zy2,zx1:zx2]
        if crop.size>0:
            crops[name]=enhance_crop(cv2.resize(crop,size))
    return crops


class KalmanBox:
    def __init__(self,bbox):
        self.kf=cv2.KalmanFilter(8,4)
        self.kf.measurementMatrix=np.eye(4,8,dtype=np.float32)
        self.kf.transitionMatrix=np.eye(8,dtype=np.float32)
        for i in range(4): self.kf.transitionMatrix[i,i+4]=1.0
        self.kf.processNoiseCov=np.eye(8,dtype=np.float32)*0.01
        self.kf.measurementNoiseCov=np.eye(4,dtype=np.float32)*0.1
        self.kf.errorCovPost=np.eye(8,dtype=np.float32)
        cx,cy,w,h=self._cx(bbox)
        self.kf.statePost=np.array([cx,cy,w,h,0,0,0,0],dtype=np.float32).reshape(8,1)

    def _cx(self,b): return (b[0]+b[2])/2,(b[1]+b[3])/2,b[2]-b[0],b[3]-b[1]

    def predict(self):
        s=self.kf.predict()
        cx,cy,w,h=s[:4].flatten()
        w=max(w,1); h=max(h,1)
        return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2])

    def update(self,bbox):
        cx,cy,w,h=self._cx(bbox)
        self.kf.correct(np.array([cx,cy,w,h],dtype=np.float32).reshape(4,1))


def load_face_model():
    from insightface.app import FaceAnalysis
    print("[GPU] Loading InsightFace Buffalo_L...")
    app=FaceAnalysis(name="buffalo_l",
        providers=["CUDAExecutionProvider","CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=RECOG_DET_SIZE, det_thresh=0.30)
    print(f"[GPU] Face model ready  det_size={RECOG_DET_SIZE}")
    return app

def load_weapon_model():
    from ultralytics import YOLO
    path=BASE/"weapon"/"models"/"weapon_best.pt"
    if not path.exists():
        print(f"[ERROR] Weapon model not found: {path}"); return None
    print("[GPU] Loading weapon model...")
    model=YOLO(str(path))
    print("[GPU] Weapon model ready.")
    return model

def load_face_db():
    db_path=BASE/"face_db.pkl"
    if not db_path.exists(): return {}, np.zeros((0,512),np.float32), []
    with open(str(db_path),"rb") as f: db=pickle.load(f)
    embs_list,names_list=[],[]
    for name,embs in db.items():
        if embs is None or len(embs)==0: continue
        for emb in embs:
            embs_list.append(emb); names_list.append(name)
    matrix=np.array(embs_list,dtype=np.float32) if embs_list else np.zeros((0,512),np.float32)
    print(f"[DB] {len(db)} person(s), {len(names_list)} embeddings.")
    return db, matrix, names_list

def calc_iou(b1,b2):
    x1=max(b1[0],b2[0]); y1=max(b1[1],b2[1])
    x2=min(b1[2],b2[2]); y2=min(b1[3],b2[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    if inter==0: return 0.0
    return inter/((b1[2]-b1[0])*(b1[3]-b1[1])+(b2[2]-b2[0])*(b2[3]-b2[1])-inter+1e-6)

def find_holder(weapon_bbox, face_tracks, frame_w, frame_h):
    if not face_tracks:
        return "Unknown"
    wx1, wy1, wx2, wy2 = weapon_bbox
    wcx = (wx1 + wx2) / 2
    wcy = (wy1 + wy2) / 2
    best_name  = "Unknown"
    best_score = float("inf")
    for tid, ft in face_tracks.items():
        fname = ft.get("name", "Unknown")
        if fname == "...": fname = "Unknown"
        fbbox = ft["bbox"]
        fx1, fy1, fx2, fy2 = fbbox
        fcx = (fx1 + fx2) / 2
        fcy = (fy1 + fy2) / 2
        iou = calc_iou(weapon_bbox, fbbox)
        if iou > 0:
            return fname
        dist = ((wcx - fcx) ** 2 + (wcy - fcy) ** 2) ** 0.5
        if dist < best_score:
            best_score = dist
            best_name  = fname
    if best_score < 0.30 * frame_w:
        return best_name
    return "Unknown"


def fast_match(emb, db_matrix, db_names):
    if len(db_matrix)==0: return "Unknown",0.0
    sims=db_matrix@emb
    best_i=int(np.argmax(sims)); best_s=float(sims[best_i])
    return (db_names[best_i],best_s) if best_s>=FACE_SIM_THRESH else ("Unknown",best_s)

class ReIDStore:
    def __init__(self):
        self.gallery={}; self._lock=threading.Lock()

    def update(self,name,emb):
        if name=="Unknown": return
        with self._lock:
            if name not in self.gallery: self.gallery[name]=[]
            self.gallery[name].append(emb)
            if len(self.gallery[name])>30:
                self.gallery[name]=self.gallery[name][-30:]

    def reid(self,emb,db_matrix,db_names):
        best_name="Unknown"; best_score=-1.0
        with self._lock:
            for name,embs in self.gallery.items():
                if not embs: continue
                s=float(np.max(np.array(embs,dtype=np.float32)@emb))
                if s>best_score: best_score=s; best_name=name
        if best_score>=FACE_SIM_THRESH: return best_name,best_score
        return fast_match(emb,db_matrix,db_names)

reid_store=ReIDStore()


def recognize_face_fast(face, tid, frame_w, db_matrix, db_names):
    now=time.time()
    bbox=face.bbox.tolist()
    emb=face.normed_embedding
    with _recog_lock:
        cached=_recog_cache.get(tid)
    run_recog=False
    if cached is None:
        run_recog=True
    elif now-cached['t']>RECOG_INTERVAL:
        run_recog=True
    else:
        cx=(bbox[0]+bbox[2])/2; cy=(bbox[1]+bbox[3])/2
        dist=((cx-cached.get('cx',cx))**2+(cy-cached.get('cy',cy))**2)**.5
        if dist>MOVE_THRESH*frame_w: run_recog=True

    if run_recog:
        name,score=reid_store.reid(emb,db_matrix,db_names)
        reid_store.update(name,emb)
        cx=(bbox[0]+bbox[2])/2; cy=(bbox[1]+bbox[3])/2
        with _recog_lock:
            _recog_cache[tid]={'name':name,'score':score,'cx':cx,'cy':cy,'t':now}
    else:
        with _recog_lock:
            name=cached['name']; score=cached['score']
    return name,score


def backend_face_zoom(frame,bbox,face_model,db,db_matrix,db_names,result_dict,tid):
    crops=get_zoom_crops(frame,bbox,size=(160,160))
    results={}; lock=threading.Lock(); threads=[]

    def analyse(name,crop):
        try:
            faces=face_model.get(crop)
            if not faces: return
            face=sorted(faces,key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),reverse=True)[0]
            n,s=reid_store.reid(face.normed_embedding,db_matrix,db_names)
            reid_store.update(n,face.normed_embedding)
            with lock: results[name]={"name":n,"score":s}
        except: pass

    for name,crop in crops.items():
        t=threading.Thread(target=analyse,args=(name,crop),daemon=True)
        threads.append(t); t.start()
    for t in threads: t.join(timeout=0.055)

    if not results:
        result_dict[tid]={"name":"Unknown","score":0.0,"votes":"0/0"}; return
    names=[r["name"] for r in results.values()]
    vote_count=Counter(names)
    best_name=vote_count.most_common(1)[0][0]
    matching=[r["score"] for r in results.values() if r["name"]==best_name]
    best_score=max(matching) if matching else 0.0
    agreement=vote_count[best_name]/len(results)
    boosted=min(1.0,best_score*(1+agreement*0.15))
    result_dict[tid]={"name":best_name,"score":boosted,"votes":f"{vote_count[best_name]}/{len(results)}"}


def backend_weapon_zoom(frame,bbox,cls,conf,result_dict,tid):
    from weapon_confirm import confirm_detection
    crops=get_zoom_crops(frame,bbox,size=(320,320))
    results={}; lock=threading.Lock(); threads=[]

    def analyse(name,crop):
        try:
            c,fc,fl=confirm_detection(crop,np.array([0,0,crop.shape[1],crop.shape[0]]),cls,conf)
            with lock: results[name]={"c":c,"fc":fc,"fl":fl}
        except: pass

    def analyse_full():
        try:
            c,fc,fl=confirm_detection(frame,bbox,cls,conf)
            with lock: results["full"]={"c":c,"fc":fc,"fl":fl}
        except: pass

    for name,crop in crops.items():
        t=threading.Thread(target=analyse,args=(name,crop),daemon=True)
        threads.append(t); t.start()
    tf=threading.Thread(target=analyse_full,daemon=True)
    threads.append(tf); tf.start()
    for t in threads: t.join(timeout=0.05)

    if not results:
        result_dict[tid]={"confirmed":False,"final_conf":conf,"flags":[],"votes":"0/0"}; return
    votes=sum(1 for r in results.values() if r["c"])
    total=len(results)
    final=votes>=max(1,total//2+1)
    bconf=max(r["fc"] for r in results.values())
    flags=list(set(f for r in results.values() for f in r["fl"]))
    result_dict[tid]={"confirmed":final,"final_conf":bconf,"flags":flags,"votes":f"{votes}/{total}"}


class FaceTracker:
    def __init__(self,db,db_matrix,db_names,face_model):
        self.tracks={}; self.next_id=0
        self.db=db; self.db_matrix=db_matrix; self.db_names=db_names
        self.face_model=face_model
        self.ana_threads={}; self.ana_results={}; self._lock=threading.Lock()

    def update(self,faces,frame):
        frame_w=frame.shape[1]
        updated=set()
        for face in faces:
            bbox=face.bbox
            pred_boxes={tid:t["kalman"].predict() for tid,t in self.tracks.items()}
            best_iou=IOU_THRESH; match_id=None
            for tid,pred in pred_boxes.items():
                iou=calc_iou(bbox,pred)
                if iou>best_iou: best_iou=iou; match_id=tid
            if match_id is not None:
                self.tracks[match_id]["kalman"].update(bbox)
                self.tracks[match_id]["bbox"]=self.tracks[match_id]["kalman"].predict()
                self.tracks[match_id]["seen"]+=1; self.tracks[match_id]["lost"]=0
                updated.add(match_id)
                name,score=recognize_face_fast(face,match_id,frame_w,self.db_matrix,self.db_names)
                if name!="Unknown" or self.tracks[match_id]["name"]=="...":
                    self.tracks[match_id]["name"]=name; self.tracks[match_id]["score"]=score
            else:
                tid=self.next_id; self.next_id+=1
                kb=KalmanBox(bbox)
                self.tracks[tid]={"kalman":kb,"bbox":bbox,"seen":1,"lost":0,"name":"...","score":0.0,"votes":"0/0"}
                updated.add(tid)
                name,score=recognize_face_fast(face,tid,frame_w,self.db_matrix,self.db_names)
                self.tracks[tid]["name"]=name; self.tracks[tid]["score"]=score

        dead=[]
        for tid in self.tracks:
            if tid not in updated:
                self.tracks[tid]["lost"]+=1
                self.tracks[tid]["bbox"]=self.tracks[tid]["kalman"].predict()
                if self.tracks[tid]["lost"]>TRACK_LOSE_FRAMES: dead.append(tid)
        for tid in dead:
            del self.tracks[tid]
            with _recog_lock: _recog_cache.pop(tid,None)
            with self._lock: self.ana_results.pop(tid,None)

        with self._lock:
            for tid,res in list(self.ana_results.items()):
                if tid in self.tracks and res["name"]!="Unknown":
                    self.tracks[tid]["name"]=res["name"]
                    self.tracks[tid]["score"]=res["score"]
                    self.tracks[tid]["votes"]=res.get("votes","?")
            self.ana_results.clear()

        for tid,t in self.tracks.items():
            existing=self.ana_threads.get(tid)
            if existing is None or not existing.is_alive():
                if t["seen"]<5 or t["seen"]%10!=0:
                    continue
                frame_copy=frame.copy()
                thread=threading.Thread(
                    target=backend_face_zoom,
                    args=(frame_copy,t["bbox"],self.face_model,self.db,
                          self.db_matrix,self.db_names,self.ana_results,tid),
                    daemon=True)
                self.ana_threads[tid]=thread; thread.start()

        return self.tracks


class WeaponTracker:
    def __init__(self):
        self.tracks={}; self.next_id=0
        self.ana_threads={}; self.ana_results={}; self._lock=threading.Lock()

    def update(self,detections,frame,face_tracks=None):
        if face_tracks is None: face_tracks={}
        fh, fw = frame.shape[:2]
        updated=set()
        for bbox,cls,conf in detections:
            pred_boxes={tid:t["kalman"].predict() for tid,t in self.tracks.items()}
            best_iou=IOU_THRESH; match_id=None
            for tid,pred in pred_boxes.items():
                iou=calc_iou(bbox,pred)
                if iou>best_iou: best_iou=iou; match_id=tid
            if match_id is not None:
                self.tracks[match_id]["kalman"].update(bbox)
                self.tracks[match_id]["bbox"]=self.tracks[match_id]["kalman"].predict()
                self.tracks[match_id]["conf"]=conf; self.tracks[match_id]["cls"]=cls
                self.tracks[match_id]["seen"]+=1; self.tracks[match_id]["lost"]=0
                self.tracks[match_id]["holder"]=find_holder(
                    self.tracks[match_id]["bbox"], face_tracks, fw, fh)
                updated.add(match_id)
            else:
                tid=self.next_id; self.next_id+=1
                kb=KalmanBox(bbox)
                holder=find_holder(bbox, face_tracks, fw, fh)
                self.tracks[tid]={"kalman":kb,"bbox":bbox,"cls":cls,"conf":conf,
                    "seen":1,"lost":0,"confirmed":False,"final_conf":conf,
                    "flags":[],"votes":"0/0","holder":holder}
                updated.add(tid)

        dead=[]
        for tid in self.tracks:
            if tid not in updated:
                self.tracks[tid]["lost"]+=1
                self.tracks[tid]["bbox"]=self.tracks[tid]["kalman"].predict()
                if self.tracks[tid]["lost"]>TRACK_LOSE_FRAMES: dead.append(tid)
        for tid in dead:
            del self.tracks[tid]
            with self._lock: self.ana_results.pop(tid,None)

        with self._lock:
            for tid,res in list(self.ana_results.items()):
                if tid in self.tracks:
                    self.tracks[tid]["confirmed"]=res["confirmed"]
                    self.tracks[tid]["final_conf"]=res["final_conf"]
                    self.tracks[tid]["flags"]=res["flags"]
                    self.tracks[tid]["votes"]=res["votes"]
            self.ana_results.clear()

        for tid,t in self.tracks.items():
            existing=self.ana_threads.get(tid)
            if existing is None or not existing.is_alive():
                frame_copy=frame.copy()
                thread=threading.Thread(
                    target=backend_weapon_zoom,
                    args=(frame_copy,t["bbox"],t["cls"],t["conf"],self.ana_results,tid),
                    daemon=True)
                self.ana_threads[tid]=thread; thread.start()

        return self.tracks


def draw_face(frame,track):
    fh,fw=frame.shape[:2]
    x1,y1,x2,y2=[int(v) for v in track["bbox"]]
    x1=max(0,x1);y1=max(0,y1);x2=min(fw,x2);y2=min(fh,y2)
    name=track["name"]; score=track["score"]
    if name=="...":      color=(180,180,180); label="Scanning"
    elif name=="Unknown":color=(60,140,230);  label=f"Unknown  {score:.2f}"
    else:                color=(40,200,100);  label=f"{name}  {score:.2f}"
    overlay=frame.copy()
    cv2.rectangle(overlay,(x1,y1),(x2,y2),color,-1)
    cv2.addWeighted(overlay,0.04,frame,0.96,0,frame)
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,1)
    L=16;T=2
    for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(px,py),(px+dx*L,py),color,T)
        cv2.line(frame,(px,py),(px,py+dy*L),color,T)
    (tw,th),_=cv2.getTextSize(label,FONT,0.48,1)
    ty=max(y1-8,th+8)
    cv2.rectangle(frame,(x1,ty-th-8),(x1+tw+10,ty+2),color,-1)
    cv2.putText(frame,label,(x1+5,ty),FONT,0.48,(0,0,0),1)


def draw_weapon(frame,track):
    fh,fw=frame.shape[:2]
    x1,y1,x2,y2=[int(v) for v in track["bbox"]]
    x1=max(0,x1);y1=max(0,y1);x2=min(fw,x2);y2=min(fh,y2)
    cls=track["cls"]; conf=track["conf"]
    confirmed=track["confirmed"]; fconf=track["final_conf"]
    holder=track.get("holder","Unknown")
    if confirmed: color=(50,50,255);  label=f"THREAT  {holder}  {cls.upper()}  {fconf:.2f}"
    else:         color=(50,140,255); label=f"WEAPON  {holder}  {cls}  {conf:.2f}"
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,1)
    L=16;T=2
    for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(px,py),(px+dx*L,py),color,T)
        cv2.line(frame,(px,py),(px,py+dy*L),color,T)
    (tw,th),_=cv2.getTextSize(label,FONT,0.48,1)
    ty=max(y1-8,th+8)
    cv2.rectangle(frame,(x1,ty-th-8),(x1+tw+10,ty+2),color,-1)
    cv2.putText(frame,label,(x1+5,ty),FONT,0.48,(255,255,255),1)


# ── NEW: Crowd + Vehicle draw functions ──────────────────
def draw_crowd_person(frame, bbox, idx):
    fh,fw=frame.shape[:2]
    x1,y1,x2,y2=[int(v) for v in bbox]
    x1=max(0,x1);y1=max(0,y1);x2=min(fw,x2);y2=min(fh,y2)
    color=(40,200,80)
    overlay=frame.copy()
    cv2.rectangle(overlay,(x1,y1),(x2,y2),color,-1)
    cv2.addWeighted(overlay,0.04,frame,0.96,0,frame)
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,1)
    L=12;T=2
    for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(px,py),(px+dx*L,py),color,T)
        cv2.line(frame,(px,py),(px,py+dy*L),color,T)
    label=f"P{idx+1}"
    (tw,th),_=cv2.getTextSize(label,FONT,0.42,1)
    ty=max(y1-6,th+6)
    cv2.rectangle(frame,(x1,ty-th-6),(x1+tw+6,ty+2),color,-1)
    cv2.putText(frame,label,(x1+3,ty),FONT,0.42,(0,0,0),1)


def draw_vehicle(frame, bbox, cls_name, plate_text=None, plate_bbox=None):
    fh,fw=frame.shape[:2]
    x1,y1,x2,y2=[int(v) for v in bbox]
    x1=max(0,x1);y1=max(0,y1);x2=min(fw,x2);y2=min(fh,y2)
    color=(200,120,40)
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,1)
    L=12;T=2
    for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(px,py),(px+dx*L,py),color,T)
        cv2.line(frame,(px,py),(px,py+dy*L),color,T)
    label=cls_name.upper()
    if plate_text: label+=f"  {plate_text}"
    (tw,th),_=cv2.getTextSize(label,FONT,0.48,1)
    ty=max(y1-6,th+6)
    cv2.rectangle(frame,(x1,ty-th-6),(x1+tw+8,ty+2),color,-1)
    cv2.putText(frame,label,(x1+4,ty),FONT,0.48,(255,255,255),1)
    if plate_bbox:
        px1,py1,px2,py2=plate_bbox
        cv2.rectangle(frame,(px1,py1),(px2,py2),(40,160,255),2)
        if plate_text:
            (ptw,pth),_=cv2.getTextSize(plate_text,FONT,0.5,1)
            cv2.rectangle(frame,(px1,py2),(px1+ptw+8,py2+pth+8),(40,160,255),-1)
            cv2.putText(frame,plate_text,(px1+4,py2+pth+4),FONT,0.5,(0,0,0),1)


def draw_crowd_overlay(frame, count, threshold=8):
    fh,fw=frame.shape[:2]
    if count>=threshold:
        overlay=frame.copy()
        cv2.rectangle(overlay,(0,fh-44),(fw,fh),(0,0,180),-1)
        cv2.addWeighted(overlay,0.5,frame,0.5,0,frame)
        label=f"CROWD ALERT  {count} PEOPLE"
        cv2.putText(frame,label,(10,fh-14),FONT,0.65,(255,255,255),2)
    else:
        cv2.putText(frame,f"People: {count}",(10,fh-14),FONT,0.55,(40,200,80),1)


def open_camera():
    print("[CAM] Detecting Iriun camera...")
    best_cap = None
    for idx in range(5):
        cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
        if not cap.isOpened(): continue
        ret, frame = cap.read()
        if not ret or frame is None: cap.release(); continue
        h, w = frame.shape[:2]
        print(f"[CAM] Index {idx} -> {w}x{h}")
        brightness = frame.mean()
        if brightness > 80:
            print(f"[CAM] Selected Iriun camera at index {idx}")
            best_cap = cap
            break
        cap.release()
    if best_cap is None:
        print("[CAM] Iriun not found, using default cam")
        best_cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    best_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    best_cap.set(cv2.CAP_PROP_FPS, 30)
    best_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    best_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    best_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    return best_cap

_alert_queue=queue.Queue(maxsize=5)

def alert_worker():
    from alert_system import process_alerts
    while True:
        try:
            item=_alert_queue.get(timeout=1)
            if item is None: break
            frame,face_tracks,weapon_tracks,lat,lon=item
            process_alerts(frame,face_tracks,weapon_tracks,lat,lon)
        except: continue

# ── NEW: CV alert queue ───────────────────────────────────
_cv_alert_queue = queue.Queue(maxsize=5)

def cv_alert_worker():
    from alert_system import (alert_crowd,
                               alert_plate_detected,
                               alert_no_plate)
    while True:
        try:
            item = _cv_alert_queue.get(timeout=1)
            if item is None: break
            atype = item["type"]
            if atype == "CROWD":
                alert_crowd(item["frame"], item["count"],
                           item["lat"], item["lon"])
            elif atype == "PLATE_DETECTED":
                alert_plate_detected(item["frame"], item["plate"],
                                    item["vehicle"], item["lat"], item["lon"])
            elif atype == "NO_PLATE":
                alert_no_plate(item["frame"], item["vehicle"],
                               item["lat"], item["lon"])
        except: continue


def run_combined(stop=None):
    """Detect until `stop`, a threading.Event, is set. Without it, run until the program ends."""
    import shared_state
    stop=stop or threading.Event()
    print("\n[INIT] Loading models...")
    face_model=load_face_model()
    weapon_model=load_weapon_model()
    db,db_matrix,db_names=load_face_db()
    if weapon_model is None: return

    # ── NEW: Load crowd+vehicle detector ─────────────────
    from crowd_vehicle import CrowdVehicleDetector
    cv_detector = CrowdVehicleDetector()
    print("[INIT] Crowd + Vehicle detector ready.")

    face_tracker=FaceTracker(db,db_matrix,db_names,face_model)
    weapon_tracker=WeaponTracker()

    alert_thread=threading.Thread(target=alert_worker,daemon=True)
    alert_thread.start()

    # ── NEW: CV alert thread ──────────────────────────────
    cv_alert_thread=threading.Thread(target=cv_alert_worker,daemon=True)
    cv_alert_thread.start()

    cap=open_camera()
    if cap is None:
        print("[ERROR] No camera found (tried indexes 0-3).")
        for q in (_alert_queue,_cv_alert_queue): q.put(None,timeout=10)
        return
    print("[LIVE] Detection running...")

    raw_q=queue.Queue(maxsize=1)
    face_res_q=queue.Queue(maxsize=1)
    weap_res_q=queue.Queue(maxsize=1)
    stop_evt=threading.Event()

    def camera_reader():
        while not stop_evt.is_set():
            ret,frame=cap.read()
            if not ret: time.sleep(0.01); continue
            frame=cv2.resize(frame,(640,360))
            while not raw_q.empty():
                try: raw_q.get_nowait()
                except: break
            raw_q.put(frame)

    _fskip=[0]
    def face_worker():
        while not stop_evt.is_set():
            try: frame=raw_q.get(timeout=0.1)
            except: continue
            _fskip[0]+=1
            if _fskip[0]%3==0:
                proc=enhance_feed(frame)
                faces=face_model.get(proc)
            else:
                faces=[]
            tracks=face_tracker.update(faces,frame)
            while not face_res_q.empty():
                try: face_res_q.get_nowait()
                except: break
            face_res_q.put((frame.copy(),dict(tracks)))

    _wskip=[0]
    def weapon_worker():
        while not stop_evt.is_set():
            try: frame=raw_q.get(timeout=0.1)
            except: continue
            _wskip[0]+=1
            if _wskip[0]%3!=0: continue
            results=weapon_model(
                frame,conf=WEAPON_CONF,
                device=0,verbose=False,
                iou=0.3,agnostic_nms=True,
                max_det=5
            )[0]
            detections=[]
            for box in results.boxes:
                cls_id=int(box.cls[0]); conf=float(box.conf[0])
                bbox=box.xyxy[0].cpu().numpy()
                cls=WEAPON_CLASSES[cls_id] if cls_id<len(WEAPON_CLASSES) else "unknown"
                detections.append((bbox,cls,conf))
            tracks=weapon_tracker.update(detections,frame,face_tracks=last_face_tracks)
            while not weap_res_q.empty():
                try: weap_res_q.get_nowait()
                except: break
            weap_res_q.put((frame.copy(),dict(tracks)))

    t1=threading.Thread(target=camera_reader,daemon=True)
    t2=threading.Thread(target=face_worker,  daemon=True)
    t3=threading.Thread(target=weapon_worker,daemon=True)
    t1.start(); t2.start(); t3.start()

    last_face_frame=None; last_face_tracks={}
    last_weap_frame=None; last_weap_tracks={}
    alert_frame_count=0
    # ── NEW: CV skip counter ──────────────────────────────
    _cvskip=[0]

    while not stop.is_set():
        while not face_res_q.empty():
            try: last_face_frame,last_face_tracks=face_res_q.get_nowait()
            except: break
        while not weap_res_q.empty():
            try: last_weap_frame,last_weap_tracks=weap_res_q.get_nowait()
            except: break

        base=last_face_frame if last_face_frame is not None else last_weap_frame
        if base is None: time.sleep(0.001); continue

        display=enhance_feed(base)
        threats=0; unknowns=0
        fh, fw = display.shape[:2]

        for tid, track in last_weap_tracks.items():
            track["holder"] = find_holder(track["bbox"], last_face_tracks, fw, fh)

        for tid,track in last_face_tracks.items():
            draw_face(display,track)
            if track["name"]=="Unknown": unknowns+=1

        for tid,track in last_weap_tracks.items():
            draw_weapon(display,track)
            if track["confirmed"]: threats+=1

        if threats>0:
            overlay=display.copy()
            cv2.rectangle(overlay,(0,0),(display.shape[1],50),(0,0,200),-1)
            cv2.addWeighted(overlay,0.5,display,0.5,0,display)
            cv2.putText(display,f"THREAT CONFIRMED -- {threats} WEAPON(S)",
                (10,34),FONT,0.9,(255,255,255),2)

        if is_low_light(base):
            cv2.putText(display,"NIGHT",(10,display.shape[0]-12),FONT,0.5,(0,255,100),1)

        # ── NEW: Crowd + vehicle every 6th frame ──────────
        _cvskip[0]+=1
        if _cvskip[0]%6==0:
            try:
                display, crowd_count, vehicles, cv_alerts, crowd_alert = \
                    cv_detector.process(display)

                if crowd_alert and not _cv_alert_queue.full():
                    _cv_alert_queue.put({
                        "type" : "CROWD",
                        "frame": display.copy(),
                        "count": crowd_alert["count"],
                        "lat"  : GPS_LAT,
                        "lon"  : GPS_LON
                    })

                for a in cv_alerts:
                    if _cv_alert_queue.full(): break
                    if a["type"]=="PLATE_DETECTED":
                        _cv_alert_queue.put({
                            "type"   : "PLATE_DETECTED",
                            "frame"  : display.copy(),
                            "plate"  : a["plate"],
                            "vehicle": a["vehicle"],
                            "lat"    : GPS_LAT,
                            "lon"    : GPS_LON
                        })
                    elif a["type"]=="NO_PLATE":
                        _cv_alert_queue.put({
                            "type"   : "NO_PLATE",
                            "frame"  : display.copy(),
                            "vehicle": a["vehicle"],
                            "lat"    : GPS_LAT,
                            "lon"    : GPS_LON
                        })
            except Exception as e:
                print(f"[CV] Error: {e}")

        shared_state.set_frame(display)
        shared_state.set_detections(
            faces  =[{"name":t["name"],"score":t["score"]} for t in last_face_tracks.values()],
            weapons=[{"cls":t["cls"],"conf":t["conf"],"confirmed":t["confirmed"],"holder":t.get("holder","Unknown")} for t in last_weap_tracks.values()],
            threats=threats,unknowns=unknowns)

        alert_frame_count+=1
        if alert_frame_count%30==0:
            if not _alert_queue.full():
                _alert_queue.put((display.copy(),dict(last_face_tracks),dict(last_weap_tracks),GPS_LAT,GPS_LON))

        time.sleep(0.001)

    stop_evt.set()
    # The camera must not be released while a thread is still reading it.
    for t in (t1,t2,t3): t.join(timeout=10)
    cap.release()
    shared_state.clear()
    # End the alert threads, so the next start does not add a second pair.
    for q in (_alert_queue,_cv_alert_queue): q.put(None,timeout=10)
    print("[DONE] Detection stopped.")


if __name__=="__main__":
    run_combined()