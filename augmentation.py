import cv2
import numpy as np
from PIL import Image, ImageEnhance
import random
from pathlib import Path
from config import JPEG_QUALITY

_counter = {}

def _save(img, aug_dir, base, tag):
    _counter[base] = _counter.get(base, 0)
    path = Path(aug_dir) / f"{base}_{_counter[base]:04d}_{tag}.jpg"
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    _counter[base] += 1

def _pil(img): return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
def _bgr(p):   return cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)

def geo_augment(img, aug_dir, base):
    h, w = img.shape[:2]
    for ang in [-45,-30,-20,-10,-5,5,10,20,30,45]:
        M = cv2.getRotationMatrix2D((w//2,h//2), ang, 1.0)
        _save(cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT), aug_dir, base, f"rot{ang}")
    _save(cv2.flip(img,1), aug_dir, base, "hflip")
    _save(cv2.flip(img,0), aug_dir, base, "vflip")
    for sc in [0.6,0.75,0.85,1.15,1.25,1.4]:
        nw,nh = int(w*sc),int(h*sc)
        scaled = cv2.resize(img,(nw,nh))
        if sc < 1:
            canvas = np.zeros((h,w,3),dtype=np.uint8)
            ox,oy = (w-nw)//2,(h-nh)//2
            canvas[oy:oy+nh,ox:ox+nw] = scaled
            _save(canvas, aug_dir, base, f"zoomout{int(sc*100)}")
        else:
            cx,cy = (nw-w)//2,(nh-h)//2
            _save(scaled[cy:cy+h,cx:cx+w], aug_dir, base, f"zoomin{int(sc*100)}")
    for tx,ty in [(-30,0),(30,0),(0,-30),(0,30),(-20,-20),(20,20),(-20,20),(20,-20)]:
        M = np.float32([[1,0,tx],[0,1,ty]])
        _save(cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT), aug_dir, base, f"trans{tx}_{ty}")
    for sh in [-0.2,-0.1,0.1,0.2]:
        M = np.float32([[1,sh,0],[0,1,0]])
        _save(cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT), aug_dir, base, f"shear{int(sh*10)}")
    for i in range(5):
        cx = random.randint(0,w//6)
        cy = random.randint(0,h//6)
        crop = img[cy:h-cy,cx:w-cx]
        _save(cv2.resize(crop,(w,h)), aug_dir, base, f"rcrop{i}")
    for pad in [10,20,30]:
        padded = cv2.copyMakeBorder(img,pad,pad,pad,pad,cv2.BORDER_REFLECT)
        _save(cv2.resize(padded,(w,h)), aug_dir, base, f"pad{pad}")

def photo_augment(img, aug_dir, base):
    p = _pil(img)
    for b in [0.4,0.6,0.8,1.2,1.5,1.8,2.0]:
        _save(_bgr(ImageEnhance.Brightness(p).enhance(b)), aug_dir, base, f"bright{int(b*10)}")
    for c in [0.4,0.7,1.3,1.7,2.2]:
        _save(_bgr(ImageEnhance.Contrast(p).enhance(c)), aug_dir, base, f"contrast{int(c*10)}")
    for s in [0.0,0.5,1.5,2.0,2.5]:
        _save(_bgr(ImageEnhance.Color(p).enhance(s)), aug_dir, base, f"sat{int(s*10)}")
    for sh in [0.0,0.5,2.0,3.0]:
        _save(_bgr(ImageEnhance.Sharpness(p).enhance(sh)), aug_dir, base, f"sharp{int(sh*10)}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _save(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), aug_dir, base, "gray")
    for g in [0.4,0.6,0.8,1.2,1.5,2.0,2.5]:
        lut = np.array([((i/255.0)**(1.0/g))*255 for i in range(256)], dtype=np.uint8)
        _save(cv2.LUT(img,lut), aug_dir, base, f"gamma{int(g*10)}")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    for hsh in [-40,-20,20,40]:
        h2 = hsv.copy()
        h2[:,:,0] = (h2[:,:,0]+hsh) % 180
        _save(cv2.cvtColor(h2.astype(np.uint8), cv2.COLOR_HSV2BGR), aug_dir, base, f"hue{hsh}")
    for i in range(5):
        jit = img.copy().astype(np.float32)
        jit[:,:,0] *= random.uniform(0.7,1.3)
        jit[:,:,1] *= random.uniform(0.7,1.3)
        jit[:,:,2] *= random.uniform(0.7,1.3)
        _save(np.clip(jit,0,255).astype(np.uint8), aug_dir, base, f"jitter{i}")

def noise_augment(img, aug_dir, base):
    h, w = img.shape[:2]
    for sigma in [5,10,20,35,50]:
        noise = np.random.normal(0,sigma,img.shape).astype(np.float32)
        _save(np.clip(img.astype(np.float32)+noise,0,255).astype(np.uint8), aug_dir, base, f"gnoise{sigma}")
    for ratio in [0.01,0.03,0.05,0.08]:
        sp = img.copy()
        num = int(ratio*h*w)
        ys = np.random.randint(0,h,num)
        xs = np.random.randint(0,w,num)
        sp[ys[:num//2],xs[:num//2]] = 255
        sp[ys[num//2:],xs[num//2:]] = 0
        _save(sp, aug_dir, base, f"sp{int(ratio*100)}")
    for i in range(3):
        speckle = np.random.randn(*img.shape).astype(np.float32)*0.15
        _save(np.clip(img+img*speckle,0,255).astype(np.uint8), aug_dir, base, f"speckle{i}")
    for k in [3,5,7,11,15]:
        _save(cv2.GaussianBlur(img,(k,k),0), aug_dir, base, f"gblur{k}")
    for sz in [5,10,15,20]:
        kH = np.zeros((sz,sz)); kH[sz//2,:] = 1.0/sz
        _save(cv2.filter2D(img,-1,kH), aug_dir, base, f"mblurH{sz}")
        kV = np.zeros((sz,sz)); kV[:,sz//2] = 1.0/sz
        _save(cv2.filter2D(img,-1,kV), aug_dir, base, f"mblurV{sz}")
        kD = np.eye(sz)/sz
        _save(cv2.filter2D(img,-1,kD), aug_dir, base, f"mblurD{sz}")
    for k in [3,5,7]:
        _save(cv2.medianBlur(img,k), aug_dir, base, f"medblur{k}")

def occlude_augment(img, aug_dir, base):
    h, w = img.shape[:2]
    for i in range(5):
        er = img.copy()
        rx,ry = random.randint(0,w-30),random.randint(0,h-30)
        rw,rh = random.randint(20,w//3),random.randint(20,h//3)
        er[ry:ry+rh,rx:rx+rw] = random.randint(0,255)
        _save(er, aug_dir, base, f"erase{i}")
    for i in range(4):
        co = img.copy()
        for _ in range(random.randint(2,5)):
            cx,cy = random.randint(0,w-20),random.randint(0,h-20)
            cs = random.randint(10,40)
            co[cy:cy+cs,cx:cx+cs] = 0
        _save(co, aug_dir, base, f"cutout{i}")
    gm = img.copy()
    for gy in range(0,h,28):
        for gx in range(0,w,28):
            gm[gy:gy+14,gx:gx+14] = 0
    _save(gm, aug_dir, base, "gridmask")
    sg = img.copy()
    sg[h//4:h//2,:] = (sg[h//4:h//2,:]*0.15).astype(np.uint8)
    _save(sg, aug_dir, base, "sunglasses")
    mk = img.copy()
    mk[h//2:,:] = [200,200,200]
    _save(mk, aug_dir, base, "mask")
    sc = img.copy()
    sc[:h//3,:] = [180,100,60]
    _save(sc, aug_dir, base, "scarf")

def weather_augment(img, aug_dir, base):
    h, w = img.shape[:2]
    for i in range(4):
        sh = img.copy().astype(np.float32)
        sx = random.randint(w//4,3*w//4)
        sh[:,:sx] *= random.uniform(0.3,0.6)
        _save(np.clip(sh,0,255).astype(np.uint8), aug_dir, base, f"shadow{i}")
    for intensity in [0.3,0.5,0.7]:
        fog = img.astype(np.float32)
        fog = fog+(255-fog)*intensity
        _save(np.clip(fog,0,255).astype(np.uint8), aug_dir, base, f"fog{int(intensity*10)}")
    for i in range(3):
        rain = img.copy()
        for _ in range(random.randint(150,400)):
            rx,ry = random.randint(0,w-1),random.randint(0,h-20)
            cv2.line(rain,(rx,ry),(rx+2,ry+random.randint(10,25)),(200,200,200),1)
        _save(rain, aug_dir, base, f"rain{i}")
    for i in range(2):
        glare = img.copy().astype(np.float32)
        gx,gy = random.randint(w//4,3*w//4),random.randint(0,h//3)
        Y,X = np.ogrid[:h,:w]
        dist = np.sqrt((X-gx)**2+(Y-gy)**2)
        mask = np.clip(1-dist/120,0,1)
        for c in range(3):
            glare[:,:,c] = np.clip(glare[:,:,c]+mask*200,0,255)
        _save(glare.astype(np.uint8), aug_dir, base, f"glare{i}")

def quality_augment(img, aug_dir, base):
    h, w = img.shape[:2]
    for factor in [2,4,6,8]:
        small = cv2.resize(img,(max(1,w//factor),max(1,h//factor)))
        _save(cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR), aug_dir, base, f"lowres{factor}x")
    for q in [5,10,20,40]:
        _,enc = cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,q])
        _save(cv2.imdecode(enc,cv2.IMREAD_COLOR), aug_dir, base, f"jpeg{q}")
    for px in [4,8,16]:
        temp = cv2.resize(img,(w//px,h//px),interpolation=cv2.INTER_NEAREST)
        _save(cv2.resize(temp,(w,h),interpolation=cv2.INTER_NEAREST), aug_dir, base, f"pixel{px}")

def face_augment(img, aug_dir, base):
    h, w = img.shape[:2]
    for i in range(5):
        ycrcb = cv2.cvtColor(img,cv2.COLOR_BGR2YCrCb).astype(np.float32)
        ycrcb[:,:,1] += random.uniform(-20,20)
        ycrcb[:,:,2] += random.uniform(-20,20)
        _save(cv2.cvtColor(np.clip(ycrcb,0,255).astype(np.uint8),cv2.COLOR_YCrCb2BGR), aug_dir, base, f"skin{i}")
    for tilt in [-0.15,-0.1,0.1,0.15,-0.2,0.2]:
        pts1 = np.float32([[0,0],[w,0],[0,h],[w,h]])
        pts2 = np.float32([[tilt*w,0],[w-tilt*w,0],[0,h],[w,h]])
        M = cv2.getPerspectiveTransform(pts1,pts2)
        _save(cv2.warpPerspective(img,M,(w,h),borderMode=cv2.BORDER_REFLECT), aug_dir, base, f"pose{int(tilt*10)}")
    for i in range(5):
        ox,oy = random.randint(-20,20),random.randint(-20,20)
        M = np.float32([[1,0,ox],[0,1,oy]])
        _save(cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT), aug_dir, base, f"misalign{i}")
    for i in range(5):
        ang = random.uniform(-10,10)
        sc = random.uniform(0.9,1.1)
        M = cv2.getRotationMatrix2D((w//2,h//2),ang,sc)
        _save(cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT), aug_dir, base, f"align{i}")
    for i in range(10):
        d = img.copy()
        M = cv2.getRotationMatrix2D((w//2,h//2),random.uniform(-20,20),1.0)
        d = cv2.warpAffine(d,M,(w,h),borderMode=cv2.BORDER_REFLECT)
        k = random.choice([3,5,7])
        d = cv2.GaussianBlur(d,(k,k),0)
        noise = np.random.normal(0,random.uniform(5,30),d.shape).astype(np.float32)
        d = np.clip(d.astype(np.float32)+noise,0,255).astype(np.uint8)
        p = Image.fromarray(cv2.cvtColor(d,cv2.COLOR_BGR2RGB))
        d = cv2.cvtColor(np.array(ImageEnhance.Brightness(p).enhance(random.uniform(0.6,1.4))),cv2.COLOR_RGB2BGR)
        _save(d, aug_dir, base, f"dronecombo{i}")

def run_all_augmentations(img_bgr, aug_dir, base_name):
    global _counter
    _counter[base_name] = 0
    geo_augment(img_bgr, aug_dir, base_name)
    photo_augment(img_bgr, aug_dir, base_name)
    noise_augment(img_bgr, aug_dir, base_name)
    occlude_augment(img_bgr, aug_dir, base_name)
    weather_augment(img_bgr, aug_dir, base_name)
    quality_augment(img_bgr, aug_dir, base_name)
    face_augment(img_bgr, aug_dir, base_name)
    total = _counter.get(base_name, 0)
    print(f"  [AUG] {base_name} → {total} images")
    return total