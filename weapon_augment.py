# weapon_augment.py — All augmentations for weapon dataset

import cv2
import numpy as np
import random
import shutil
from pathlib import Path
from PIL import Image, ImageEnhance
from weapon_config import JPEG_QUALITY

_counter = {}

def _s(img, lbl, out_img_dir, out_lbl_dir, base, tag):
    _counter[base] = _counter.get(base, 0)
    n    = f"{base}_{_counter[base]:04d}_{tag}"
    cv2.imwrite(str(out_img_dir/f"{n}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    shutil.copy(str(lbl), str(out_lbl_dir/f"{n}.txt"))
    _counter[base] += 1

def _pil(img): return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
def _bgr(p):   return cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR)

# ── YOLO bbox transform helpers ──────────────────────────────
def load_labels(lbl_path):
    lines = []
    with open(str(lbl_path)) as f:
        for line in f:
            line = line.strip()
            if line: lines.append(line)
    return lines

def flip_labels_h(lines, W):
    out = []
    for l in lines:
        parts = l.split()
        cls,x,y,w,h = parts[0],float(parts[1]),float(parts[2]),float(parts[3]),float(parts[4])
        x = 1.0 - x
        out.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return out

def flip_labels_v(lines, H):
    out = []
    for l in lines:
        parts = l.split()
        cls,x,y,w,h = parts[0],float(parts[1]),float(parts[2]),float(parts[3]),float(parts[4])
        y = 1.0 - y
        out.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return out

def translate_labels(lines, tx_norm, ty_norm):
    out = []
    for l in lines:
        parts = l.split()
        cls,x,y,w,h = parts[0],float(parts[1]),float(parts[2]),float(parts[3]),float(parts[4])
        x = np.clip(x + tx_norm, 0, 1)
        y = np.clip(y + ty_norm, 0, 1)
        out.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return out

def scale_labels(lines, scale, img_w, img_h):
    out = []
    for l in lines:
        parts = l.split()
        cls,x,y,w,h = parts[0],float(parts[1]),float(parts[2]),float(parts[3]),float(parts[4])
        w = np.clip(w * scale, 0, 1)
        h = np.clip(h * scale, 0, 1)
        out.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return out

def write_labels(lines, path):
    with open(str(path), "w") as f:
        f.write("\n".join(lines))

def _sw(img, lines, out_img_dir, out_lbl_dir, base, tag):
    _counter[base] = _counter.get(base, 0)
    n = f"{base}_{_counter[base]:04d}_{tag}"
    cv2.imwrite(str(out_img_dir/f"{n}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    write_labels(lines, out_lbl_dir/f"{n}.txt")
    _counter[base] += 1

# ════════════════════════════════════════════════════════════
#  GEOMETRIC
# ════════════════════════════════════════════════════════════
def geo_augment(img, lines, out_img_dir, out_lbl_dir, base):
    h, w = img.shape[:2]

    # Rotation
    for ang in [-45,-30,-20,-10,-5,5,10,20,30,45]:
        M   = cv2.getRotationMatrix2D((w//2,h//2), ang, 1.0)
        rot = cv2.warpAffine(img, M, (w,h), borderMode=cv2.BORDER_REFLECT)
        _sw(rot, lines, out_img_dir, out_lbl_dir, base, f"rot{ang}")

    # Horizontal flip
    flipped = cv2.flip(img, 1)
    fl      = flip_labels_h(lines, w)
    _sw(flipped, fl, out_img_dir, out_lbl_dir, base, "hflip")

    # Vertical flip
    flippedv = cv2.flip(img, 0)
    flv      = flip_labels_v(lines, h)
    _sw(flippedv, flv, out_img_dir, out_lbl_dir, base, "vflip")

    # Translation
    for tx,ty in [(-30,0),(30,0),(0,-30),(0,30),(-20,-20),(20,20)]:
        M   = np.float32([[1,0,tx],[0,1,ty]])
        out = cv2.warpAffine(img, M, (w,h), borderMode=cv2.BORDER_REFLECT)
        tl  = translate_labels(lines, tx/w, ty/h)
        _sw(out, tl, out_img_dir, out_lbl_dir, base, f"trans{tx}_{ty}")

    # Scaling zoom in/out
    for sc in [0.6,0.75,0.85,1.15,1.25,1.4]:
        nw,nh  = int(w*sc), int(h*sc)
        scaled = cv2.resize(img,(nw,nh))
        sl     = scale_labels(lines, sc, w, h)
        if sc < 1:
            canvas    = np.zeros((h,w,3),dtype=np.uint8)
            ox,oy     = (w-nw)//2,(h-nh)//2
            canvas[oy:oy+nh,ox:ox+nw] = scaled
            _sw(canvas, sl, out_img_dir, out_lbl_dir, base, f"zoomout{int(sc*100)}")
        else:
            cx,cy = (nw-w)//2,(nh-h)//2
            _sw(scaled[cy:cy+h,cx:cx+w], sl, out_img_dir, out_lbl_dir, base, f"zoomin{int(sc*100)}")

    # Random crop
    for i in range(4):
        cx2 = random.randint(0,w//8)
        cy2 = random.randint(0,h//8)
        crop = img[cy2:h-cy2, cx2:w-cx2]
        crop = cv2.resize(crop,(w,h))
        _sw(crop, lines, out_img_dir, out_lbl_dir, base, f"rcrop{i}")

    # Center crop
    cx3,cy3   = w//8, h//8
    ccrop     = img[cy3:h-cy3, cx3:w-cx3]
    ccrop     = cv2.resize(ccrop,(w,h))
    _sw(ccrop, lines, out_img_dir, out_lbl_dir, base, "centercrop")

    # Resize variations
    for sz in [320,416,512,768]:
        resized = cv2.resize(img,(sz,sz))
        resized = cv2.resize(resized,(w,h))
        _sw(resized, lines, out_img_dir, out_lbl_dir, base, f"resize{sz}")

    # Shearing
    for sh in [-0.2,-0.1,0.1,0.2]:
        M   = np.float32([[1,sh,0],[0,1,0]])
        out = cv2.warpAffine(img, M, (w,h), borderMode=cv2.BORDER_REFLECT)
        _sw(out, lines, out_img_dir, out_lbl_dir, base, f"shear{int(sh*10)}")

    # Perspective transform
    for i in range(4):
        margin = random.randint(10,40)
        pts1   = np.float32([[0,0],[w,0],[0,h],[w,h]])
        pts2   = np.float32([
            [random.randint(0,margin), random.randint(0,margin)],
            [w-random.randint(0,margin), random.randint(0,margin)],
            [random.randint(0,margin), h-random.randint(0,margin)],
            [w-random.randint(0,margin), h-random.randint(0,margin)]
        ])
        M   = cv2.getPerspectiveTransform(pts1,pts2)
        out = cv2.warpPerspective(img,M,(w,h),borderMode=cv2.BORDER_REFLECT)
        _sw(out, lines, out_img_dir, out_lbl_dir, base, f"persp{i}")

    # Affine transform
    for i in range(3):
        pts1 = np.float32([[0,0],[w-1,0],[0,h-1]])
        pts2 = np.float32([
            [random.randint(0,20), random.randint(0,20)],
            [w-1-random.randint(0,20), random.randint(0,20)],
            [random.randint(0,20), h-1-random.randint(0,20)]
        ])
        M   = cv2.getAffineTransform(pts1,pts2)
        out = cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT)
        _sw(out, lines, out_img_dir, out_lbl_dir, base, f"affine{i}")

# ════════════════════════════════════════════════════════════
#  PHOTOMETRIC
# ════════════════════════════════════════════════════════════
def photo_augment(img, lines, out_img_dir, out_lbl_dir, base):
    p = _pil(img)

    for b in [0.4,0.6,0.8,1.2,1.5,1.8,2.0]:
        _sw(_bgr(ImageEnhance.Brightness(p).enhance(b)),
            lines, out_img_dir, out_lbl_dir, base, f"bright{int(b*10)}")

    for c in [0.4,0.7,1.3,1.7,2.2]:
        _sw(_bgr(ImageEnhance.Contrast(p).enhance(c)),
            lines, out_img_dir, out_lbl_dir, base, f"contrast{int(c*10)}")

    for s in [0.0,0.5,1.5,2.0,2.5]:
        _sw(_bgr(ImageEnhance.Color(p).enhance(s)),
            lines, out_img_dir, out_lbl_dir, base, f"sat{int(s*10)}")

    for sh in [0.0,0.5,2.0,3.0]:
        _sw(_bgr(ImageEnhance.Sharpness(p).enhance(sh)),
            lines, out_img_dir, out_lbl_dir, base, f"sharp{int(sh*10)}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    _sw(gray3, lines, out_img_dir, out_lbl_dir, base, "gray")

    for g in [0.4,0.6,0.8,1.2,1.5,2.0,2.5]:
        lut = np.array([((i/255.0)**(1.0/g))*255 for i in range(256)], dtype=np.uint8)
        _sw(cv2.LUT(img,lut), lines, out_img_dir, out_lbl_dir, base, f"gamma{int(g*10)}")

    for i in range(5):
        jit = img.copy().astype(np.float32)
        jit[:,:,0] *= random.uniform(0.7,1.3)
        jit[:,:,1] *= random.uniform(0.7,1.3)
        jit[:,:,2] *= random.uniform(0.7,1.3)
        _sw(np.clip(jit,0,255).astype(np.uint8),
            lines, out_img_dir, out_lbl_dir, base, f"jitter{i}")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    for hsh in [-40,-20,20,40]:
        h2 = hsv.copy(); h2[:,:,0]=(h2[:,:,0]+hsh)%180
        _sw(cv2.cvtColor(h2.astype(np.uint8),cv2.COLOR_HSV2BGR),
            lines, out_img_dir, out_lbl_dir, base, f"hue{hsh}")

    # Channel shuffle
    for i in range(3):
        ch = [0,1,2]; random.shuffle(ch)
        shuffled = img[:,:,ch]
        _sw(shuffled, lines, out_img_dir, out_lbl_dir, base, f"chshuffle{i}")

    # CLAHE
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l,a,b2 = cv2.split(lab)
    cl  = cv2.createCLAHE(clipLimit=2.5,tileGridSize=(8,8))
    l   = cl.apply(l)
    _sw(cv2.cvtColor(cv2.merge([l,a,b2]),cv2.COLOR_LAB2BGR),
        lines, out_img_dir, out_lbl_dir, base, "clahe")

    # Histogram equalization
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:,:,0] = cv2.equalizeHist(ycrcb[:,:,0])
    _sw(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR),
        lines, out_img_dir, out_lbl_dir, base, "histeq")

# ════════════════════════════════════════════════════════════
#  NOISE & BLUR
# ════════════════════════════════════════════════════════════
def noise_augment(img, lines, out_img_dir, out_lbl_dir, base):
    h, w = img.shape[:2]

    for sigma in [5,10,20,35,50]:
        noise = np.random.normal(0,sigma,img.shape).astype(np.float32)
        _sw(np.clip(img.astype(np.float32)+noise,0,255).astype(np.uint8),
            lines, out_img_dir, out_lbl_dir, base, f"gnoise{sigma}")

    for ratio in [0.01,0.03,0.05,0.08]:
        sp  = img.copy()
        num = int(ratio*h*w)
        ys  = np.random.randint(0,h,num)
        xs  = np.random.randint(0,w,num)
        sp[ys[:num//2],xs[:num//2]] = 255
        sp[ys[num//2:],xs[num//2:]] = 0
        _sw(sp, lines, out_img_dir, out_lbl_dir, base, f"sp{int(ratio*100)}")

    for i in range(3):
        speckle = np.random.randn(*img.shape).astype(np.float32)*0.15
        _sw(np.clip(img+img*speckle,0,255).astype(np.uint8),
            lines, out_img_dir, out_lbl_dir, base, f"speckle{i}")

    for k in [3,5,7,11,15]:
        _sw(cv2.GaussianBlur(img,(k,k),0),
            lines, out_img_dir, out_lbl_dir, base, f"gblur{k}")

    for sz in [5,10,15,20]:
        kH = np.zeros((sz,sz)); kH[sz//2,:]=1.0/sz
        _sw(cv2.filter2D(img,-1,kH), lines, out_img_dir, out_lbl_dir, base, f"mblurH{sz}")
        kV = np.zeros((sz,sz)); kV[:,sz//2]=1.0/sz
        _sw(cv2.filter2D(img,-1,kV), lines, out_img_dir, out_lbl_dir, base, f"mblurV{sz}")
        kD = np.eye(sz)/sz
        _sw(cv2.filter2D(img,-1,kD), lines, out_img_dir, out_lbl_dir, base, f"mblurD{sz}")

    for k in [3,5,7]:
        _sw(cv2.medianBlur(img,k),
            lines, out_img_dir, out_lbl_dir, base, f"medblur{k}")

    # Defocus blur
    for r in [3,5,7]:
        kernel = np.zeros((2*r+1,2*r+1))
        cv2.circle(kernel,(r,r),r,1,-1)
        kernel = kernel/kernel.sum()
        _sw(cv2.filter2D(img,-1,kernel),
            lines, out_img_dir, out_lbl_dir, base, f"defocus{r}")

    for q in [5,10,20,40]:
        _,enc = cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,q])
        _sw(cv2.imdecode(enc,cv2.IMREAD_COLOR),
            lines, out_img_dir, out_lbl_dir, base, f"jpeg{q}")

# ════════════════════════════════════════════════════════════
#  OCCLUSION
# ════════════════════════════════════════════════════════════
def occlude_augment(img, lines, out_img_dir, out_lbl_dir, base):
    h, w = img.shape[:2]

    # Cutout
    for i in range(5):
        co = img.copy()
        rx,ry   = random.randint(0,w-40), random.randint(0,h-40)
        rw2,rh2 = random.randint(20,w//4), random.randint(20,h//4)
        co[ry:ry+rh2,rx:rx+rw2] = 0
        _sw(co, lines, out_img_dir, out_lbl_dir, base, f"cutout{i}")

    # Random erasing
    for i in range(5):
        er = img.copy()
        rx,ry   = random.randint(0,w-30), random.randint(0,h-30)
        rw2,rh2 = random.randint(20,w//3), random.randint(20,h//3)
        er[ry:ry+rh2,rx:rx+rw2] = random.randint(0,255)
        _sw(er, lines, out_img_dir, out_lbl_dir, base, f"erase{i}")

    # Hide and seek
    for i in range(3):
        hs   = img.copy()
        grid = random.randint(3,6)
        gh,gw = h//grid, w//grid
        for gy in range(0,h,gh):
            for gx in range(0,w,gw):
                if random.random() > 0.5:
                    hs[gy:gy+gh,gx:gx+gw] = 0
        _sw(hs, lines, out_img_dir, out_lbl_dir, base, f"hideseek{i}")

    # GridMask
    gm   = img.copy()
    step = 32
    for gy in range(0,h,step):
        for gx in range(0,w,step):
            gm[gy:gy+16,gx:gx+16] = 0
    _sw(gm, lines, out_img_dir, out_lbl_dir, base, "gridmask")

    # Coarse dropout
    for i in range(4):
        cd = img.copy()
        for _ in range(random.randint(5,15)):
            cx2,cy2 = random.randint(0,w-20),random.randint(0,h-20)
            cs = random.randint(10,30)
            cd[cy2:cy2+cs,cx2:cx2+cs] = 0
        _sw(cd, lines, out_img_dir, out_lbl_dir, base, f"coarsedrop{i}")

    # Partial occlusion — simulate hand/body covering weapon
    for i in range(4):
        po = img.copy()
        ox,oy   = random.randint(0,w//2), random.randint(0,h//2)
        ow2,oh2 = random.randint(w//6,w//3), random.randint(h//6,h//3)
        color   = [random.randint(50,200) for _ in range(3)]
        po[oy:oy+oh2,ox:ox+ow2] = color
        _sw(po, lines, out_img_dir, out_lbl_dir, base, f"partocclude{i}")

# ════════════════════════════════════════════════════════════
#  MIXING BASED
# ════════════════════════════════════════════════════════════
def mixing_augment(img, lines, all_imgs, all_lines, out_img_dir, out_lbl_dir, base):
    h, w = img.shape[:2]

    # MixUp
    for i in range(3):
        idx     = random.randint(0, len(all_imgs)-1)
        img2    = cv2.resize(cv2.imread(str(all_imgs[idx])),(w,h))
        alpha   = random.uniform(0.3,0.7)
        mixed   = cv2.addWeighted(img, alpha, img2, 1-alpha, 0)
        mixed_l = lines + all_lines[idx]
        _sw(mixed, mixed_l, out_img_dir, out_lbl_dir, base, f"mixup{i}")

    # CutMix
    for i in range(3):
        idx  = random.randint(0, len(all_imgs)-1)
        img2 = cv2.resize(cv2.imread(str(all_imgs[idx])),(w,h))
        cm   = img.copy()
        cx2,cy2 = random.randint(0,w//2), random.randint(0,h//2)
        cw2,ch2 = random.randint(w//6,w//2), random.randint(h//6,h//2)
        cm[cy2:cy2+ch2,cx2:cx2+cw2] = img2[cy2:cy2+ch2,cx2:cx2+cw2]
        cm_l = lines + all_lines[idx]
        _sw(cm, cm_l, out_img_dir, out_lbl_dir, base, f"cutmix{i}")

    # Mosaic — 4 images in grid
    for i in range(3):
        idxs    = random.sample(range(len(all_imgs)), min(3,len(all_imgs)))
        imgs    = [img] + [cv2.resize(cv2.imread(str(all_imgs[j])),(w//2,h//2)) for j in idxs]
        top     = np.hstack([cv2.resize(imgs[0],(w//2,h//2)),
                              cv2.resize(imgs[1],(w//2,h//2)) if len(imgs)>1 else np.zeros((h//2,w//2,3),dtype=np.uint8)])
        bot     = np.hstack([cv2.resize(imgs[2],(w//2,h//2)) if len(imgs)>2 else np.zeros((h//2,w//2,3),dtype=np.uint8),
                              cv2.resize(imgs[3],(w//2,h//2)) if len(imgs)>3 else np.zeros((h//2,w//2,3),dtype=np.uint8)])
        mosaic  = np.vstack([top,bot])
        mosaic  = cv2.resize(mosaic,(w,h))
        _sw(mosaic, lines, out_img_dir, out_lbl_dir, base, f"mosaic{i}")

# ════════════════════════════════════════════════════════════
#  WEATHER
# ════════════════════════════════════════════════════════════
def weather_augment(img, lines, out_img_dir, out_lbl_dir, base):
    h, w = img.shape[:2]

    # Fog
    for intensity in [0.3,0.5,0.7]:
        fog = img.astype(np.float32)
        fog = fog+(255-fog)*intensity
        _sw(np.clip(fog,0,255).astype(np.uint8),
            lines, out_img_dir, out_lbl_dir, base, f"fog{int(intensity*10)}")

    # Rain
    for i in range(3):
        rain = img.copy()
        for _ in range(random.randint(200,500)):
            rx,ry = random.randint(0,w-1),random.randint(0,h-20)
            cv2.line(rain,(rx,ry),(rx+2,ry+random.randint(10,25)),(200,200,200),1)
        _sw(rain, lines, out_img_dir, out_lbl_dir, base, f"rain{i}")

    # Snow
    for i in range(2):
        snow = img.copy()
        for _ in range(random.randint(300,600)):
            sx,sy = random.randint(0,w-1),random.randint(0,h-1)
            r     = random.randint(1,3)
            cv2.circle(snow,(sx,sy),r,(255,255,255),-1)
        _sw(snow, lines, out_img_dir, out_lbl_dir, base, f"snow{i}")

    # Shadow
    for i in range(3):
        sh  = img.copy().astype(np.float32)
        sx  = random.randint(w//4,3*w//4)
        sh[:,:sx] *= random.uniform(0.3,0.6)
        _sw(np.clip(sh,0,255).astype(np.uint8),
            lines, out_img_dir, out_lbl_dir, base, f"shadow{i}")

    # Sun glare
    for i in range(2):
        glare = img.copy().astype(np.float32)
        gx2,gy2 = random.randint(w//4,3*w//4),random.randint(0,h//3)
        Y,X  = np.ogrid[:h,:w]
        dist = np.sqrt((X-gx2)**2+(Y-gy2)**2)
        mask = np.clip(1-dist/120,0,1)
        for c in range(3):
            glare[:,:,c] = np.clip(glare[:,:,c]+mask*200,0,255)
        _sw(glare.astype(np.uint8),
            lines, out_img_dir, out_lbl_dir, base, f"glare{i}")

# ════════════════════════════════════════════════════════════
#  DOMAIN SPECIFIC
# ════════════════════════════════════════════════════════════
def domain_augment(img, lines, out_img_dir, out_lbl_dir, base):
    h, w = img.shape[:2]

    # Low light / night simulation
    for factor in [0.1,0.2,0.3,0.4]:
        dark = (img.astype(np.float32)*factor).astype(np.uint8)
        _sw(dark, lines, out_img_dir, out_lbl_dir, base, f"night{int(factor*10)}")

    # CCTV noise simulation
    for i in range(4):
        cctv = img.copy()
        noise = np.random.normal(0,random.uniform(10,40),cctv.shape).astype(np.float32)
        cctv  = np.clip(cctv.astype(np.float32)+noise,0,255).astype(np.uint8)
        cctv  = cv2.resize(cv2.resize(cctv,(w//2,h//2)),(w,h))
        _sw(cctv, lines, out_img_dir, out_lbl_dir, base, f"cctv{i}")

    # Scale variation far/near
    for factor in [2,3,4,6,8]:
        small = cv2.resize(img,(max(1,w//factor),max(1,h//factor)))
        canvas = np.zeros_like(img)
        oh,ow  = small.shape[:2]
        canvas[:oh,:ow] = small
        _sw(canvas, lines, out_img_dir, out_lbl_dir, base, f"farscale{factor}x")

    # Motion simulation
    for sz in [10,15,20,25]:
        kH = np.zeros((sz,sz)); kH[sz//2,:]=1.0/sz
        _sw(cv2.filter2D(img,-1,kH), lines, out_img_dir, out_lbl_dir, base, f"motion{sz}")

    # Camera angle variation
    for i in range(4):
        ang  = random.uniform(-25,25)
        M    = cv2.getRotationMatrix2D((w//2,h//2),ang,1.0)
        out  = cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT)
        _sw(out, lines, out_img_dir, out_lbl_dir, base, f"camangle{i}")

    # Drone vibration combo
    for i in range(8):
        d   = img.copy()
        M   = cv2.getRotationMatrix2D((w//2,h//2),random.uniform(-15,15),1.0)
        d   = cv2.warpAffine(d,M,(w,h),borderMode=cv2.BORDER_REFLECT)
        k   = random.choice([3,5,7])
        d   = cv2.GaussianBlur(d,(k,k),0)
        n2  = np.random.normal(0,random.uniform(5,25),d.shape).astype(np.float32)
        d   = np.clip(d.astype(np.float32)+n2,0,255).astype(np.uint8)
        _sw(d, lines, out_img_dir, out_lbl_dir, base, f"dronevib{i}")

# ════════════════════════════════════════════════════════════
#  MASTER RUNNER
# ════════════════════════════════════════════════════════════
def run_all_weapon_augmentations(img_path, lbl_path, out_img_dir, out_lbl_dir,
                                  all_imgs, all_lines):
    img   = cv2.imread(str(img_path))
    if img is None:
        print(f"[SKIP] Cannot read {img_path}")
        return 0
    lines = load_labels(lbl_path)
    base  = Path(img_path).stem
    global _counter
    _counter[base] = 0

    geo_augment    (img, lines, out_img_dir, out_lbl_dir, base)
    photo_augment  (img, lines, out_img_dir, out_lbl_dir, base)
    noise_augment  (img, lines, out_img_dir, out_lbl_dir, base)
    occlude_augment(img, lines, out_img_dir, out_lbl_dir, base)
    mixing_augment (img, lines, all_imgs, all_lines, out_img_dir, out_lbl_dir, base)
    weather_augment(img, lines, out_img_dir, out_lbl_dir, base)
    domain_augment (img, lines, out_img_dir, out_lbl_dir, base)

    total = _counter.get(base,0)
    print(f"  [AUG] {base} → {total} images")
    return total