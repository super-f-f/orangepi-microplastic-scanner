"""按基线掩膜候选裁出原始局部图，供人工核验；不自动判真伪。"""
from pathlib import Path
import csv, cv2, numpy as np
ROOT=Path(__file__).resolve().parents[2]
base=ROOT/'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描/第二组/2026-12-01_流程复现与纤维复核'
out=ROOT/'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描/第二组/2026-12-01_流程复现与纤维复核/06_纤维原图复核'
out.mkdir(parents=True,exist_ok=True)
img=cv2.imdecode(np.fromfile(ROOT/'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描/第二组/04_拼接/总拼接_去重.png',np.uint8),cv2.IMREAD_COLOR)
if img is None: raise RuntimeError('总拼接图读取失败')
mask=cv2.imdecode(np.fromfile(base/'02_总图/重建_掩膜.png',np.uint8),cv2.IMREAD_GRAYSCALE)
if mask is None: raise RuntimeError('掩膜读取失败')
rows=list(csv.DictReader((base/'04_表格/重建_目标表.csv').open(encoding='utf-8-sig')))
fields=['id','code','cat','cx_px','cy_px','area_px','long_um','aspect','n_boxes','人工复核','备注']
with (out/'纤维候选复核表.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in rows:
  if r['cat']!='纤维':continue
  x,y=int(float(r['x_px'])),int(float(r['y_px'])); ww,hh=int(float(r['w_px'])),int(float(r['h_px']))
  pad=max(100,int(max(ww,hh)*.35)); x0=max(0,x-pad);y0=max(0,y-pad);x1=min(img.shape[1],x+ww+pad);y1=min(img.shape[0],y+hh+pad)
  src=img[y0:y1,x0:x1].copy(); m=mask[y0:y1,x0:x1]>0
  overlay=src.copy(); overlay[m]=(.6*overlay[m]+.4*np.array([0,255,255])).astype(np.uint8)
  cv2.rectangle(overlay,(x-x0,y-y0),(x+ww-x0,y+hh-y0),(0,0,255),2)
  scale=min(1.0,1200/max(overlay.shape[:2])); overlay=cv2.resize(overlay,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else overlay
  p=out/f"{r['code']}_id{r['id']}.jpg"
  ok,enc=cv2.imencode('.jpg',overlay,[cv2.IMWRITE_JPEG_QUALITY,95]);
  if not ok: raise RuntimeError(f'编码失败 {p}')
  enc.tofile(p)
  w.writerow({k:r.get(k,'') for k in fields})
print(f'完成：输出36张候选局部图和复核表；图片是总拼接坐标裁剪，掩膜黄色、候选框红色；需人工对照原帧。目录：{out}')
