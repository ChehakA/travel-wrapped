"""One-time setup: downloads map data, builds the two globe textures (night and daylight), compiles globe.c."""
import json,os,io,tarfile,subprocess,urllib.request,cv2,numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)));os.makedirs('build/map',exist_ok=True)
NE='https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/'
def get(u): return urllib.request.urlopen(u,timeout=120).read()
for n in ('ne_10m_land','ne_10m_lakes','ne_50m_admin_1_states_provinces_lines','ne_50m_admin_0_boundary_lines_land'):
    if not os.path.exists(f'build/map/{n}.json'): print('download',n);d=get(NE+n+'.geojson');open(f'build/map/{n}.json','wb').write(d)
if not os.path.exists('build/map/earth-night.jpg'):
    print('download earth images')
    z=tarfile.open(fileobj=io.BytesIO(get('https://registry.npmjs.org/three-globe/-/three-globe-2.45.7.tgz')))
    for n in ('earth-blue-marble.jpg','earth-night.jpg'): open('build/map/'+n,'wb').write(z.extractfile('package/example/img/'+n).read())
W,H=16384,8192
def rings(g):
    t,c=g['type'],g['coordinates']
    if t=='Polygon': return [c]
    if t=='MultiPolygon': return c
    if t=='LineString': return [[c]]
    if t=='MultiLineString': return [[x] for x in c]
def px(r):
    a=np.array([p[:2] for p in r],float)
    return np.stack([(a[:,0]+180)/360*W*16,(90-a[:,1])/180*H*16],1).round().astype(np.int32)
def feats(f): return [p for x in json.load(open('build/map/'+f+'.json'))['features'] if x['geometry'] for p in rings(x['geometry'])]
land=np.zeros((H,W),np.uint8); coast=np.zeros((H,W),np.uint8); bord=np.zeros((H,W),np.uint8)
for p in feats('ne_10m_land'):
    q=[px(r) for r in p]; cv2.fillPoly(land,q,255,cv2.LINE_AA,4); cv2.polylines(coast,q,True,255,1,cv2.LINE_AA,4)
for p in feats('ne_10m_lakes'):
    q=[px(r) for r in p]; cv2.fillPoly(land,q,0,cv2.LINE_AA,4)
    if np.ptp(q[0],0).max()>16*25: cv2.polylines(coast,q,True,255,1,cv2.LINE_AA,4)
for f,v in(('ne_50m_admin_1_states_provinces_lines',120),('ne_50m_admin_0_boundary_lines_land',220)):
    for p in feats(f): cv2.polylines(bord,[px(r) for r in p],False,v,2,cv2.LINE_AA,4)
I='build/map/'
# ---- night: dark land, city lights
bm=cv2.cvtColor(cv2.imread(I+'earth-blue-marble.jpg'),cv2.COLOR_BGR2GRAY)
ng=cv2.cvtColor(cv2.imread(I+'earth-night.jpg'),cv2.COLOR_BGR2GRAY)
out=np.empty((H,W,3),np.uint8); S=512
bm=cv2.resize(bm,(W,H),interpolation=cv2.INTER_CUBIC); ng=cv2.resize(ng,(W,H),interpolation=cv2.INTER_CUBIC)
for y in range(0,H,S):
    s=slice(y,y+S); m=land[s,:,None]/np.float32(255); b=bm[s,:,None]/np.float32(255); n=ng[s,:,None]/np.float32(255)
    L=np.float32([40,38,31])*(.62+1.15*b); O=np.float32([50,30,15])*(.85+.9*b)
    c=O*(1-m)+L*m
    c+=np.clip(n-.22,0,1)*m*np.float32([95,165,215])
    c+=bord[s,:,None]/255.*np.float32([26,24,20])+coast[s,:,None]/255.*np.float32([52,44,30])
    out[s]=np.clip(c,0,255)
for k in range(5):
    np.save(f'build/t{k}.npy',out)
    out=cv2.resize(out,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
# ---- daylight: satellite colours, blue oceans
bm=cv2.imread(I+'earth-blue-marble.jpg').astype(np.float32)/255
lum=bm.mean(2,keepdims=True);bm=lum+(bm-lum)*1.12;bm=np.clip(bm,0,1)**.72*1.12
bm=cv2.resize((np.clip(bm,0,1)*255).astype(np.uint8),(W,H),interpolation=cv2.INTER_CUBIC)
small=cv2.resize(land,(4096,2048),interpolation=cv2.INTER_AREA)
shelf=np.maximum(cv2.GaussianBlur(small,(0,0),5),cv2.GaussianBlur(small,(0,0),16)*.8).astype(np.float32)/255
shelf=cv2.resize((np.clip(shelf*1.5,0,1)*255).astype(np.uint8),(W,H),interpolation=cv2.INTER_LINEAR)
out=np.empty((H,W,3),np.uint8);S=512
r=np.random.default_rng(3);q0=2048;fy=np.fft.fftfreq(q0)[:,None]*q0;fx=np.fft.rfftfreq(q0)[None]*q0;k=np.sqrt(fx*fx+fy*fy);k[0,0]=1
gn=np.fft.irfft2(np.fft.rfft2(r.standard_normal((q0,q0)))*np.where(k>60,k**-.75,0),(q0,q0));gn=np.tile((gn/gn.std()).astype(np.float32),(1,W//q0))
for y in range(0,H,S):
    s=slice(y,y+S);m=land[s,:,None]/np.float32(255);b=bm[s]/np.float32(255)*(1+.085*np.clip(gn[(y%q0):(y%q0)+S],-2.5,2.5)[...,None]);q=shelf[s,:,None]/np.float32(255)
    sea=np.float32([148,84,20])*(1-q)+np.float32([190,142,52])*q
    ice=np.clip((b.min(2,keepdims=True)-.62)*4,0,1);sea=sea*(1-ice)+np.float32([250,246,240])*ice
    c=sea*(1-m)+b*255*np.float32([.88,1.06,.90])*m
    for k,a in((bord,.42),(coast,.35)): w=k[s,:,None]/np.float32(255)*a;c=c*(1-w)+np.float32([250,248,240])*w
    out[s]=np.clip(c,0,255)
for k in range(5):
    np.save(f'build/d{k}.npy',out)
    out=cv2.resize(out,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
