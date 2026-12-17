"""Travel Wrapped renderer. See README.md.
  python render.py preview   -> build/preview.png (a contact sheet, fast)
  python render.py card      -> out/card.png (final share card)
  python render.py video     -> out/travel_wrapped.mp4
"""
import sys,math,ctypes,subprocess,os,json,datetime,numpy as np,cv2
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs('build',exist_ok=True);os.makedirs('out',exist_ok=True)
# use the bundled fonts, whatever is installed on this machine
open('build/fonts.conf','w').write(f'<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig><dir>{os.path.abspath("fonts")}</dir><cachedir>{os.path.abspath("build/fontcache")}</cachedir></fontconfig>')
os.environ['FONTCONFIG_FILE']=os.path.abspath('build/fonts.conf')
import cairocffi as C
from PIL import Image,ImageOps
cv2.setNumThreads(1)
W,H,FPS=1080,1920,30
F=1600.
# ---- your data
DATA='private' if os.path.exists('private/trips.json') else 'example'
CFG=json.load(open(DATA+'/trips.json'));AP=json.load(open('data/airports.json'))
NAME,YEAR=CFG['name'].upper(),CFG['year']
FL=sorted((f for f in CFG['flights'] if not f.get('skip')),key=lambda f:f['date'])
def gc_miles(a,b):
    (p,q),(r,u)=[[math.radians(v) for v in AP[k][:2]] for k in(a,b)]
    return round(2*3958.8*math.asin(math.sqrt(math.sin((r-p)/2)**2+math.cos(p)*math.cos(r)*math.sin((u-q)/2)**2)))
SEG=[(datetime.date.fromisoformat(f['date']).strftime('%b').upper(),f['from'],f['to'],f.get('miles') or gc_miles(f['from'],f['to']),f['minutes']) for f in FL]
DAY=[f.get('date_label') or f"{m[0]} {int(f['date'][8:])}" for f,m in zip(FL,SEG)]
PILOT=CFG.get('pilot') or {}
N=len(SEG)
CM=[0];CT=[0];CA=[0];_s=set()
for m,a,b,d,t in SEG:
    CM.append(CM[-1]+int(d));CT.append(CT[-1]+int(t));_s|={a,b};CA.append(len(_s))
AP={k:AP[k] for k in _s}
TOTAL,HRS,MINS=CM[-1],CT[-1]//60,CT[-1]%60
_r={}
for _,a,b,*_x in SEG: _r[frozenset((a,b))]=_r.get(frozenset((a,b)),0)+1
TOP=max(_r,key=_r.get);TOPN=_r[TOP];TA,TB=sorted(TOP,key=lambda k:AP[k][1])
def days(h):
    d=h/24;n=round(d)
    return f"That's {d:.1f} days on planes" if n<1 or abs(d-n)>.12 else f"That's {'almost ' if d<n else ''}{n} whole days on planes"
def vec(la,lo):
    la,lo=math.radians(la),math.radians(lo);return np.array([math.cos(la)*math.cos(lo),math.cos(la)*math.sin(lo),math.sin(la)])
V={k:vec(*v[:2]) for k,v in AP.items()}
nz=lambda v:v/np.linalg.norm(v)
def slerp(a,b,t):
    w=math.acos(np.clip(a@b,-1,1));t=np.asarray(t,float)[...,None]
    return (np.sin((1-t)*w)*a+np.sin(t*w)*b)/math.sin(w)
# arcs; repeats of a pair fan out
ARC=[];cnt={}
for m,a,b,d,t in SEG:
    A,B=V[a],V[b];k=tuple(sorted((a,b)));n=cnt.get(k,0);cnt[k]=n+1
    u=np.linspace(0,1,97);P=slerp(A,B,u);w=math.acos(np.clip(A@B,-1,1));side=nz(np.cross(V[k[0]],V[k[1]]))
    off=((n+1)//2)*(1 if n%2 else -1)*.028
    bump=np.sin(np.pi*u)[:,None]
    P=P+side*off*bump*min(1,w/.35); P/=np.linalg.norm(P,axis=1,keepdims=True)
    ARC.append(P*(1.002+bump*min(.16*w,.22)))
# ---- timeline
T0=3.0;starts=[];durs=[];t=T0;STOPS=[]
_ps={}
for p in CFG.get('photo_stops',[]):
    i=max((k for k in range(N) if FL[k]['date']<=p['after']),default=0);_ps[i]=p
for i in range(N):
    w=math.acos(np.clip(V[SEG[i][1]]@V[SEG[i][2]],-1,1))
    starts.append(t);d=2.5 if w>1.2 else 1.7 if w>.5 else (.95 if i in _ps else .7);durs.append(d);t+=d
    if i in _ps: STOPS.append((t+.15,t+2.7,_ps[i],V[SEG[i][2]]));t+=2.75
TF=t+.35          # flights end
S1,S2,S3=TF,TF+2.7,TF+5.0
TW=TF+7.5         # "but I wasn't always"
RW=TW+2.4         # runway
FN=RW+5.0         # final
END=FN+4.4
NF=round(END*FPS)
ss=lambda x:(lambda x:x*x*(3-2*x))(min(1,max(0,x)))
eo=lambda x:1-(1-min(1,max(0,x)))**3
fade=lambda t,a,b,i=.3,o=.3:ss((t-a)/i)*ss((b-t)/o)
def segat(t):
    for i in range(N-1,-1,-1):
        if t>=starts[i]: return i,min(1,(t-starts[i])/(durs[i]*.86))
    return -1,0.
_c=nz(sum(V[a]+V[b] for _,a,b,*_x in SEG));CLA,CLO=math.degrees(math.asin(_c[2])),math.degrees(math.atan2(_c[1],_c[0]))
LO0=AP[SEG[0][1]][1]-27
def stop(t,a=.15,b=0.):
    return next((p for p in STOPS if p[0]-a<t<p[1]-b),None)
def goal(t):
    """target, dist, pitch, cy, tau"""
    if t<2.2: return vec(24,LO0+t*12),2.5,0,1010,.5
    if t<TF-.1:
        p=stop(t,.1,.25)
        if p: return p[3],.42,.35,1330,.2
        i,p=segat(t+.22);i=max(i,0)
        m,a,b,*_=SEG[i];A,B=V[a],V[b];w=math.acos(np.clip(A@B,-1,1))
        if w>1.2:
            return nz(slerp(A,B,.12+.76*ss(p)))*1.,2.1,0,880,.22
        mid=slerp(A,B,.5+.16*(p-.5));E=nz(np.cross([0,0,1],mid));Nn=np.cross(mid,E);d=B-A
        D=max(abs(d@E)*F/720,abs(d@Nn)*F/560,.5)
        return mid,D,.32,900,.2
    if t<S3: return vec(CLA-6,CLO-3-(t-TF)*7),2.35,0,1130,.42
    if t<TW: mid=nz(V[TA]+V[TB]);return mid,min(2.1,max(.5,1.7*math.acos(np.clip(V[TA]@V[TB],-1,1)))),.3,1060,.3
    if t<RW: return vec(CLA-4,CLO),max(.2,.9-(t-TW)*.3),0,960,.4
    return vec(CLA-5,CLO-14+(t-FN)*4),2.75,0,690,.35
def simcam():
    out=[];s1=s2=None
    for f in range(NF):
        t=f/FPS
        for sub in range(4):
            g=goal(t);x=np.array([*g[0],math.log(g[1]),g[2],g[3]/1000])
            if s1 is None or (f==round(FN*FPS)-8 and sub==0): s1=x.copy();s2=x.copy()
            k=1-math.exp(-(1/FPS/4)/g[4]);s1=s1+(x-s1)*k;s2=s2+(s1-s2)*k
        out.append(s2.copy())
    return out
# ---- globe
if not os.path.exists('build/t4.npy'): subprocess.check_call([sys.executable,'setup_map.py'])
lib=ctypes.CDLL('./build/globe.so');TX=[np.load(f'build/t{k}.npy',mmap_mode='r') for k in range(5)]
rng=np.random.default_rng(4);BG=np.zeros((H,W,4),np.uint8);yy=np.linspace(0,1,H)[:,None]
for k,(a,b) in enumerate(((26,14),(13,7),(9,5))): BG[...,k]=(a*(1-yy)+b*yy).astype(np.uint8)
for _ in range(420):
    x,y=rng.integers(2,W-2),rng.integers(2,H-2);cv2.circle(BG,(int(x),int(y)),int(rng.random()<.12)+0,(int(v:=rng.integers(50,170)),int(v*.95),int(v*.85),255),-1,cv2.LINE_AA)
u8=ctypes.POINTER(ctypes.c_ubyte);cf=ctypes.c_float
class Cam:
    def __init__(s,x):
        T=nz(x[:3]);D=math.exp(x[3]);p=x[4];E=nz(np.cross([0,0,1],T));Nn=np.cross(T,E)
        d=math.cos(p)*T-math.sin(p)*Nn
        s.pos=T+D*d;s.f=-d;s.r=E;s.u=math.cos(p)*Nn+math.sin(p)*T;s.cx,s.cy,s.D=W/2,x[5]*1000,D
    def proj(s,P):
        q=P-s.pos;z=q@s.f;xy=np.stack([s.cx+F*(q@s.r)/z,s.cy-F*(q@s.u)/z],-1)
        L=np.linalg.norm(q,axis=-1);d=q/L[...,None];b=d@s.pos;disc=b*b-(s.pos@s.pos-1)
        hit=-b-np.sqrt(np.maximum(disc,0))
        return xy,~((disc>0)&(hit<L-.004))
def globe(buf,cam,dim):
    lev=math.log2(max(1,cam.D/F/(2*math.pi/16384)))*.9;lev=min(3.99,max(0,lev));k=int(lev)
    c=np.concatenate([cam.pos,cam.r,cam.u,cam.f]).astype(np.float32)
    a,b=TX[k],TX[min(4,k+1)];p=lambda x:x.ctypes.data_as(u8)
    lib.globe(p(buf),p(BG),W,H,c.ctypes.data_as(ctypes.POINTER(cf)),cf(F),cf(cam.cx),cf(cam.cy),cf(dim),p(a),a.shape[1],a.shape[0],p(b),b.shape[1],b.shape[0],cf(lev-k))
BLUE=(.33,.60,1.);GOLD=(1.,.70,.20);WH=(1,1,1)
def ctx_of(a): return C.Context(C.ImageSurface.create_for_data(memoryview(a).cast('B'),C.FORMAT_ARGB32,a.shape[1],a.shape[0]))
class Glow:
    def __init__(s): s.a=np.zeros((H//4,W//4,4),np.uint8);s.c=ctx_of(s.a);s.c.scale(.25,.25);s.c.set_line_join(1);s.c.set_line_cap(1)
    def apply(s,buf):
        g=cv2.addWeighted(cv2.GaussianBlur(s.a,(0,0),2.2),1.0,cv2.GaussianBlur(s.a,(0,0),7),.9,0)
        cv2.add(buf,cv2.resize(g,(W,H),interpolation=cv2.INTER_LINEAR),buf)
def path(c,xy,vis):
    pen=False
    for (x,y),v in zip(xy,vis):
        if v: (c.line_to if pen else c.move_to)(x,y)
        pen=bool(v)
def line(c,g,xy,vis,col,al,w=5):
    g.set_source_rgba(*col,al);g.set_line_width(w*2.6);path(g,xy,vis);g.stroke()
    c.set_source_rgba(*[.45+.55*v for v in col],al);c.set_line_width(w*.8);path(c,xy,vis);c.stroke()
def txt(c,s,x,y,size,col=WH,al=1,font="Anton",bold=False,anchor=.5,track=0,shadow=True,fit=1000):
    c.select_font_face(font,0,1 if bold else 0);c.set_font_size(size)
    ww=c.text_extents(s)[4]+track*len(s)
    if ww>fit: size*=fit/ww;c.set_font_size(size)
    adv=[c.text_extents(ch)[4]+track for ch in s] if track else [c.text_extents(s)[4]]
    w=sum(adv)-track;x-=w*anchor
    for ch,a in (zip(s,adv) if track else [(s,adv[0])]):
        if shadow: c.move_to(x,y+size*.03);c.set_source_rgba(0,0,0,.55*al);c.show_text(ch)
        c.move_to(x,y);c.set_source_rgba(*col,al);c.show_text(ch);x+=a
    c.new_path()
    return w
def num(c,s,x,y,size,al=1,col=WH,anchor=.5):  # fixed-width digits
    c.select_font_face("Anton");c.set_font_size(size);dw=max(c.text_extents(d)[4] for d in "0123456789")
    ws=[dw if ch.isdigit() else c.text_extents(ch)[4] for ch in s];x-=sum(ws)*anchor
    for ch,w in zip(s,ws):
        e=c.text_extents(ch)[4];xx=x+(w-e)/2
        c.move_to(xx,y+size*.03);c.set_source_rgba(0,0,0,.5*al);c.show_text(ch)
        c.move_to(xx,y);c.set_source_rgba(*col,al);c.show_text(ch);x+=w
    c.new_path()
def rr(c,x,y,w,h,r):
    c.new_sub_path()
    for cx,cy,a in((x+w-r,y+r,-90),(x+w-r,y+h-r,0),(x+r,y+h-r,90),(x+r,y+r,180)): c.arc(cx,cy,r,math.radians(a),math.radians(a+90))
    c.close_path()
def lab(c,s,x,y,al,size=34,col=(.74,.82,.93),anchor=.5): txt(c,s,x,y,size,col,al,"Inter",True,anchor)
def airport(c,g,cam,k,above,al):
    xy,v=cam.proj(V[k][None]*1.002)
    if not v[0] or al<=0: return
    x,y=xy[0];g.set_source_rgba(*BLUE,al);g.arc(x,y,16,0,7);g.fill()
    c.set_source_rgba(1,1,1,al);c.arc(x,y,9,0,7);c.fill()
    c.select_font_face("Inter",0,1);c.set_font_size(30);cw=c.text_extents(AP[k][2])[4];w=max(cw,120)+44
    bx=min(max(x-w/2,24),W-24-w);by=y-150 if above else y+30
    rr(c,bx,by,w,122,22);c.set_source_rgba(.03,.05,.09,.78*al);c.fill()
    txt(c,k,bx+w/2,by+66,58,al=al,shadow=False);lab(c,AP[k][2],bx+w/2,by+104,al,30)
def plane(c,x,y,ang,s,col=WH,al=1):
    c.save();c.translate(x,y);c.rotate(ang);c.scale(s,s);c.set_source_rgba(*col,al)
    P=[(22,0),(17,-3),(6,-3.4),(-5,-20),(-10,-20),(-4,-3.4),(-14,-3),(-19,-9),(-22,-9),(-19,0)]
    for x,y in P+[(a,-b) for a,b in P[::-1]]: c.line_to(x,y)
    c.close_path();c.fill();c.restore()
def scrim(c,y0,y1,a0,a1):
    p=C.LinearGradient(0,y0,0,y1);p.add_color_stop_rgba(0,.015,.025,.05,a0);p.add_color_stop_rgba(1,.015,.025,.05,a1)
    c.set_source(p);c.rectangle(0,min(y0,y1),W,abs(y1-y0));c.fill()
def arrow2(c,x,y,w,al):
    c.set_source_rgba(*BLUE,al);c.set_line_width(12);c.set_line_cap(1);c.set_line_join(1)
    for dy,s in((-20,1),(20,-1)):
        c.move_to(x-s*w/2,y+dy);c.line_to(x+s*w/2,y+dy);c.move_to(x+s*(w/2-24),y+dy-20*1);c.line_to(x+s*w/2,y+dy);c.stroke()
_ph={}
def photo(path,w,h):
    if (path,w,h) not in _ph:
        try:
            import pillow_heif;pillow_heif.register_heif_opener()
        except ImportError: pass
        im=ImageOps.fit(ImageOps.exif_transpose(Image.open(os.path.join(DATA,'photos',path))).convert('RGB'),(w*2,h*2),Image.LANCZOS)
        A=np.full((h*2,w*2,4),255,np.uint8);A[...,:3]=np.array(im)[...,::-1]
        _ph[path,w,h]=(A,C.ImageSurface.create_for_data(memoryview(A).cast('B'),C.FORMAT_ARGB32,w*2,h*2))
    return _ph[path,w,h][1]
def polaroid(c,x,y,w,h,rot,sc,al,n,cap,path):
    c.save();c.translate(x,y);c.rotate(rot);c.scale(sc,sc)
    c.rectangle(-w/2+8,-h/2+14,w,h);c.set_source_rgba(0,0,0,.35*al);c.fill()
    c.rectangle(-w/2,-h/2,w,h);c.set_source_rgba(.96,.96,.95,al);c.fill()
    if path:
        c.save();c.translate(-w/2+20,-h/2+20);c.scale(.5,.5);c.set_source_surface(photo(path,w-40,h-100));c.paint_with_alpha(al);c.restore()
    else:
        c.rectangle(-w/2+20,-h/2+20,w-40,h-100);c.set_source_rgba(.17,.23,.33,al);c.fill()
        c.set_source_rgba(.62,.72,.86,al);c.set_line_width(5);c.set_dash([16,12]);c.rectangle(-w/2+42,-h/2+42,w-84,h-144);c.stroke();c.set_dash([])
        txt(c,"YOUR",0,-50,54,(.8,.87,.96),al,shadow=False);txt(c,f"PHOTO {n}",0,12,54,(.8,.87,.96),al,shadow=False)
    txt(c,cap,0,h/2-28,30,(.15,.17,.2),al,"Inter",True,shadow=False,fit=w-30);c.restore()
# ---- runway scene geometry: left-hand pattern (screen up = runway heading)
def pattern(off):
    x1,x0,yt,yb,r=700,300-off,700-off*.9,1330+off*.9,95;pts=[(x1,1120),(x1,yt+r)]
    for cx,cy,a in((x1-r,yt+r,0),(x0+r,yt+r,-90),(x0+r,yb-r,-180),(x1-r,yb-r,-270)):
        pts+=[(cx+r*math.cos(math.radians(a-k)),cy+r*math.sin(math.radians(a-k))) for k in range(0,91,6)]
    pts.append((x1,1120));P=np.array(pts);L=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))];u=np.linspace(0,L[-1],240)
    return np.stack([np.interp(u,L,P[:,0]),np.interp(u,L,P[:,1])],1)
LOOPS=[pattern(o) for o in(0,-26,26,-52,52)]
def runway(buf,G,t):
    q=t-RW;buf[:]=(22,15,11,255);c=ctx_of(buf);g=G.c
    al=ss(q/.4)*ss((FN-t)/.3)
    c.set_source_rgba(.35,.45,.6,.10*al);c.set_line_width(2)
    for k in range(0,W+1,108): c.move_to(k,0);c.line_to(k,H)
    for k in range(0,H+1,108): c.move_to(0,k);c.line_to(W,k)
    c.stroke()
    x,y0,y1,w=700,800,1240,74
    c.rectangle(x-w/2,y0,w,y1-y0);c.set_source_rgba(.17,.19,.23,al);c.fill();c.set_source_rgba(.92,.94,.97,al)
    for k in range(6):
        for yy in(y0+10,y1-44): c.rectangle(x-w/2+7+k*10.5,yy,6,34)
    for yy in range(y0+70,y1-70,46): c.rectangle(x-2.5,yy,5,26)
    c.fill()
    for yy in range(y0,y1+1,40):
        for sx in(-1,1):
            X=x+sx*(w/2+10);c.set_source_rgba(1,.95,.8,al);c.arc(X,yy,3.5,0,7);c.fill();g.set_source_rgba(1,.8,.45,.55*al);g.arc(X,yy,8,0,7);g.fill()
    u=max(0,q-.3)/.82
    for i,L in enumerate(LOOPS):
        p=min(1,max(0,u-i));n=int(p*239)
        if n<1: continue
        line(c,g,L[:n+1],np.ones(n+1,bool),GOLD,al*(1 if p<1 else .75),6)
        if p<1:
            d=L[min(n+3,239)]-L[max(0,n-3)];plane(c,*L[n],math.atan2(d[1],d[0]),1.75,al=al)
    if u>=5: plane(c,700,1120,-math.pi/2,1.75,al=al)
    txt(c,"THIS TIME, I'M FLYING",W/2,360,108,GOLD,al);lab(c,"Student pilot logbook",W/2,425,al,40)
    for k,b in enumerate(("hours","landings","aircraft")):
        a=al*ss((q-.9-k*.25)/.3);X=200+k*340-0
        rr(c,X-150,1440,300,150,24);c.set_source_rgba(1,.7,.2,.12*a);c.fill_preserve();c.set_source_rgba(*GOLD,.8*a);c.set_line_width(3);v=PILOT.get(b);c.set_dash([] if v else [12,9]);c.stroke();c.set_dash([])
        txt(c,str(v or b).upper(),X,1514,56,al=a,shadow=False,fit=270);lab(c,b if v else 'add yours',X,1562,a,30)
    cv=c
    return c
def stat(c,t,a,b,top,big,sub):
    al=fade(t,a,b)
    if al<=0: return
    y=40*(1-eo((t-a)/.45));lab(c,top,W/2,290+y,al,42);txt(c,big(eo((t-a-.1)/1.0)),W/2,490+y,200,al=al) if isinstance(big(1),str) else big(1)(al,y)
    lab(c,sub,W/2,570+y,al,42,(1,1,1))
LAY={1:((540,840,-.03,620,740),),2:((330,700,-.08,470,570),(740,970,.07,470,570)),3:((310,650,-.10,380,450),(760,720,.09,380,450),(520,990,-.03,400,440))}
def frame(f,cams,G):
    t=f/FPS;buf=np.empty((H,W,4),np.uint8);G.a[:]=0
    if RW<=t<FN:
        c=runway(buf,G,t);G.apply(buf);return buf
    cam=Cam(cams[f]);dim=1.
    if t<.5: dim=.15+.85*ss(t/.5)
    if t>=TW: dim=1-.45*ss((t-TW)/.5)-.55*ss((t-RW+.5)/.5)
    if t>=FN: dim=ss((t-FN)/.5)
    globe(buf,cam,dim);c=ctx_of(buf);g=G.c;c.set_line_join(1);c.set_line_cap(1)
    i,p=segat(t);live=T0<=t<TF;e=ss(p)
    hl=ss((t-S3)/.3) if t<TW else (1-ss((t-TW)/.3) if t<RW else 0)
    for k in range(i+1 if t>=T0 else 0):
        sfo={SEG[k][1],SEG[k][2]}==set(TOP);cur=live and k==i
        al=(1 if cur else .62)*dim*(1-(0 if sfo else .85)*hl)
        if hl and sfo: al=dim*(.62+.38*hl)
        n=97 if not cur else max(2,int(e*96)+1);xy,v=cam.proj(ARC[k][:n]);line(c,g,xy,v,BLUE,al,6 if cur else 4.2)
        if cur and p<1 and v[-1]:
            d=xy[-1]-xy[max(0,n-4)];plane(c,*xy[-1],math.atan2(d[1],d[0]),1.9)
            g.set_source_rgba(.6,.8,1,1);g.arc(*xy[-1],26,0,7);g.fill()
    if not live and t>=T0:
        for k in V:
            xy,v=cam.proj(V[k][None]*1.002)
            if v[0]: c.set_source_rgba(1,1,1,dim*(1-.8*hl*(k not in TOP)));c.arc(*xy[0],5,0,7);c.fill()
    inph=stop(t)
    if live and not inph:
        _,a,b,*_=SEG[i];ya,yb=(cam.proj(V[k][None])[0][0][1] for k in(a,b));ab=ya<=yb
        al=ss((TF-t)/.3)
        airport(c,g,cam,a,ab,al);airport(c,g,cam,b,not ab if abs(ya-yb)>60 else True,al*ss((e-.45)/.25))
    if S3<=t<TW:
        for k in TOP: airport(c,g,cam,k,False,fade(t,S3+.3,TW,.3,.25))
    G.apply(buf)
    if t<T0+.2:
        al=fade(t,.25,T0+.15,.4,.3);scrim(c,900,0,0,.75*al)
        y=50*(1-eo((t-.25)/.6));txt(c,f"{NAME}'S {YEAR}",W/2,400+y,128,al=al);a2=al*ss((t-.65)/.35)
        txt(c,"TRAVEL WRAPPED",W/2,570+50*(1-eo((t-.65)/.6)),150,(.56,.77,1),a2)
    if T0-.1<t<TF+.1:
        al=fade(t,T0-.05,TF+.05);scrim(c,560,0,0,.8*al);scrim(c,1180,1620,0,.82*al);c.set_source_rgba(.015,.025,.05,.82*al);c.rectangle(0,1620,W,300);c.fill()
        j=max(0,i);m=SEG[j][0];since=t-starts[next(k for k in range(N) if SEG[k][0]==m)];pop=eo(since/.3)
        if inph:
            ph=t-inph[0];txt(c,inph[2]["title"].upper(),W/2,400,170,al=al*ss(ph/.25+.3))
        else: txt(c,DAY[j],W/2,400+30*(1-pop),190,al=al*(.3+.7*pop))
        n=lambda A:A[j]+(A[j+1]-A[j])*e
        num(c,f"{int(round(n(CM))):,}",W/2,1430,150,al);lab(c,"miles",W/2,1482,al,38)
        hh=int(n(CT)//60);ar=CA[j+1] if e>.6 else max(CA[j],2 if j==0 else 0)
        for X,v,l in((230,str(j+1),"flights"),(540,f"{hh}h","flight time"),(850,str(ar),"airports")):
            num(c,v,X,1588,78,al);lab(c,l,X,1634,al,32)
        if inph:
            ps=inph[2].get('photos') or [None]*3
            for k,(x,y,r,w,h) in enumerate(LAY[min(3,len(ps))]):
                q=(t-inph[0]-.1-k*.28)/.35
                if q>0:
                    o=ss((inph[1]-t)/.25);z=1+.25*(1-eo(q));polaroid(c,x,y,w,h,r+.15*(1-eo(q)),z*(.9+.1*o),min(1,q*2)*o,k+1,inph[2].get('caption',''),ps[k])
    if S1<=t<TW: scrim(c,760,0,0,.85*fade(t,S1,TW))
    stat(c,t,S1+.35,S2,"I flew",lambda k:f"{int(TOTAL*k):,} MI",f"That's {TOTAL/24901:.1f} times around the Earth")
    stat(c,t,S2,S3,"I spent",lambda k:f"{int(HRS*k)}H {int(MINS*k):02d}M",days(CT[-1]/60))
    def rt(al,y): 
        txt(c,TA,250,490+y,200,al=al);txt(c,TB,830,490+y,200,al=al);arrow2(c,540,405+y,130,al)
    stat(c,t,S3,TW,"My most-played route",lambda k:rt,f"{TOPN} flights between {AP[TA][2]} and {AP[TB][2]}")
    if TW<=t<RW:
        al=fade(t,TW+.3,RW,.35,.35);txt(c,"BUT I WASN'T",W/2,880,170,al=al);txt(c,"ALWAYS THE",W/2,1070,170,al=al);txt(c,"PASSENGER",W/2,1260,170,GOLD,al*ss((t-TW-.9)/.3))
    if t>=FN:
        q=t-FN;scrim(c,420,0,0,.7*dim);scrim(c,950,1250,0,.9*dim);c.set_source_rgba(.015,.025,.05,.9*dim);c.rectangle(0,1250,W,670);c.fill()
        txt(c,f"{NAME}'S {YEAR}",W/2,310,130,al=ss(q/.4))
        for k,(v,l) in enumerate(((str(N),"flights"),(f"{TOTAL:,}","miles"),(f"{HRS}H {MINS:02d}M","flight time"),(str(CA[-1]),"airports"))):
            a=ss((q-.4-k*.15)/.3);X=(300,780)[k%2];Y=1190+(k//2)*190;num(c,v,X,Y,112,a);lab(c,l,X,Y+48,a,36)
        a=ss((q-1.2)/.4);rr(c,110,1480,860,120,28);c.set_source_rgba(1,.7,.2,.14*a);c.fill_preserve();c.set_source_rgba(*GOLD,a);c.set_line_width(3);v=PILOT.get('hours');c.set_dash([] if v else [12,9]);c.stroke();c.set_dash([])
        txt(c,"PILOT HOURS",160,1562,62,GOLD,a,anchor=0);lab(c,str(v or "add yours"),920,1556,a,38,(1,1,1),1)
    return buf
def chunk(a,b,o):
    cams=simcam();G=Glow();tmp=o[:-4]+'_tmp.mp4'
    ff=subprocess.Popen(f"ffmpeg -v error -y -f rawvideo -pix_fmt bgra -s {W}x{H} -r {FPS} -i - -threads 1 -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -vf scale=out_color_matrix=bt709 {tmp}".split(),stdin=subprocess.PIPE)
    for f in range(a,b): ff.stdin.write(frame(f,cams,G).tobytes())
    ff.stdin.close()
    if ff.wait(): sys.exit("ffmpeg failed")
    os.replace(tmp,o)
def main():
    cmd=sys.argv[1] if len(sys.argv)>1 else 'video'
    if cmd=='_chunk': return chunk(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
    print(f"Using {DATA}/trips.json: {N} flights, {TOTAL:,} miles, {HRS}h {MINS:02d}m, {CA[-1]} airports, {NF/FPS:.0f}s video")
    for i in range(1,N):
        if SEG[i][1]!=SEG[i-1][2]: print(f"  check: landed at {SEG[i-1][2]} on {FL[i-1]['date']}, next flight leaves {SEG[i][1]} on {FL[i]['date']}")
    if cmd in('preview','card'):
        cams=simcam();G=Glow();shot=lambda t:frame(min(NF-1,round(t*FPS)),cams,G)[...,:3].copy()
        if cmd=='card': cv2.imwrite('out/card.png',shot(END-.1));return print('out/card.png')
        ts=[1.8]+[starts[i]+durs[i]*.6 for i in sorted({0,1,2,N//2,N-1})]+[p[0]+1.6 for p in STOPS]+[S1+1.8,S2+1.6,S3+1.6,TW+1.6,RW+4,END-.1]
        im=[cv2.resize(shot(t),(360,640),interpolation=cv2.INTER_AREA) for t in sorted(ts)]
        im+=[np.zeros_like(im[0])]*(-len(im)%6)
        cv2.imwrite('build/preview.png',np.vstack([np.hstack(im[k:k+6]) for k in range(0,len(im),6)]));return print('build/preview.png')
    n=os.cpu_count() or 2;cut=[NF*k//n for k in range(n+1)]
    P=[subprocess.Popen([sys.executable,'render.py','_chunk',str(cut[k]),str(cut[k+1]),f'build/part{k}.mp4']) for k in range(n)]
    if any([p.wait() for p in P]): sys.exit('render failed')
    open('build/parts.txt','w').write(''.join(f"file part{k}.mp4\n" for k in range(n)))
    subprocess.check_call('ffmpeg -v error -y -f concat -i build/parts.txt -c copy -movflags +faststart out/travel_wrapped.mp4'.split());print('out/travel_wrapped.mp4')
if __name__=="__main__": main()
