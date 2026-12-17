#include <math.h>
#include <stdint.h>
typedef unsigned char u8;
static inline void samp(const u8*t,int W,int H,float u,float v,float*o){
 float x=u*W-.5f,y=v*H-.5f;int xi=(int)floorf(x),yi=(int)floorf(y);float fx=x-xi,fy=y-yi;
 int x0=(xi+W)%W,x1=(xi+1+W)%W;int y0=yi<0?0:yi,y1=yi+1>H-1?H-1:yi+1;
 const u8*a=t+3*((long)y0*W+x0),*b=t+3*((long)y0*W+x1),*c=t+3*((long)y1*W+x0),*d=t+3*((long)y1*W+x1);
 for(int k=0;k<3;k++)o[k]=(a[k]*(1-fx)+b[k]*fx)*(1-fy)+(c[k]*(1-fx)+d[k]*fx)*fy;}
/* cam: pos, right, up, fwd (12 floats) */
void globe(u8*out,const u8*bg,int W,int H,const float*c,float f,float cx,float cy,float dim,
 const u8*t0,int w0,int h0,const u8*t1,int w1,int h1,float mix,int day){
 float pp=c[0]*c[0]+c[1]*c[1]+c[2]*c[2];
 for(int y=0;y<H;y++)for(int x=0;x<W;x++){
  float X=(x+.5f-cx)/f,Y=-(y+.5f-cy)/f,il=1/sqrtf(1+X*X+Y*Y),d[3];
  for(int k=0;k<3;k++)d[k]=(c[9+k]+X*c[3+k]+Y*c[6+k])*il;
  float b=c[0]*d[0]+c[1]*d[1]+c[2]*d[2],q2=pp-b*b,disc=1-q2;
  u8*o=out+4*((long)y*W+x);const u8*g=bg+4*((long)y*W+x);float r[3]={g[0],g[1],g[2]};
  float q=sqrtf(q2>0?q2:0),aa=(1-q)*f/(sqrtf(pp)*1.0f)+.5f;aa=aa<0?0:aa>1?1:aa;
  if(b<0){float e=q>1?expf(-(q-1)*22):0;if(day){e=q>1?.75f*expf(-(q-1)*16):0;for(int k=0;k<3;k++)r[k]+=(255-r[k])*e;}else{r[0]+=e*150;r[1]+=e*88;r[2]+=e*34;}
   if(aa>0){float s=disc>0?sqrtf(disc):0,t=-b-s,p[3];for(int k=0;k<3;k++)p[k]=c[k]+t*d[k];
    float z=p[2]>1?1:p[2]<-1?-1:p[2];
    float v=.5f-asinf(z)*(float)M_1_PI,u=atan2f(p[1],p[0])*(float)(.5*M_1_PI)+.5f,A[3],B[3];
    samp(t0,w0,h0,u,v,A);samp(t1,w1,h1,u,v,B);
    float rim=1-s;rim=rim*rim*rim;
    static const float R[3]={150,88,34};
    if(day){float nx=0,ny=0,nz=0;for(int k=0;k<3;k++){nx+=p[k]*c[3+k];ny+=p[k]*c[6+k];nz-=p[k]*c[9+k];}
     float l=-.42f*nx+.50f*ny+.76f*nz;l=l<0?0:l;float sh=.70f+.42f*l,h=.62f*rim;static const float K[3]={255,236,205};
     for(int k=0;k<3;k++){float col=(A[k]*(1-mix)+B[k]*mix)*sh;if(col>255)col=255;col=col*(1-h)+K[k]*h;r[k]=r[k]*(1-aa)+col*aa;}}
    else for(int k=0;k<3;k++){float col=(A[k]*(1-mix)+B[k]*mix)*(1-.35f*rim)*1.15f+rim*R[k];r[k]=r[k]*(1-aa)+col*aa;}}}
  for(int k=0;k<3;k++){float v=day?g[k]+(r[k]-g[k])*dim:r[k]*dim;o[k]=v>255?255:v;}o[3]=255;}}
