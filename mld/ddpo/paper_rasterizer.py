"""Optional Numba acceleration for the exact plain-mesh triangle rasterizer."""
import math
import numpy as np

try:
    from numba import njit
except (ImportError, AttributeError):
    njit = None


def _rasterize(xy,world,faces,face_uv,uv,texture,image_size,ground_y,background,floor_color):
    image=np.empty((image_size,image_size,3),np.uint8)
    floor_start=max(0,min(image_size,int(image_size*ground_y)))
    for y in range(image_size):
        for x in range(image_size):
            for channel in range(3):
                image[y,x,channel]=floor_color[channel] if y>=floor_start else background[channel]
    zbuffer=np.full((image_size,image_size),np.inf)
    light=np.array([.3,.5,-1.])
    light/=np.sqrt((light*light).sum())
    for index in range(len(faces)):
        ia,ib,ic=faces[index]
        a,b,c=xy[ia],xy[ib],xy[ic]
        xmin=max(0,int(math.floor(min(a[0],b[0],c[0]))))
        xmax=min(image_size-1,int(math.ceil(max(a[0],b[0],c[0]))))
        ymin=max(0,int(math.floor(min(a[1],b[1],c[1]))))
        ymax=min(image_size-1,int(math.ceil(max(a[1],b[1],c[1]))))
        if xmax<xmin or ymax<ymin:
            continue
        denominator=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(denominator)<1e-10:
            continue
        edge1,edge2=world[ib]-world[ia],world[ic]-world[ia]
        normal=np.array([edge1[1]*edge2[2]-edge1[2]*edge2[1],
                         edge1[2]*edge2[0]-edge1[0]*edge2[2],
                         edge1[0]*edge2[1]-edge1[1]*edge2[0]])
        normal/=max(np.sqrt((normal*normal).sum()),1e-12)
        shade=.65+.35*abs((normal*light).sum())
        ua,ub,uc=uv[face_uv[index,0]],uv[face_uv[index,1]],uv[face_uv[index,2]]
        for y in range(ymin,ymax+1):
            for x in range(xmin,xmax+1):
                xx,yy=x+.5,y+.5
                w0=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/denominator
                w1=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/denominator
                w2=1-w0-w1
                if w0<0 or w1<0 or w2<0:
                    continue
                depth=w0*world[ia,2]+w1*world[ib,2]+w2*world[ic,2]
                if depth>=zbuffer[y,x]:
                    continue
                tex_u=w0*ua[0]+w1*ub[0]+w2*uc[0]
                tex_v=w0*ua[1]+w1*ub[1]+w2*uc[1]
                tx=max(0,min(texture.shape[1]-1,int(round(tex_u*(texture.shape[1]-1)))))
                ty=max(0,min(texture.shape[0]-1,int(round((1-tex_v)*(texture.shape[0]-1)))))
                for channel in range(3):
                    image[y,x,channel]=max(0,min(255,int(texture[ty,tx,channel]*shade)))
                zbuffer[y,x]=depth
    return image


rasterize_triangles = njit(cache=True,nogil=True)(_rasterize) if njit is not None else None
