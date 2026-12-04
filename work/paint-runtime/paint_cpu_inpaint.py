"""Compiled-by-Numba CPU UV-hole filling for the local Paint runtime."""
import numpy as np
from numba import njit


@njit(cache=True)
def _propagate(texture, mask, vertices, uv, faces, offsets, neighbors):
    height,width,channels=texture.shape
    known=np.zeros(len(vertices),np.bool_)
    colors=np.zeros((len(vertices),channels),np.float32)
    x=np.empty(len(uv),np.int32)
    y=np.empty(len(uv),np.int32)
    for i in range(len(uv)):
        x[i]=max(0,min(width-1,int(round(uv[i,0]*(width-1)))))
        y[i]=max(0,min(height-1,int(round((1-uv[i,1])*(height-1)))))
    if mask.ndim!=2:
        raise ValueError("Expected HxW mask.")
    for i in range(len(faces)):
        v,u=faces[i]
        if mask[y[u],x[u]]>0:
            colors[v,:]=texture[y[u],x[u],:]
            known[v]=True
    changed=True
    while changed:
        changed=False
        for v in range(len(vertices)):
            if known[v]:
                continue
            total=0.
            for j in range(offsets[v],offsets[v+1]):
                k=neighbors[j]
                if not known[k]:
                    continue
                d0=vertices[v,0]-vertices[k,0]
                d1=vertices[v,1]-vertices[k,1]
                d2=vertices[v,2]-vertices[k,2]
                weight=1./max(d0*d0+d1*d1+d2*d2,1e-8)
                for c in range(channels):
                    colors[v,c]+=colors[k,c]*weight
                total+=weight
            if total>0:
                colors[v,:]/=total
                known[v]=True
                changed=True
    output=texture.copy()
    filled=mask.copy()
    for i in range(len(faces)):
        v,u=faces[i]
        if known[v] and mask[y[u],x[u]]==0:
            output[y[u],x[u],:]=colors[v,:]
            filled[y[u],x[u]]=255
    return output,filled


def mesh_vertex_inpaint(texture, mask, vertices, uv, faces, uv_faces):
    pairs=np.column_stack((faces.ravel(),uv_faces.ravel()))
    sources=faces.ravel()
    edges=np.roll(faces,-1,axis=1).ravel()
    order=np.argsort(sources,kind="stable")
    counts=np.bincount(sources,minlength=len(vertices))
    offsets=np.concatenate(([0],np.cumsum(counts)))
    return _propagate(texture,mask,vertices,uv,pairs,offsets,edges[order])
