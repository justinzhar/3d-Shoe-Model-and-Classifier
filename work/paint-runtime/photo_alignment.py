"""Automatically fit clean photo masks to a mesh and preserve observed color in its AI texture."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.optimize import differential_evolution
import torch
import trimesh
from custom_rasterizer import rasterize, interpolate


def photo(path, angle, resolution):
    rgba = Image.open(path).convert("RGBA").rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    rgba = rgba.crop(rgba.getchannel("A").getbbox())
    rgba.thumbnail((resolution-36,resolution-36), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA",(resolution,resolution))
    canvas.paste(rgba, ((resolution-rgba.width)//2,(resolution-rgba.height)//2))
    return np.asarray(canvas)


def basis(elev, yaw, roll):
    elevation, azimuth, angle = np.radians((elev,yaw,roll))
    eye = np.array([np.sin(azimuth)*np.cos(elevation), np.sin(elevation), np.cos(azimuth)*np.cos(elevation)])
    right = np.cross([0,1,0],eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye,right)
    return np.array([right*np.cos(angle)+up*np.sin(angle), -right*np.sin(angle)+up*np.cos(angle), -eye])


def camera_fit(mesh, rgba, top, triplane=False, bottom=False, include_overlap=False, verbose=True, far=False):
    size = rgba.shape[0]
    # Target raster is converted to bottom-origin to match UV and camera rendering.
    mask = rgba[::-1,:,3] > 160
    pixels = np.argwhere(mask)[:, ::-1]
    target_lo, target_hi = pixels.min(axis=0), pixels.max(axis=0)
    target_center = (target_lo + target_hi)/2
    target_length = target_hi[0]-target_lo[0]
    silhouette = np.zeros_like(mask, dtype=np.uint8)
    cv2.fillConvexPoly(silhouette, cv2.convexHull(pixels.astype(np.int32)), 1)
    silhouette = silhouette.astype(bool)
    hull = np.asarray(mesh.convex_hull.vertices)
    bounds = [(56,86),(-25,25),(-15,15)] if top else [(15,43),(-22,30),(-10,15)]
    typical = np.array([76,0,0] if top else [27,5,0])
    if triplane:
        bounds = [(27,77),(-25,25),(-17,17)] if top else [(-10,20),(-18,18),(-10,10)]
        typical = np.array([52,0,0] if top else [3,0,0])
    if far:
        bounds = [(18, 62), (153, 207), (160, 202)]
        typical = np.array([39, 180, 180])
    if bottom:
        bounds = [(-87,-50),(-32,32),(-17,17)]
        typical = np.array([-72,0,0])

    def project(angles):
        matrix = basis(*angles)
        points = hull @ matrix[:2].T
        lower, upper = points.min(axis=0), points.max(axis=0)
        scale = target_length / (upper[0]-lower[0])
        offset = target_center - (upper+lower)*scale/2
        return matrix, scale, offset

    def error(angles, regularize=True):
        matrix, scale, offset = project(angles)
        screen = np.zeros_like(mask, dtype=np.uint8)
        pts = (hull @ matrix[:2].T * scale + offset).round().astype(np.int32)
        cv2.fillConvexPoly(screen, cv2.convexHull(pts), 1)
        screen = screen.astype(bool)
        overlap = (silhouette & screen).sum() / (silhouette | screen).sum()
        regularizer = .024 * np.sum(((angles-typical)/np.array([26,37,20]))**2)
        return (1-overlap + regularizer) if regularize else overlap

    fit = differential_evolution(error,bounds,seed=9,maxiter=26,popsize=7,polish=False,tol=.015)
    angles = fit.x
    if bottom:
        # Alternate azimuth recognizes a camera on the opposite side of the rack.
        opposite = [(bounds[0][0],bounds[0][1]),(148,212),(163,197)]
        same_typical = typical.copy()
        typical = np.array([-72,180,180])
        alt = differential_evolution(error,opposite,seed=9,maxiter=26,popsize=7,polish=False,tol=.015)
        if alt.fun < fit.fun:
            fit = alt
            angles = fit.x
        else:
            typical = same_typical
    matrix, scale, offset = project(angles)
    if verbose:
        print("sole" if bottom else "top" if top else "far side" if far else "side", "pose", fit.x.round(1), "objective", round(fit.fun, 3), flush=True)
    if include_overlap:
        return matrix, scale, offset, error(angles, regularize=False)
    return matrix, scale, offset


def buffer(points, faces, size):
    clip = torch.tensor(np.column_stack([points,np.ones(len(points))])[None],dtype=torch.float32)
    return rasterize(clip,faces,(size,size))


def transfer(mesh, rgba, coordinates, normals, faces, reference, top, bottom=False, minimum_overlap=0, far=False):
    size = rgba.shape[0]
    matrix, scale, offset, overlap = camera_fit(mesh, rgba, top, bottom=bottom, include_overlap=True, far=far)
    print(f"Reference silhouette overlap: {overlap:.3f}", flush=True)
    if overlap < minimum_overlap:
        return np.zeros(len(coordinates), dtype=np.float32)
    vertices = mesh.vertices @ matrix.T
    coords = coordinates @ matrix.T
    reproject = vertices.copy()
    reproject[:,:2] = (reproject[:,:2]*scale+offset)*2/(size-1)-1
    indices, bary = buffer(reproject,faces,size)
    depths = interpolate(torch.tensor(vertices[None,:,2:3],dtype=torch.float32),indices,bary,faces)[0,:,:,0].numpy()
    xy = coords[:,:2]*scale + offset
    x, y = xy.T
    xi = x.round().clip(0,size-1).astype(int)
    yi = y.round().clip(0,size-1).astype(int)
    visible = (indices.numpy()[yi,xi]>0) & (np.abs(depths[yi,xi]-coords[:,2]) < .024*np.max(mesh.extents))
    source = rgba[::-1].copy()
    margin = cv2.distanceTransform((source[:,:,3]>160).astype(np.uint8),cv2.DIST_L2,5)
    # OpenCV remap output dimensions must stay below its signed 16-bit limit.
    color = np.concatenate([
        cv2.remap(source[:,:,:3], x[i:i+12000].astype(np.float32)[:,None],
                  y[i:i+12000].astype(np.float32)[:,None],cv2.INTER_LINEAR)[:,0]
        for i in range(0,len(x),12000)
    ])
    alignment = normals @ -matrix[2]
    confidence = np.clip((alignment-.31)/.46,0,1) * np.clip((margin[yi,xi]-2)/7,0,1) * visible
    reference[:] = color
    return confidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("side",type=Path)
    parser.add_argument("top",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--sole",type=Path)
    parser.add_argument("--side-angle",type=float,default=20)
    parser.add_argument("--top-angle",type=float,default=-44)
    parser.add_argument("--sole-angle",type=float,default=0)
    parser.add_argument("--minimum-overlap",type=float,default=0)
    parser.add_argument("--blend",type=float,default=.97)
    parser.add_argument("--sole-only",action="store_true")
    parser.add_argument("--far", type=Path)
    parser.add_argument("--far-angle", type=float, default=0)
    parser.add_argument("--far-only", action="store_true")
    parser.add_argument("--normalize-sole-exposure",action="store_true")
    args=parser.parse_args()
    if not 0 <= args.minimum_overlap <= 1 or not 0 <= args.blend <= 1:
        parser.error("--minimum-overlap and --blend must be between 0 and 1.")
    torch.set_num_threads(4)
    mesh=trimesh.load(args.input,force="mesh",process=False)
    if mesh.visual.material.baseColorTexture is None:
        raise ValueError("The workflow needs an AI-generated base texture.")
    backing=np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))[::-1].copy()
    size=backing.shape[0]
    if size!=backing.shape[1]:
        raise ValueError("Expected square UV atlas.")
    uv=mesh.visual.uv
    face_data=torch.from_numpy(mesh.faces.astype(np.int32))
    uv_clip=np.column_stack([uv*2-1,np.zeros(len(uv))])
    ids,bary=buffer(uv_clip,face_data,size)
    valid=ids.numpy()>0
    at=lambda values: interpolate(torch.tensor(values[None],dtype=torch.float32),ids,bary,face_data)[0].numpy()[valid]
    coordinates=at(mesh.vertices)
    normals=at(mesh.vertex_normals)
    normals=normals / np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-8)
    if args.sole_only and args.sole is None:
        parser.error("--sole-only requires a sole photo.")
    if args.far_only and args.far is None:
        parser.error("--far-only requires a far-side photo.")
    sources = [] if args.sole_only or args.far_only else [
        (args.side, args.side_angle, False, False, False),
        (args.top, args.top_angle, True, False, False),
    ]
    if args.far:
        sources.append((args.far, args.far_angle, False, False, True))
    if args.sole:
        sources.append((args.sole,args.sole_angle,False,True,False))
    colors=[]
    weights=[]
    for file,angle,top,bottom,far in sources:
        rgb=np.zeros((len(coordinates),3),np.uint8)
        image = photo(file,angle,512)
        if bottom and args.normalize_sole_exposure:
            image = image.copy()
            foreground = image[...,3]>220
            brightness = np.quantile(image[foreground,:3].mean(axis=1),.93)
            gain = np.clip(170/max(brightness,1),1,1.7)
            image[...,:3] = np.clip(image[...,:3]*gain,0,255).astype(np.uint8)
        alpha=transfer(mesh,image,coordinates,normals,face_data,
                       rgb,top,bottom=bottom,minimum_overlap=args.minimum_overlap,far=far)
        colors.append(rgb)
        weights.append(alpha)
    weights=np.stack(weights,axis=1)
    smooth_weights=weights**4
    observed=(np.stack(colors,axis=1)*smooth_weights[:,:,None]).sum(axis=1)
    observed/=np.maximum(smooth_weights.sum(axis=1,keepdims=True),1e-10)
    strength=(weights.max(axis=1)*args.blend)[:,None]
    backing[valid]=(backing[valid]*(1-strength)+observed*strength).round().clip(0,255).astype(np.uint8)
    from scipy.ndimage import distance_transform_edt
    distance, nearest=distance_transform_edt(~valid,return_indices=True)
    padding=(~valid)&(distance<=4)
    backing[padding]=backing[nearest[0][padding],nearest[1][padding]]
    print("High-confidence source texels:",int(np.count_nonzero(strength>.6)), "of",len(strength),flush=True)
    mesh.visual.material.baseColorTexture=Image.fromarray(backing[::-1].copy())
    mesh.export(args.output)
    print("Saved",args.output,flush=True)


if __name__=="__main__":
    main()









