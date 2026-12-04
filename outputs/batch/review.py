"""Inspect Hunyuan rack meshes and render the final GLB from fixed camera views."""
import argparse
import csv


from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import trimesh
from scipy.ndimage import binary_fill_holes
from custom_rasterizer import interpolate, rasterize

from prepare import BATCH, load_records, reference
from photo_alignment import camera_fit, photo

VIEWS = {
    "Side A": (0, .04, 1),
    "Top": (0, 1, .015),
    "Side B": (0, .04, -1),
    "Heel": (1, .18, .05),
    "Toe": (-1, .18, .05),
    "Sole": (0, -1, .015),
    "Quarter A": (-.8, .42, .8),
    "Quarter B": (.8, .42, -.8),
}
BACKDROP = np.array([236, 239, 242], dtype=np.uint8)


def project(mesh, direction, size):
    return project_vertices(mesh.vertices, mesh.faces, direction, size)


def project_vertices(vertices, indices, direction, size):
    eye = np.array(direction, dtype=float)
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 1, 0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    xyz = vertices - (vertices.max(axis=0) + vertices.min(axis=0)) * .5
    projection = xyz @ np.array([right, up, -eye]).T
    projection *= 1.72 / np.max(np.ptp(projection[:, :2], axis=0))
    verts = torch.tensor(np.column_stack([projection, np.ones(len(xyz))])[None], dtype=torch.float32)
    faces = torch.from_numpy(indices.astype(np.int32, copy=False))
    ids, bary = rasterize(verts, faces, (size, size))
    return ids, bary, faces, eye, up


def render(mesh, direction, size=260):
    ids, bary, faces, eye, up = project(mesh, direction, size)
    inside = ids.numpy() > 0
    vertex_normals = torch.tensor(mesh.vertex_normals[None], dtype=torch.float32)
    normals = interpolate(vertex_normals, ids, bary, faces)[0].numpy()
    light = eye * .75 + up * .35
    light /= np.linalg.norm(light)
    lighting = np.clip(normals @ light, 0, 1)[..., None]
    material = getattr(mesh.visual, "material", None)
    texture = getattr(material, "baseColorTexture", None)
    if texture is not None:
        rgb = np.asarray(texture.convert("RGB"))
        uv = interpolate(torch.tensor(mesh.visual.uv[None], dtype=torch.float32), ids, bary, faces)[0].numpy()
        u = np.clip(uv[..., 0], 0, 1) * (rgb.shape[1]-1)
        v = (1 - np.clip(uv[..., 1], 0, 1)) * (rgb.shape[0]-1)
        result = cv2.remap(rgb, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        result = result * (.80 + .20 * lighting)
    else:
        result = np.array([180, 204, 222]) * (.42 + .58 * lighting)
    result[~inside] = BACKDROP
    return Image.fromarray(result[::-1].astype(np.uint8))


def level_orientation(mesh):
    """Align the long axis and the broad underside using only a rotation."""
    centers = mesh.triangles_center
    area = mesh.area_faces
    covariance = np.cov(centers.T, aweights=area)
    _, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, -1]
    axis *= np.sign(axis[0]) or 1
    up = np.array([0., 1., 0.])
    up -= axis * (axis @ up)
    up /= np.linalg.norm(up)
    right = np.cross(axis, up)
    length_axis = mesh.vertices @ axis
    low, high = np.quantile(length_axis, [.04, .96])
    visible = (centers @ axis >= low) & (centers @ axis <= high)
    normals = mesh.face_normals
    area_total = area.sum()

    def fit(roll, pitch):
        radians, inclination = np.radians((roll, pitch))
        candidate = (up*np.cos(radians) + right*np.sin(radians))*np.cos(inclination)
        candidate += axis*np.sin(inclination)
        heights = mesh.vertices @ candidate
        floor, middle = np.quantile(heights, [.02, .30])
        flatness = np.clip((-normals @ candidate - .65) / .35, 0, 1)
        under = centers @ candidate <= floor + .87 * (middle - floor)
        score = np.sum(area * flatness * under * visible) / area_total
        score *= 1 - abs(roll) / 300 - abs(pitch) / 260
        return score, roll, pitch, candidate

    _, roll, _, _ = max((fit(roll, 0) for roll in range(-75, 76, 5)), key=lambda trial: trial[0])
    score, roll, pitch, up = max((fit(roll, pitch) for pitch in range(-20, 21, 4)), key=lambda trial: trial[0])
    axis -= up * (axis @ up)
    axis /= np.linalg.norm(axis)
    right = np.cross(axis, up)
    rotation = np.vstack((axis, up, right))
    transform = np.eye(4)
    transform[:3, :3] = rotation
    posed = mesh.copy()
    posed.apply_transform(transform)
    return posed, roll, pitch, score


def normal_frame(axis, vertical):
    top = vertical / np.linalg.norm(vertical)
    horizontal = axis - top * (axis @ top)
    horizontal /= np.linalg.norm(horizontal)
    return np.stack((horizontal, top, np.cross(horizontal, top)))


def use_frame(mesh, frame):
    result = mesh.copy()
    transform = np.eye(4)
    transform[:3, :3] = frame
    result.apply_transform(transform)
    return result


def collar_signal(vertices, indices):
    ids, bary, faces, _, _ = project_vertices(vertices, indices, (0, 1, .001), 108)
    images = ids.numpy() > 0
    if np.count_nonzero(images) < 16:
        return 0., 0.
    depth = interpolate(torch.tensor(vertices[None,:,1:2], dtype=torch.float32),
                        ids, bary, faces)[0,:,:,0].numpy()
    _, x = np.nonzero(images)
    left, right = x.min(), x.max()
    values = np.zeros(108)
    length = max(np.ptp(vertices[:, 0]), 1e-8)
    for col in range(left, right+1):
        line = np.flatnonzero(images[:,col])
        if len(line) < 8:
            continue
        start, end = line[0], line[-1]+1
        width = end-start
        low_edge = depth[start+int(.14*width):start+int(.32*width),col]
        mid = depth[start+int(.36*width):start+int(.64*width),col]
        high_edge = depth[start+int(.68*width):start+int(.86*width),col]
        if len(mid) and len(low_edge) and len(high_edge):
            walls = min(np.median(low_edge), np.median(high_edge))
            values[col] = max(0, walls - np.median(mid)) / length
    width = right-left+1
    toe = values[left+int(.08*width):left+int(.47*width)]
    heel = values[left+int(.53*width):left+int(.92*width)]
    return tuple(float(np.quantile(section, .65)) if len(section) else 0.0 for section in (toe, heel))


def upright(mesh):
    centers = mesh.triangles_center
    area = mesh.area_faces
    covariance = np.cov(centers.T, aweights=area)
    _, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, -1]
    axis *= np.sign(axis[0]) or 1
    reference = np.array([0., 1., 0.])
    reference -= axis * (axis @ reference)
    reference /= np.linalg.norm(reference)
    side = np.cross(axis, reference)
    candidates = []
    normals = mesh.face_normals
    indices = mesh.faces.astype(np.int32)
    for roll in range(-180,180,15):
        theta = np.radians(roll)
        up = reference * np.cos(theta) + side * np.sin(theta)
        frame = normal_frame(axis, up)
        vertices = mesh.vertices @ frame.T
        bottom, mid = np.quantile(vertices[:,1],[.025,.28])
        near_floor = centers @ up < bottom + .9*(mid-bottom)
        flatness = np.clip((-normals @ up - .65) / .35, 0, 1)
        support = np.average(near_floor * flatness, weights=area)
        front, rear = collar_signal(vertices, indices)
        score = support + 2.0 * max(front, rear) - abs(roll)*.00004
        candidates.append((score, roll, support, front, rear, frame))
    score, roll, floor, front, rear, frame = max(candidates, key=lambda option: option[0])
    if front > rear + .017:
        frame = frame.copy()
        frame[[0,2]] *= -1
    return use_frame(mesh,frame), (roll, floor, front, rear, score)


def side_openings(mesh):
    reports = []
    for azimuth in (0, 24, 70, 110, 156, 180, 204, 250, 290, 336):
        yaw = np.radians(azimuth)
        for elevation in (0, .14):
            ids, *_ = project(mesh, (np.sin(yaw), elevation, np.cos(yaw)), 160)
            mask = ids.numpy() > 0
            voids = binary_fill_holes(mask) & ~mask
            count, _, info, _ = cv2.connectedComponentsWithStats(voids.astype(np.uint8))
            area = max(info[1:count, cv2.CC_STAT_AREA], default=0)
            reports.append((area / max(1, mask.sum()), azimuth))
    return max(reports)

def stats(mesh, references, check_pose=False):
    main = max(mesh.split(only_watertight=False), key=lambda part: len(part.faces))
    if not main.is_volume:
        raise ValueError("principal component does not enclose a volume")
    posed, roll, pitch, floor = level_orientation(main)
    orientation = "sole"
    if check_pose:
        try:
            alternate, (new_roll, new_floor, front, rear, _) = upright(main)
            old_collar = max(collar_signal(posed.vertices, posed.faces))
            delta = abs((new_roll - roll + 180) % 360 - 180)
            if delta >= 25 and new_floor >= .075 and max(front, rear) > old_collar + .014:
                posed, roll, pitch, floor = alternate, new_roll, 0, new_floor
                orientation = "collar"
        except (ValueError, np.linalg.LinAlgError, MemoryError) as error:
            print("Retaining sole-based orientation:", error, flush=True)
    length, height, width = posed.extents
    box_fill = posed.volume / np.prod(posed.extents)
    hole, hole_yaw = side_openings(posed)
    roughness = np.mean(posed.face_adjacency_angles)
    euler = posed.euler_number
    fit = [camera_fit(posed, color, is_top, include_overlap=True, verbose=False)[3]
           for color, is_top in references]
    fit_score = min(fit, default=0)
    x, y, _ = posed.vertices.T
    across_length = (x - x.min()) / length
    forefoot = y[(across_length > .055) & (across_length < .24)]
    midfoot = y[(across_length > .32) & (across_length < .70)]
    toe_rise = (np.quantile(forefoot, .07)-np.quantile(midfoot, .07))/length if len(forefoot) and len(midfoot) else 0
    flags = []
    if box_fill < .15 or height / length < .22 or width / length < .18 or height / width < .53:
        flags.append("collapsed_or_flat")
    if hole > .009:
        flags.append("sidewall_opening")
    if euler < -24:
        flags.append("many_handles")
    if floor < .055:
        flags.append("weak_sole_plane")
    if height / length > .59:
        flags.append("tall_or_misoriented")
    if fit_score < .74:
        flags.append("capture_silhouette_mismatch")
    if toe_rise > .17:
        flags.append("raised_toe")
    score = .6 * box_fill + floor - 4 * hole - .16 * roughness - .004 * abs(2-euler)
    score += .42 * (fit_score - .8) - .3 * max(toe_rise - .09, 0)
    return posed, dict(box_fill=round(box_fill, 4), length_height=round(height / length, 4),
                      length_width=round(width / length, 4), side_opening=round(hole, 4), side_opening_yaw=hole_yaw,
                      euler=euler, roll=int(roll), pitch=int(pitch), sole_support=round(floor, 4),
                      toe_rise=round(toe_rise, 4), silhouette_fit=round(fit_score, 4),
                      orientation=orientation, score=round(score, 4), flags=";".join(flags))


def inspect(check_pose):
    stage = BATCH / "review"
    stage.mkdir(exist_ok=True)
    candidates = BATCH / "candidates"
    selected = BATCH / "selected-geometry"
    selected.mkdir(exist_ok=True)
    rows = []
    for shoe in load_records():
        key = shoe["id"]
        refs = [(photo(path, angle, 144), is_top)
                for camera, is_top in (("gige1", False), ("gige2", True))
                for path, angle in [reference(shoe, camera)] if path.is_file()]
        entries = []
        for path in sorted(candidates.glob(f"{key}-*.glb")):
            try:
                mesh = trimesh.load(path, force="mesh")
                posed, values = stats(mesh, refs, check_pose)
                mark = "-upright" if values["orientation"] == "collar" else ""
                entries.append((path.stem + mark, posed, values))
            except ValueError as error:
                print(path.name, str(error), flush=True)
        if not entries:
            rows.append(dict(id=key, name=shoe["name"], candidate="", flags="generation_failed"))
            continue
        name, posed, values = max(entries, key=lambda x: (not x[2]["flags"], x[2]["score"]))
        dst = selected / f"{name}.glb"
        posed.export(dst)
        preview = make_sheet(posed, 195)
        preview.save(stage / f"{key}-geometry.png")
        rows.append(dict(id=key, name=shoe["name"], candidate=name, **values))
        print(key, name, values, flush=True)
    path = stage / "geometry.csv"
    keys = ["id", "name", "candidate", "box_fill", "length_height", "length_width", "side_opening", "side_opening_yaw",
            "euler", "roll", "pitch", "sole_support", "toe_rise", "silhouette_fit", "orientation", "score", "flags"]
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def make_sheet(mesh, size=230):
    sheet = Image.new("RGB", (size*4, (size+20)*2), "#eceff2")
    draw = ImageDraw.Draw(sheet)
    for index, (name, camera) in enumerate(VIEWS.items()):
        x, y = index%4*size, index//4*(size+20)
        sheet.paste(render(mesh, camera, size), (x, y))
        draw.text((x+8, y+size+2), name, fill="#1a2029")
    return sheet


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path)
    parser.add_argument("--collar-pose", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.render:
        mesh = trimesh.load(args.render, force="mesh", process=False)
        make_sheet(mesh).save(args.output or args.render.with_suffix(".png"))
    else:
        inspect(args.collar_pose)









