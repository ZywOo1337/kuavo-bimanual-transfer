"""Render model postures with KUAVO biped_s49 surface meshes. No connection to a robot."""

from advanced import *
from vtkmodules.vtkRenderingCore import (
    vtkRenderWindow,
    vtkRenderer,
    vtkActor,
    vtkPolyDataMapper,
    vtkWindowToImageFilter,
)
from vtkmodules.vtkIOGeometry import vtkSTLReader
from vtkmodules.vtkFiltersSources import (
    vtkCylinderSource,
    vtkSphereSource,
    vtkCubeSource,
    vtkLineSource,
)
from vtkmodules.vtkFiltersCore import vtkTubeFilter, vtkPolyDataNormals
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.util.numpy_support import vtk_to_numpy
import vtkmodules.vtkRenderingOpenGL2
from functools import lru_cache
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager

plt.rcParams["font.family"] = [
    "DejaVu Sans",
    next(
        (
            f
            for f in ["SimSun", "Microsoft YaHei", "Noto Sans CJK SC"]
            if f in {a.name for a in font_manager.fontManager.ttflist}
        ),
        "DejaVu Sans",
    ),
]
E = np.load(OUT / "segments_extra.npz")
P, Q = E["P"], E["Q"]
arms = [Arm(k) for k in "lr"]
blue = "#29668c"
orange = "#ce6434"
sea = "#138275"
steel = "#92a8b7"
dark = "#41515e"
colors = [blue, orange]


def rgb(col):
    return [int(col[i : i + 2], 16) / 255 for i in [1, 3, 5]]


w = vtkRenderWindow()
w.SetOffScreenRendering(1)
w.SetMultiSamples(8)
ren = vtkRenderer()
w.AddRenderer(ren)
ren.SetBackground(1, 1, 1)


@lru_cache(None)
def mesh(name):
    file = D / "meshes" / name
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        in (D / "mesh_sha256.txt").read_text()
    )
    s = vtkSTLReader()
    s.SetFileName(str(file))
    s.Update()
    normals = vtkPolyDataNormals()
    normals.SetInputConnection(s.GetOutputPort())
    normals.SetFeatureAngle(48)
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.Update()
    return normals


def item(obj, color, pos=None, R=None, opacity=1):
    m = vtkPolyDataMapper()
    m.SetInputConnection(obj.GetOutputPort())
    act = vtkActor()
    act.SetMapper(m)
    ren.AddActor(act)
    b = act.GetProperty()
    b.SetColor(*rgb(color))
    b.SetInterpolationToPhong()
    b.SetAmbient(0.24)
    b.SetDiffuse(0.76)
    b.SetSpecular(0.12)
    b.SetSpecularPower(30)
    b.SetOpacity(opacity)
    if pos is not None:
        T = np.eye(4)
        T[:3, 3] = pos
        if R is not None:
            T[:3, :3] = R
        mt = vtkMatrix4x4()
        mt.DeepCopy(T.ravel())
        act.SetUserMatrix(mt)
    return act


def shape(link, col, p, R):
    node = tree.find(f'.//link[@name="{link}"]/visual/geometry/mesh')
    item(mesh(Path(node.get("filename")).name), col, p, R)


def dot(p, r, col):
    s = vtkSphereSource()
    s.SetCenter(*p)
    s.SetRadius(r)
    s.SetThetaResolution(32)
    s.SetPhiResolution(24)
    item(s, col)


def line(p, r, col):
    if len(p) == 2:
        s = vtkLineSource()
        s.SetPoint1(*p[0])
        s.SetPoint2(*p[-1])
    else:
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray

        d = vtkPolyData()
        v = vtkPoints()
        c = vtkCellArray()
        c.InsertNextCell(len(p))
        for x in p:
            c.InsertCellPoint(v.InsertNextPoint(*x))
        d.SetPoints(v)
        d.SetLines(c)
    t = vtkTubeFilter()
    if len(p) == 2:
        t.SetInputConnection(s.GetOutputPort())
    else:
        t.SetInputData(d)
    t.SetRadius(r)
    t.SetNumberOfSides(16)
    t.CappingOn()
    item(t, col)


def scene(
    config=(None, None),
    marks=None,
    curves=None,
    eye=(1.55, 1.05, 1.04),
    focus=(0.265, 0, 0.24),
    scale=0.54,
    aspect=1.25,
    view=False,
):
    ren.RemoveAllViewProps()
    shape("base_link", "#b5c2cc", np.zeros(3), np.eye(3))
    for k, a in enumerate(arms):
        v = config[k] if config[k] is not None else a.ready
        R = np.eye(3)
        p = np.zeros(3)
        for i, angle in enumerate(v):
            p += R @ a.t[i]
            R = R @ (
                np.eye(3) + np.sin(angle) * a.rot[i] + (1 - np.cos(angle)) * a.sq[i]
            )
            col = (
                (
                    colors[k]
                    if i in (0, 2, 4, 6)
                    else ("#a3c3d8" if k == 0 else "#efbb97")
                )
                if config[k] is not None
                else ("#98a9ba" if i % 2 == 0 else "#d3dce1")
            )
            shape(f"zarm_{a.side}{i + 1}_link", col, p.copy(), R)
        if marks is not None and config[k] is not None:
            for t in np.arange(0.56, 0.98, 0.085):
                line(
                    [p + t * R @ a.t[-1], p + (t + 0.044) * R @ a.t[-1]],
                    0.0036,
                    colors[k],
                )
            dot(p + R @ a.t[-1], 0.013, colors[k])
    if marks is not None:
        s = vtkCubeSource()
        s.SetCenter(0.43, 0, 0.078)
        s.SetXLength(0.44)
        s.SetYLength(0.84)
        s.SetZLength(0.016)
        item(s, "#eef2f4").GetProperty().SetAmbient(0.60)
        for y in np.arange(-0.4, 0.41, 0.08):
            line([(0.21, y, 0.086), (0.65, y, 0.086)], 0.00065, "#b4c4cc")
        for x in np.arange(0.26, 0.63, 0.08):
            line([(x, -0.42, 0.086), (x, 0.42, 0.086)], 0.00065, "#b4c4cc")
        for pos, col in zip(marks, [blue, sea, orange]):
            s = vtkCylinderSource()
            s.SetResolution(52)
            s.SetRadius(0.034)
            s.SetHeight(0.006)
            item(s, col, pos, np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]))
    if curves:
        for p, col in curves:
            line(p, 0.0048, col)
            dot(p[0], 0.008, col)
            dot(p[-1], 0.008, col)
            for i in [0, -1]:
                line([p[i], [*p[i, :2], 0.09]], 0.0013, steel)
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(*focus)
    cam.SetPosition(*eye)
    cam.SetViewUp(0, 0, 1)
    cam.ParallelProjectionOn()
    cam.SetParallelScale(scale)
    w.SetSize(round(1200 * aspect), 1200)
    ren.ResetCameraClippingRange()
    w.Render()
    cap = vtkWindowToImageFilter()
    cap.SetInput(w)
    cap.ReadFrontBufferOff()
    cap.Update()
    image = cap.GetOutput()
    return (
        vtk_to_numpy(image.GetPointData().GetScalars())
        .reshape(1200, -1, 3)[::-1]
        .copy()
    )


def plate(name, panels, ncol):
    m = len(panels) // ncol
    fig, aa = plt.subplots(
        m,
        ncol,
        figsize=(7.5, (7.5 / ncol / panels[0][0].shape[1] * 1200 + 0.32) * m),
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.002,
        right=0.998,
        bottom=0.005,
        top=1 - 0.29 / fig.get_figheight(),
        hspace=0.15,
        wspace=0.02,
    )
    for a, (im, t) in zip(aa.flat, panels):
        a.imshow(im)
        a.axis("off")
        a.set_title(t, fontsize=10.3, pad=2.5)
    fig.savefig(OUT / (name + ".png"), dpi=325, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def draw(k, id, site, mode, margin=0):
    f = np.load(OUT / f"reserve_{margin}.npz")
    a = Arm("lr"[k])
    a.hi -= np.deg2rad(margin)
    a.lo += np.deg2rad(margin)
    j = list(ids).index(site)
    mid = (P[id] + GRID[site]) * 0.5
    mid[2] = 0.18
    seq, valid = way(a, f["Q"][k, id, 1][None], f["h"][k, j, 1][None], mode, mid[None])
    assert valid[0]
    seq = seq[0][:: 1 if k == 0 else -1]
    return seq, a.fk(seq)[0]


def main():
    b = json.loads((D / "standing.json").read_text())["topics"]["/sensors_data_raw"][
        "first"
    ]["q_arms"]
    plate(
        "twins",
        [
            (
                scene(
                    c,
                    eye=(2, 0.73, 0.74),
                    focus=(0.13, 0, 0.196),
                    scale=0.477,
                    aspect=1.40,
                ),
                name,
            )
            for c, name in [
                (np.array(b).reshape(2, 7), "(a)  实机关节首帧重建"),
                ([a.ready for a in arms], "(b)  数值实验准备姿态"),
            ]
        ],
        2,
    )
    for k in (0, 1):
        id = [3, 7][k]
        seq, p = draw(k, id, 85, 1)
        marks = [P[3], GRID[85], P[7]]
        items = []
        for it, v in enumerate([0, 20, 40, 60, 80]):
            if v == 20:
                continue
            c = [None, None]
            c[k] = seq[v]
            im = scene(
                c,
                marks,
                [(p, colors[k])],
                eye=(1.9, (-1 if k else 1) * 0.97, 1.47),
                focus=(0.22, 0, 0.24),
                scale=0.48,
                aspect=1.31,
            )
            items.append(
                (
                    im,
                    "("
                    + chr(97 + len(items))
                    + ")   "
                    + ["左臂", "右臂"][k]
                    + "   t = "
                    + str(v / 80),
                )
            )
        plate(["left", "right"][k] + "seq", items, 2)
    pans = []
    for i, (h, b, n) in enumerate(
        [(85, 0, "初选直连"), (123, 0, "换位直连"), (85, 1, "原位抬升")]
    ):
        seq, p = draw(1, 7, h, b)
        pans.append(
            (
                scene(
                    (None, seq[40]),
                    [P[3], GRID[h], P[7]],
                    [(p, orange)],
                    eye=(1.77, -0.56, 0.88),
                    focus=(0.30, -0.10, 0.25),
                    scale=0.493,
                    aspect=1.20,
                ),
                f"({chr(97 + i)})  {n}  H{h}",
            )
        )
    plate("triple", pans, 3)
    pans = []
    for k in range(2):
        for margin in (0, 2):
            f = np.load(OUT / f"reserve_{margin}.npz")
            c = [None, None]
            c[k] = f["h"][k, 4, 1]
            im = scene(
                c,
                [P[3], GRID[85], P[7]],
                eye=(1.78, (-1 if k else 1) * 0.90, 0.94),
                focus=(0.15, (1 if not k else -1) * 0.13, 0.31),
                scale=0.355,
                aspect=1.40,
            )
            pans.append(
                (
                    im,
                    "("
                    + chr(97 + len(pans))
                    + ")   "
                    + ["左臂", "右臂"][k]
                    + f"   /   内缩 {margin}°",
                )
            )
    plate("respose", pans, 2)
    w.Finalize()


if __name__ == "__main__":
    main()
