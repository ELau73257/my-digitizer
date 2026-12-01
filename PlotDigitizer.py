"""
Plot Digitizer - NE111 Project
Extract x-y data from an image of a graph.

Run locally:   streamlit run streamlit_app.py
Requirements:  see requirements.txt
"""

import csv
import hashlib
import io
import math

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#00a3a3", "#f032e6", "#8a9a00", "#9a6324", "#800000",
]
CAL_KEYS = ["O", "X", "Y"]
CAL_NAMES = {
    "O": "Origin (where the axes cross)",
    "X": "A labelled point on the X axis",
    "Y": "A labelled point on the Y axis",
}
CAL_COLOR = (20, 20, 20)
MODE_CAL = "1 · Calibrate axes"
MODE_ADD = "2 · Add points"
MODE_DEL = "Delete points"
UPLOAD_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"]


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
def normalize_image(img: Image.Image) -> Image.Image:
    """Convert any PIL image (colour, greyscale, 16-bit, palette, alpha,
    animated GIF, multi-page TIFF) into a plain 8-bit RGB image."""
    try:
        img.seek(0)  # first frame of GIF / first page of TIFF
    except (EOFError, AttributeError):
        pass
    try:
        img = ImageOps.exif_transpose(img)  # respect phone-camera rotation
    except Exception:
        pass

    mode = img.mode
    if mode in ("I", "F") or mode.startswith("I;16"):
        # high bit-depth greyscale scans: stretch to 0-255
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        scaled = np.zeros_like(arr) if hi <= lo else (arr - lo) / (hi - lo) * 255.0
        img = Image.fromarray(scaled.astype(np.uint8), mode="L")
        mode = "L"
    if mode == "1":
        img = img.convert("L")
        mode = "L"

    has_alpha = mode in ("RGBA", "LA", "PA") or (
        mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    return img.convert("RGB")


def load_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return normalize_image(img)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def make_sample_image() -> Image.Image:
    """A slightly rotated example plot with two data series."""
    W, H = 820, 600
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 110, 510, 770, 60  # axis box in pixels
    f_small, f_big = _font(16), _font(20)

    def to_px(x, y):
        return x0 + (x1 - x0) * x / 10.0, y0 + (y1 - y0) * y / 100.0

    for i in range(0, 11, 2):  # x ticks / grid
        px, _ = to_px(i, 0)
        d.line([(px, y0), (px, y1)], fill=(225, 225, 225))
        d.line([(px, y0), (px, y0 + 8)], fill="black", width=2)
        d.text((px - 6, y0 + 12), str(i), fill="black", font=f_small)
    for j in range(0, 101, 20):  # y ticks / grid
        _, py = to_px(0, j)
        d.line([(x0, py), (x1, py)], fill=(225, 225, 225))
        d.line([(x0 - 8, py), (x0, py)], fill="black", width=2)
        d.text((x0 - 45, py - 9), str(j), fill="black", font=f_small)
    d.line([(x0, y0), (x1, y0)], fill="black", width=3)
    d.line([(x0, y0), (x0, y1)], fill="black", width=3)
    d.text(((x0 + x1) / 2 - 40, y0 + 42), "Time (s)", fill="black", font=f_big)
    d.text((15, 25), "Distance (m)", fill="black", font=f_big)

    xs = np.linspace(0, 10, 60)
    series = [
        (xs**2, (31, 119, 180), "y = x^2"),
        (40 + 50 * np.sin(xs / 1.6) * np.exp(-xs / 12), (214, 39, 40), "damped"),
    ]
    for k, (ys, col, label) in enumerate(series):
        pts = [to_px(x, y) for x, y in zip(xs, ys)]
        d.line(pts, fill=col, width=3)
        for x, y in zip(xs[::6], ys[::6]):
            px, py = to_px(x, y)
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col)
        d.line([(x0 + 30, y1 + 20 + 28 * k), (x0 + 70, y1 + 20 + 28 * k)], fill=col, width=3)
        d.text((x0 + 80, y1 + 10 + 28 * k), label, fill="black", font=f_small)

    # simulate a crooked scan
    return img.rotate(3.0, resample=Image.BICUBIC, expand=True, fillcolor="white")


# ----------------------------------------------------------------------------
# Calibration maths
# ----------------------------------------------------------------------------
def parse_float(text):
    try:
        v = float(str(text).strip().replace(",", ""))
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def to_lin(v, is_log):
    return math.log10(v) if is_log else v


def from_lin(u, is_log):
    return 10.0 ** u if is_log else u


def compute_calibration(cal_px, vals, xlog, ylog):
    """Build an affine map pixel -> (linearised) data space.

    cal_px : {"O": (px,py), "X": (px,py), "Y": (px,py)}
    vals   : {"x0","y0","x1","y1"} numbers.  O = (x0,y0), X = (x1,y0), Y = (x0,y1)

    Because the map is a full affine transform, rotated (and slightly skewed)
    scans are handled automatically. Returns (M 2x3, error-message).
    """
    if any(cal_px.get(k) is None for k in CAL_KEYS):
        return None, "Place all three calibration points on the image."
    if any(vals.get(k) is None for k in ("x0", "y0", "x1", "y1")):
        return None, "Enter a number for every calibration value."
    x0, y0, x1, y1 = vals["x0"], vals["y0"], vals["x1"], vals["y1"]
    if xlog and (x0 <= 0 or x1 <= 0):
        return None, "Log X axis: calibration X values must be greater than 0."
    if ylog and (y0 <= 0 or y1 <= 0):
        return None, "Log Y axis: calibration Y values must be greater than 0."
    if x0 == x1:
        return None, "The origin X value and the X-axis point value must differ."
    if y0 == y1:
        return None, "The origin Y value and the Y-axis point value must differ."

    A = np.array([[*cal_px[k], 1.0] for k in CAL_KEYS], dtype=float)
    if abs(np.linalg.det(A)) < 1e-6:
        return None, "Calibration points are in a straight line - spread them out."
    tx = np.array([to_lin(x0, xlog), to_lin(x1, xlog), to_lin(x0, xlog)])
    ty = np.array([to_lin(y0, ylog), to_lin(y0, ylog), to_lin(y1, ylog)])
    M = np.vstack([np.linalg.solve(A, tx), np.linalg.solve(A, ty)])
    return M, None


def pixel_to_data(M, px, py, xlog, ylog):
    u, v = M @ np.array([px, py, 1.0])
    return from_lin(u, xlog), from_lin(v, ylog)


def data_to_pixel(M, x, y, xlog, ylog):
    if (xlog and x <= 0) or (ylog and y <= 0):
        return None
    target = np.array([to_lin(x, xlog), to_lin(y, ylog)]) - M[:, 2]
    px, py = np.linalg.solve(M[:, :2], target)
    return float(px), float(py)


def axis_angles(cal_px):
    """Rotation of the x axis and angle between the axes (degrees)."""
    O, X, Y = (np.array(cal_px[k], dtype=float) for k in CAL_KEYS)
    vx, vy = X - O, Y - O
    rot = math.degrees(math.atan2(-vx[1], vx[0]))
    cosang = np.dot(vx, vy) / (np.linalg.norm(vx) * np.linalg.norm(vy) + 1e-12)
    between = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
    return rot, between


# ----------------------------------------------------------------------------
# CSV export
# ----------------------------------------------------------------------------
def fmt(v):
    return f"{v:.8g}"


def build_csv(series, xlabel, ylabel):
    """series: list of (name, [(x, y), ...]).

    Row 1: dataset names, Row 2: axis names, then x,y values.
    Several datasets are placed side by side (two columns each)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([c for name, _ in series for c in (name, "")])
    w.writerow([c for _ in series for c in (xlabel, ylabel)])
    n = max((len(p) for _, p in series), default=0)
    for i in range(n):
        row = []
        for _, pts in series:
            row += [fmt(pts[i][0]), fmt(pts[i][1])] if i < len(pts) else ["", ""]
        w.writerow(row)
    return buf.getvalue()


def safe_filename(name):
    keep = "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip()
    return (keep or "dataset").replace(" ", "_")


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
def new_dataset(name=None):
    ss = st.session_state
    i = ss.next_id
    ss.next_id += 1
    color = PALETTE[ss.color_counter % len(PALETTE)]
    ss.color_counter += 1
    if not name:
        taken = {d["name"] for d in ss.datasets}
        n = len(ss.datasets) + 1
        while f"Dataset {n}" in taken:
            n += 1
        name = f"Dataset {n}"
    return {"id": i, "name": name, "color": color, "points": []}


def init_state():
    ss = st.session_state
    defaults = dict(
        img=None, img_id=None, img_name="", next_id=1, color_counter=0,
        calib={k: None for k in CAL_KEYS}, datasets=[], active_id=None,
        version=0, last_click=None, flash=None, mode=MODE_CAL,
        cal_x0="", cal_y0="", cal_x1="", cal_y1="",
        xlabel="x", ylabel="y", xscale="Linear", yscale="Linear",
        zoom=1.0, cx=50, cy=50,
    )
    for k, v in defaults.items():
        if k not in ss:
            ss[k] = v
    if not ss.datasets:
        ds = new_dataset()
        ss.datasets = [ds]
        ss.active_id = ds["id"]


def reset_work():
    """Called when a new image is loaded."""
    ss = st.session_state
    ss.calib = {k: None for k in CAL_KEYS}
    ss.color_counter = 0
    ss.datasets = []
    ds = new_dataset()
    ss.datasets, ss.active_id = [ds], ds["id"]
    ss.version += 1
    ss.mode = MODE_CAL
    ss.zoom, ss.cx, ss.cy = 1.0, 50, 50
    for k in ("cal_x0", "cal_y0", "cal_x1", "cal_y1"):
        ss[k] = ""


def active_ds():
    ss = st.session_state
    for ds in ss.datasets:
        if ds["id"] == ss.active_id:
            return ds
    ss.active_id = ss.datasets[0]["id"]
    return ss.datasets[0]


def bump():
    st.session_state.version += 1


def current_calibration():
    ss = st.session_state
    vals = {k: parse_float(ss[f"cal_{k}"]) for k in ("x0", "y0", "x1", "y1")}
    return compute_calibration(
        ss.calib, vals, ss.xscale == "Logarithmic", ss.yscale == "Logarithmic"
    )


# ---------------- callbacks ----------------
def cb_set_mode(mode):
    st.session_state.mode = mode


def cb_clear_cal_point(key):
    st.session_state.calib[key] = None
    st.session_state.mode = MODE_CAL


def cb_reset_calibration():
    st.session_state.calib = {k: None for k in CAL_KEYS}
    st.session_state.mode = MODE_CAL


def cb_add_dataset():
    ss = st.session_state
    name = ss.get("new_ds_name", "").strip()
    existing = {d["name"] for d in ss.datasets}
    ds = new_dataset(name or None)
    while ds["name"] in existing:
        ds["name"] += " (new)"
    ss.datasets.append(ds)
    ss.active_id = ds["id"]
    ss.new_ds_name = ""
    if ss.mode == MODE_DEL:
        ss.mode = MODE_ADD
    bump()


def cb_rename(ds_id):
    ss = st.session_state
    name = ss.get(f"rename_{ds_id}", "").strip()
    for ds in ss.datasets:
        if ds["id"] == ds_id and name:
            ds["name"] = name


def cb_undo():
    ds = active_ds()
    if ds["points"]:
        ds["points"].pop()
        bump()


def cb_clear_points():
    active_ds()["points"] = []
    bump()


def cb_delete_dataset():
    ss = st.session_state
    ss.datasets = [d for d in ss.datasets if d["id"] != ss.active_id]
    if not ss.datasets:
        ss.datasets = [new_dataset()]
    ss.active_id = ss.datasets[-1]["id"]
    bump()


def cb_load_sample():
    ss = st.session_state
    ss.img = make_sample_image()
    ss.img_id = "sample"
    ss.img_name = "sample_plot.png"
    reset_work()
    ss.xlabel, ss.ylabel = "Time (s)", "Distance (m)"
    ss.xscale = ss.yscale = "Linear"


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def render_view(img, zoom, cx, cy, disp_w, M, show_lines):
    """Crop/zoom the image to the display size and draw all markers.
    Returns (view_image, from_display_fn, scale)."""
    W, H = img.size
    cw, ch = W / zoom, H / zoom
    left = min(max(cx / 100 * W - cw / 2, 0), W - cw)
    top = min(max(cy / 100 * H - ch / 2, 0), H - ch)
    scale = disp_w / cw
    disp_h = max(1, int(round(ch * scale)))
    view = img.resize((disp_w, disp_h), Image.LANCZOS, box=(left, top, left + cw, top + ch))
    d = ImageDraw.Draw(view)

    def to_disp(px, py):
        return (px - left) * scale, (py - top) * scale

    def from_disp(dx, dy):
        return left + dx / scale, top + dy / scale

    ss = st.session_state
    # calibration axes + markers
    cal = ss.calib
    font = _font(15)
    if cal["O"] is not None:
        for k in ("X", "Y"):
            if cal[k] is not None:
                d.line([to_disp(*cal["O"]), to_disp(*cal[k])], fill=(0, 150, 255), width=1)
    for k in CAL_KEYS:
        if cal[k] is None:
            continue
        x, y = to_disp(*cal[k])
        r = 11
        for col, wdt in (((255, 255, 255), 5), (CAL_COLOR, 2)):
            d.line([(x - r, y), (x + r, y)], fill=col, width=wdt)
            d.line([(x, y - r), (x, y + r)], fill=col, width=wdt)
        d.rectangle([x + 6, y - 24, x + 22, y - 6], fill=(255, 235, 59), outline=CAL_COLOR)
        d.text((x + 9, y - 23), k, fill=CAL_COLOR, font=font)

    # data points
    aid = ss.active_id
    for ds in ss.datasets:
        pts = [to_disp(*p) for p in ds["points"]]
        if show_lines and len(pts) > 1:
            d.line(pts, fill=ds["color"], width=2)
        r = 6 if ds["id"] == aid else 5
        for x, y in pts:
            if -r <= x <= disp_w + r and -r <= y <= disp_h + r:
                d.ellipse([x - r, y - r, x + r, y + r], fill=ds["color"], outline="white", width=2)
    return view, from_disp, scale


# ----------------------------------------------------------------------------
# Click handling
# ----------------------------------------------------------------------------
def handle_click(px, py, scale):
    ss = st.session_state
    W, H = ss.img.size
    if not (0 <= px <= W and 0 <= py <= H):
        return
    mode = ss.mode
    if mode == MODE_CAL:
        missing = [k for k in CAL_KEYS if ss.calib[k] is None]
        if missing:
            ss.calib[missing[0]] = (px, py)
        else:  # all placed: move the nearest one (fine tuning)
            k = min(CAL_KEYS, key=lambda c: math.dist(ss.calib[c], (px, py)))
            ss.calib[k] = (px, py)
        if all(ss.calib[k] is not None for k in CAL_KEYS) and current_calibration()[0] is not None:
            ss.pending_mode = MODE_ADD
            ss.flash = ("success", "Calibration complete - now click on your data points.")
    elif mode == MODE_ADD:
        if current_calibration()[0] is None:
            ss.flash = ("warning", "Finish the calibration before adding points.")
            ss.pending_mode = MODE_CAL
            return
        active_ds()["points"].append((px, py))
        bump()
    elif mode == MODE_DEL:
        ds = active_ds()
        if not ds["points"]:
            return
        dists = [math.dist(p, (px, py)) for p in ds["points"]]
        i = int(np.argmin(dists))
        if dists[i] * scale <= 15:  # within 15 screen pixels
            ds["points"].pop(i)
            bump()
        else:
            ss.flash = ("info", f"No point of '{ds['name']}' close to that click.")


# ----------------------------------------------------------------------------
# UI sections
# ----------------------------------------------------------------------------
def sidebar():
    ss = st.session_state
    with st.sidebar:
        st.header("1 · Image")
        up = st.file_uploader(
            "Upload a plot image", type=UPLOAD_TYPES,
            help="PNG, JPG, GIF, TIFF, BMP or WEBP - colour or greyscale.",
        )
        if up is not None:
            data = up.getvalue()
            fid = hashlib.md5(data).hexdigest()
            if fid != ss.img_id:
                try:
                    ss.img = load_image(data)
                    ss.img_id, ss.img_name = fid, up.name
                    reset_work()
                except Exception as e:  # corrupt / unsupported file
                    st.error(f"Could not read this image: {e}")
        st.button("Try a sample plot", on_click=cb_load_sample, width="stretch")
        if ss.img is not None:
            w, h = ss.img.size
            st.caption(f"Loaded **{ss.img_name}** · {w} × {h} px")

        st.header("2 · Axes")
        st.text_input("X axis name", key="xlabel")
        st.text_input("Y axis name", key="ylabel")
        c1, c2 = st.columns(2)
        c1.radio("X scale", ["Linear", "Logarithmic"], key="xscale")
        c2.radio("Y scale", ["Linear", "Logarithmic"], key="yscale")

        st.header("View")
        disp_w = st.slider("Image display width (px)", 400, 1400, 760, 20)
        show_lines = st.checkbox("Connect points with lines", value=False)
    return disp_w, show_lines


def welcome():
    st.info("Upload an image of a graph in the sidebar, or click **Try a sample plot**.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("#### 1 · Calibrate\nClick the **origin**, then a point on the **X axis**, "
                "then a point on the **Y axis**, and type the values at those points.")
    c2.markdown("#### 2 · Digitize\nCreate a dataset for each curve and click on its points. "
                "Edit, undo or delete points at any time.")
    c3.markdown("#### 3 · Export\nCheck the table and the preview chart, then download "
                "everything as a CSV file.")


def calibration_panel(M, err):
    ss = st.session_state
    st.subheader("Calibration")
    nxt = next((k for k in CAL_KEYS if ss.calib[k] is None), None)
    for k in CAL_KEYS:
        c1, c2 = st.columns([5, 2], vertical_alignment="center")
        if ss.calib[k] is not None:
            c1.markdown(f"✅ **{k}** - {CAL_NAMES[k]}")
            c2.button("Redo", key=f"redo_{k}", on_click=cb_clear_cal_point, args=(k,))
        elif k == nxt:
            c1.markdown(f"👉 **{k}** - {CAL_NAMES[k]}  \n*click it on the image*")
        else:
            c1.markdown(f"⬜ **{k}** - {CAL_NAMES[k]}")

    st.markdown("**Values at those points**")
    xl, yl = ss.xlabel or "x", ss.ylabel or "y"
    c1, c2 = st.columns(2)
    c1.text_input(f"Origin: {xl}", key="cal_x0", placeholder="e.g. 0")
    c2.text_input(f"Origin: {yl}", key="cal_y0", placeholder="e.g. 0")
    c1.text_input(f"X-axis point: {xl}", key="cal_x1", placeholder="e.g. 10")
    c2.text_input(f"Y-axis point: {yl}", key="cal_y1", placeholder="e.g. 100")
    st.caption("Tip: on log axes the origin is not 0 - enter the real value "
               "there (e.g. 1 or 0.01). Scientific notation like 1e-3 works.")

    if M is not None:
        rot, between = axis_angles(ss.calib)
        st.success(f"Calibrated. Image rotation ≈ {rot:+.2f}°, angle between axes ≈ {between:.1f}°.")
        if abs(between - 90) > 5:
            st.warning("Axes are not perpendicular - double-check the calibration points.")
        st.button("Start adding points →", type="primary", on_click=cb_set_mode,
                  args=(MODE_ADD,), width="stretch")
    elif any(ss.calib[k] is not None for k in CAL_KEYS) or any(
        ss[f"cal_{k}"] for k in ("x0", "y0", "x1", "y1")
    ):
        st.warning(err)
    st.button("Reset calibration", on_click=cb_reset_calibration)
    st.caption("When all three points are placed, clicking the image moves the nearest one.")


def dataset_editor(M, xlog, ylog):
    ss = st.session_state
    st.subheader("Datasets")

    legend = " ".join(
        f"<span style='display:inline-block;margin:2px 10px 2px 0'>"
        f"<span style='display:inline-block;width:12px;height:12px;border-radius:50%;"
        f"background:{d['color']};vertical-align:middle;margin-right:4px'></span>"
        f"{'<b>' if d['id'] == ss.active_id else ''}{d['name']} ({len(d['points'])})"
        f"{'</b>' if d['id'] == ss.active_id else ''}</span>"
        for d in ss.datasets
    )
    st.markdown(legend, unsafe_allow_html=True)

    ids = [d["id"] for d in ss.datasets]
    names = {d["id"]: d["name"] for d in ss.datasets}
    st.selectbox("Active dataset (new clicks go here)", ids, key="active_id",
                 format_func=lambda i: names.get(i, "?"))
    ds = active_ds()

    with st.form("add_ds", clear_on_submit=False, border=False):
        c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
        c1.text_input("New dataset name", key="new_ds_name", placeholder="e.g. Sample B")
        c2.form_submit_button("➕ Add dataset", on_click=cb_add_dataset, width="stretch")

    rk = f"rename_{ds['id']}"
    if rk not in ss:
        ss[rk] = ds["name"]
    st.text_input("Rename active dataset", key=rk, on_change=cb_rename, args=(ds["id"],))

    c1, c2, c3 = st.columns(3)
    c1.button("↶ Undo point", on_click=cb_undo, width="stretch", disabled=not ds["points"])
    c2.button("Clear points", on_click=cb_clear_points, width="stretch", disabled=not ds["points"])
    c3.button("🗑 Delete set", on_click=cb_delete_dataset, width="stretch")

    if M is None:
        st.info("Calibrate the axes to see coordinates.")
        return

    # Editable table of the active dataset - edits move the markers.
    rows = [pixel_to_data(M, px, py, xlog, ylog) for px, py in ds["points"]]
    df = pd.DataFrame(rows, columns=["x", "y"], dtype=float)
    st.markdown(f"**Points in '{ds['name']}'** - edit values, add or delete rows")
    edited = st.data_editor(
        df, key=f"editor_{ds['id']}_{ss.version}", num_rows="dynamic",
        width="stretch", height=min(400, 38 + 35 * (len(df) + 1)),
        column_config={
            "x": st.column_config.NumberColumn(ss.xlabel or "x", format="%.6g"),
            "y": st.column_config.NumberColumn(ss.ylabel or "y", format="%.6g"),
        },
    )
    ed = edited.reset_index(drop=True)
    changed = len(ed) != len(df) or not np.allclose(
        ed.to_numpy(dtype=float), df.to_numpy(dtype=float), rtol=1e-9, atol=0, equal_nan=True
    )
    if changed:
        new_pts, bad = [], 0
        for x, y in ed.to_numpy(dtype=float):
            if np.isnan(x) or np.isnan(y):
                continue  # half-filled new row: ignore until complete
            p = data_to_pixel(M, x, y, xlog, ylog)
            if p is None:
                bad += 1
            else:
                new_pts.append(p)
        complete = all(not (np.isnan(x) or np.isnan(y)) for x, y in ed.to_numpy(dtype=float))
        if bad:
            st.warning(f"{bad} value(s) ≤ 0 can't be shown on a log axis and were skipped.")
        elif complete or len(ed) < len(df):
            ds["points"] = new_pts
            bump()
            st.rerun()


def results_section(M, xlog, ylog):
    ss = st.session_state
    st.divider()
    st.header("3 · Results & export")
    if M is None:
        st.info("Results appear here once the axes are calibrated.")
        return
    xl, yl = ss.xlabel or "x", ss.ylabel or "y"
    series = [
        (d["name"], [pixel_to_data(M, px, py, xlog, ylog) for px, py in d["points"]], d["color"])
        for d in ss.datasets
    ]
    by_id = {d["id"]: s for d, s in zip(ss.datasets, series)}
    total = sum(len(p) for _, p, _ in series)
    if total == 0:
        st.info("No points yet - choose **2 · Add points** and click on the curve.")
        return

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**CSV preview** (first rows of the download)")
        csv_all = build_csv([(n, p) for n, p, _ in series], xl, yl)
        lines = csv_all.splitlines()
        st.code("\n".join(lines[:14]) + ("\n…" if len(lines) > 14 else ""), language="text")
        c1, c2 = st.columns(2)
        c1.download_button("⬇ Download all datasets (CSV)", csv_all,
                           file_name="digitized_data.csv", mime="text/csv",
                           type="primary", width="stretch")
        ad = active_ds()
        one = by_id[ad["id"]][:2]
        c2.download_button(f"⬇ Only '{ad['name']}'", build_csv([one], xl, yl),
                           file_name=f"{safe_filename(ad['name'])}.csv", mime="text/csv",
                           width="stretch", disabled=not one[1])
        st.caption("Row 1: dataset names · Row 2: axis names · then x, y pairs. "
                   "Multiple datasets sit side by side, two columns each.")
    with right:
        st.markdown("**Preview of digitized data**")
        import altair as alt
        recs = [
            {"dataset": n, "x": x, "y": y, "order": i}
            for n, pts, _ in series for i, (x, y) in enumerate(pts)
        ]
        cdf = pd.DataFrame(recs)
        used = [(n, c) for n, p, c in series if p]
        color = alt.Color("dataset:N", scale=alt.Scale(
            domain=[n for n, _ in used], range=[c for _, c in used]),
            legend=alt.Legend(orient="bottom", title=None))
        xs = alt.Scale(type="log") if xlog else alt.Scale(zero=False)
        ys = alt.Scale(type="log") if ylog else alt.Scale(zero=False)
        base = alt.Chart(cdf).encode(
            x=alt.X("x:Q", title=xl, scale=xs), y=alt.Y("y:Q", title=yl, scale=ys),
            color=color, order="order:Q",
            tooltip=["dataset", alt.Tooltip("x:Q", format=".5g"), alt.Tooltip("y:Q", format=".5g")],
        )
        chart = (base.mark_line(opacity=0.5) + base.mark_circle(size=55)).properties(height=330)
        st.altair_chart(chart, width="stretch")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
    st.markdown(
        "<style>.block-container{padding-top:2rem;} "
        "div[data-testid='stImage'] img, iframe{border-radius:6px;}</style>",
        unsafe_allow_html=True,
    )
    init_state()
    ss = st.session_state

    st.title("📈 Plot Digitizer")
    st.caption("Extract numbers from a picture of a graph: calibrate the axes, click the data, download a CSV.")

    disp_w, show_lines = sidebar()
    if ss.img is None:
        welcome()
        return

    if "pending_mode" in ss:  # mode change requested by a click on the last run
        ss.mode = ss.pop("pending_mode")
    xlog, ylog = ss.xscale == "Logarithmic", ss.yscale == "Logarithmic"
    M, err = current_calibration()

    if ss.flash:
        kind, msg = ss.flash
        getattr(st, kind)(msg)
        ss.flash = None

    img_col, panel_col = st.columns([3, 2], gap="large")

    with img_col:
        modes = [MODE_CAL, MODE_ADD, MODE_DEL]
        st.radio("Click mode", modes, key="mode", horizontal=True,
                 help="What a click on the image does.")
        hint = {
            MODE_CAL: "Click the origin, then a point on the X axis, then a point on the Y axis.",
            MODE_ADD: f"Clicks add points to **{active_ds()['name']}**.",
            MODE_DEL: f"Click a point of **{active_ds()['name']}** to remove it.",
        }[ss.mode]
        st.markdown(hint)

        with st.expander("🔍 Zoom & pan", expanded=ss.zoom > 1):
            z1, z2, z3 = st.columns(3)
            z1.select_slider("Zoom", options=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0], key="zoom",
                             format_func=lambda z: f"{z:g}×")
            z2.slider("Pan left ↔ right (%)", 0, 100, key="cx", disabled=ss.zoom == 1)
            z3.slider("Pan up ↕ down (%)", 0, 100, key="cy", disabled=ss.zoom == 1)

        view, from_disp, scale = render_view(ss.img, ss.zoom, ss.cx, ss.cy, disp_w, M, show_lines)
        value = streamlit_image_coordinates(view, width=disp_w, key="canvas")

        if value:
            sig = (value.get("x"), value.get("y"), value.get("unix_time"))
            if sig != ss.last_click:
                ss.last_click = sig
                shown_w = value.get("width") or disp_w
                k = disp_w / shown_w
                px, py = from_disp(value["x"] * k, value["y"] * k)
                handle_click(px, py, scale)
                st.rerun()

    with panel_col:
        if ss.mode == MODE_CAL or M is None:
            calibration_panel(M, err)
            if M is not None:
                st.divider()
                dataset_editor(M, xlog, ylog)
        else:
            dataset_editor(M, xlog, ylog)
            with st.expander("Calibration"):
                calibration_panel(M, err)

    results_section(M, xlog, ylog)


if __name__ == "__main__":
    main()
