"""
Plot Digitizer - NE111 Project
Extract x-y data from an image of a graph.

Run locally:   streamlit run streamlit_app.py
Requirements:  see requirements.txt
"""

import base64
import csv
import hashlib
import io
import math
import os

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont, ImageOps

# Custom canvas (plain HTML/JS, see digitizer_canvas/index.html): smooth
# mouse-wheel / click zoom and live panning happen in the browser.
_digitizer_canvas = components.declare_component(
    "digitizer_canvas",
    path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "digitizer_canvas"),
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#00a3a3", "#f032e6", "#8a9a00", "#9a6324", "#800000",
]
CAL_KEYS = ["O", "X", "Y"]
CAL_STEP_TEXT = {
    "O": "Click the **origin** - where the X and Y axes cross.",
    "X": "Click a point on the **X axis** whose value you know (e.g. the last labelled tick).",
    "Y": "Click a point on the **Y axis** whose value you know (e.g. the top labelled tick).",
}
CAL_CURSOR = {"O": "O · origin", "X": "X · point on X axis", "Y": "Y · point on Y axis"}
CAL_NAMES = {
    "O": "Origin (where the axes cross)",
    "X": "A labelled point on the X axis",
    "Y": "A labelled point on the Y axis",
}
MODE_CAL = "1 · Calibrate axes"
MODE_ADD = "2 · Add points"
MODE_SEL = "Select point"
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
        return None, ("Log X axis: X values must be greater than 0 - type the real "
                      "value at the origin (it is never 0 on a log axis).")
    if ylog and (y0 <= 0 or y1 <= 0):
        return None, ("Log Y axis: Y values must be greater than 0 - type the real "
                      "value at the origin (it is never 0 on a log axis).")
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
        view={"z": 1.0, "cx": 0.5, "cy": 0.5}, img_url=None,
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
    ss.view = {"z": 1.0, "cx": 0.5, "cy": 0.5}
    ss.img_url = None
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


def cal_values():
    """The four typed calibration numbers. A blank origin counts as (0, 0)."""
    ss = st.session_state
    vals = {k: parse_float(ss[f"cal_{k}"]) for k in ("x0", "y0", "x1", "y1")}
    for k in ("x0", "y0"):
        if not str(ss[f"cal_{k}"]).strip():
            vals[k] = 0.0
    return vals


def current_calibration():
    ss = st.session_state
    vals = cal_values()
    return compute_calibration(
        ss.calib, vals, ss.xscale == "Logarithmic", ss.yscale == "Logarithmic"
    )


# ---------------- callbacks ----------------
def cb_set_mode(mode):
    st.session_state.mode = mode


def cb_clear_cal_point(key):
    st.session_state.calib[key] = None
    st.session_state.mode = MODE_CAL


def calibration_status():
    """What the user should do next to finish calibrating.
    Returns (step, message): step is "O", "X", "Y", "vals", "bad" or "done"."""
    ss = st.session_state
    xl, yl = ss.xlabel or "x", ss.ylabel or "y"
    for k in CAL_KEYS:
        if ss.calib[k] is None:
            return k, CAL_STEP_TEXT[k]
    M, err = current_calibration()
    if M is not None:
        return "done", "Axes calibrated - you can start adding points."
    vals = cal_values()
    if vals["x1"] is None and not str(ss.cal_x1).strip():
        return "vals", f"Type the **{xl}** value at point **X** (in the Calibration panel)."
    if vals["y1"] is None and not str(ss.cal_y1).strip():
        return "vals", f"Type the **{yl}** value at point **Y** (in the Calibration panel)."
    return "bad", err


def cb_cal_value():
    """After a calibration value is typed: jump to adding points once complete."""
    ss = st.session_state
    if ss.mode == MODE_CAL and calibration_status()[0] == "done":
        ss.mode = MODE_ADD
        ss.flash = ("success", "Calibration complete - now click on your data points.")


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


# ---------------- point re-ordering ----------------
def sel_key(ds_id):
    return f"sel_pt_{ds_id}"


def selected_index(ds):
    """0-based index of the selected point in `ds`, clamped, or None."""
    n = len(ds["points"])
    if n == 0:
        return None
    v = st.session_state.get(sel_key(ds["id"]), 1) or 1
    return min(max(int(v), 1), n) - 1


def cb_move_point(where):
    """Move the selected point of the active dataset.
    where: "first", "up", "down", "last" or "to" (uses the 'move_to' box)."""
    ss = st.session_state
    ds = active_ds()
    pts, i = ds["points"], selected_index(ds)
    if i is None:
        return
    n = len(pts)
    j = {
        "first": 0, "up": i - 1, "down": i + 1, "last": n - 1,
        "to": int(ss.get(f"move_to_{ds['id']}", i + 1) or i + 1) - 1,
    }[where]
    j = min(max(j, 0), n - 1)
    if j != i:
        pts.insert(j, pts.pop(i))
        bump()
    ss[sel_key(ds["id"])] = j + 1  # keep the same point selected


def cb_sort_points(how, M, xlog, ylog):
    ds = active_ds()
    if len(ds["points"]) < 2:
        return
    i = selected_index(ds)
    picked = ds["points"][i]
    if how == "reverse":
        ds["points"].reverse()
    else:
        col = 0 if how in ("x", "-x") else 1
        ds["points"].sort(
            key=lambda p: pixel_to_data(M, *p, xlog, ylog)[col], reverse=how.startswith("-")
        )
    st.session_state[sel_key(ds["id"])] = ds["points"].index(picked) + 1  # follow the point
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
# Drawing (done in the browser by the digitizer_canvas component)
# ----------------------------------------------------------------------------
def image_data_url(img):
    """Encode the image once per upload; big photos go as JPEG to stay light."""
    ss = st.session_state
    if ss.img_url is None:
        buf = io.BytesIO()
        if img.width * img.height > 2_500_000:
            img.save(buf, format="JPEG", quality=92)
            mime = "image/jpeg"
        else:
            img.save(buf, format="PNG")
            mime = "image/png"
        ss.img_url = f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return ss.img_url


def digitizer_canvas(disp_w, show_lines, show_numbers, selected, click_label,
                     banner=None, cursor_tag=None):
    ss = st.session_state
    return _digitizer_canvas(
        img=image_data_url(ss.img),
        img_key=f"{ss.img_id}",
        view=ss.view,
        max_width=disp_w,
        max_height=900,
        calib={k: (list(v) if v is not None else None) for k, v in ss.calib.items()},
        datasets=[
            {"id": d["id"], "color": d["color"], "points": [list(p) for p in d["points"]]}
            for d in ss.datasets
        ],
        active_id=ss.active_id,
        show_lines=show_lines,
        show_numbers=show_numbers,
        selected=selected,
        click_label=click_label,
        banner=banner,
        cursor_tag=cursor_tag,
        key="canvas",
        default=None,
    )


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
    elif mode in (MODE_DEL, MODE_SEL):
        ds = active_ds()
        if not ds["points"]:
            return
        dists = [math.dist(p, (px, py)) for p in ds["points"]]
        i = int(np.argmin(dists))
        if dists[i] * scale > 15:  # not within 15 screen pixels
            ss.flash = ("info", f"No point of '{ds['name']}' close to that click.")
        elif mode == MODE_DEL:
            ds["points"].pop(i)
            bump()
        else:  # select it for re-ordering
            ss[sel_key(ds["id"])] = i + 1
            ss[f"reorder_{ds['id']}"] = True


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
        show_numbers = st.checkbox("Number the active dataset's points", value=False)
        st.caption("On the image: scroll to zoom, drag to pan, or use the 🔍 Zoom tool "
                   "(click = zoom in, Shift/right-click = zoom out).")
    return disp_w, show_lines, show_numbers


def welcome():
    st.info("Upload an image of a graph in the sidebar, or click **Try a sample plot**.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("#### 1 · Calibrate\nClick the **origin**, then a point on the **X axis**, "
                "then a point on the **Y axis**, and type the values at those points.")
    c2.markdown("#### 2 · Digitize\nCreate a dataset for each curve and click on its points. "
                "Edit, undo or delete points at any time.")
    c3.markdown("#### 3 · Export\nCheck the table and the preview chart, then download "
                "everything as a CSV file.")


def calibration_tracker(step):
    """A row of step chips (Origin -> X point -> Y point -> Values) shown above
    the image, so it is always obvious what is left to do."""
    ss = st.session_state
    vals_ok = step == "done"
    chips = [("O", "1 · Origin", ss.calib["O"] is not None),
             ("X", "2 · X-axis point", ss.calib["X"] is not None),
             ("Y", "3 · Y-axis point", ss.calib["Y"] is not None),
             ("vals", "4 · Axis values", vals_ok)]
    html = []
    for key, label, done in chips:
        current = key == step or (key == "vals" and step == "bad")
        if current:
            style = "background:#ff4b4b;color:#fff;border-color:#ff4b4b;font-weight:700"
            label = "👉 " + label
        elif done:
            style = "background:rgba(33,195,84,.15);border-color:rgba(33,195,84,.6)"
            label = "✓ " + label
        else:
            style = "opacity:.55"
        html.append(f"<span style='display:inline-block;padding:3px 10px;margin:0 6px 6px 0;"
                    f"border:1px solid rgba(128,128,128,.5);border-radius:999px;"
                    f"font-size:.9rem;{style}'>{label}</span>")
    st.markdown("".join(html), unsafe_allow_html=True)


def calibration_panel(M, err):
    ss = st.session_state
    step, _ = calibration_status()
    st.subheader("Calibration")
    st.caption("Click three known points on the image, then type their values. "
               "Blank origin values count as 0.")
    xl, yl = ss.xlabel or "x", ss.ylabel or "y"
    fields = {
        "O": [("cal_x0", f"{xl} at origin", "0"), ("cal_y0", f"{yl} at origin", "0")],
        "X": [("cal_x1", f"{xl} value at X", "e.g. 10")],
        "Y": [("cal_y1", f"{yl} value at Y", "e.g. 100")],
    }
    for k in CAL_KEYS:
        placed = ss.calib[k] is not None
        with st.container(border=True):
            c1, c2 = st.columns([5, 2], vertical_alignment="center")
            if placed:
                c1.markdown(f"✅ **{k}** - {CAL_NAMES[k]}")
                c2.button("Redo", key=f"redo_{k}", on_click=cb_clear_cal_point, args=(k,),
                          help="Remove this point and click it again")
            elif k == step:
                c1.markdown(f"👉 **{k}** - {CAL_NAMES[k]}  \n"
                            ":red[**click it on the image**]")
            else:
                c1.markdown(f"⬜ **{k}** - {CAL_NAMES[k]}")
            cols = st.columns(2)
            for col, (key, label, ph) in zip(cols, fields[k]):
                col.text_input(label, key=key, placeholder=ph, on_change=cb_cal_value)
            if step == "vals" and placed and any(
                not str(ss[key]).strip() for key, _, _ in fields[k]
            ) and k != "O":
                st.markdown(":red[👆 **Type this value**]")

    if xlog_or_ylog():
        st.caption("Log axis: the origin is not 0 - type the real value there "
                   "(e.g. 1 or 0.01). Scientific notation like 1e-3 works.")

    if M is not None:
        rot, between = axis_angles(ss.calib)
        st.success(f"Calibrated. Image rotation ≈ {rot:+.2f}°, angle between axes ≈ {between:.1f}°.")
        if abs(between - 90) > 5:
            st.warning("Axes are not perpendicular - double-check the calibration points.")
        st.button("Start adding points →", type="primary", on_click=cb_set_mode,
                  args=(MODE_ADD,), width="stretch")
    elif step == "bad":
        st.warning(err)
    st.button("Reset calibration", on_click=cb_reset_calibration)
    st.caption("When all three points are placed, clicking the image moves the nearest one.")


def xlog_or_ylog():
    ss = st.session_state
    return ss.xscale == "Logarithmic" or ss.yscale == "Logarithmic"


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
        c2.form_submit_button("➕ Add", on_click=cb_add_dataset, width="stretch",
                              help="Add a new dataset with this name")

    rk = f"rename_{ds['id']}"
    if rk not in ss:
        ss[rk] = ds["name"]
    st.text_input("Rename active dataset", key=rk, on_change=cb_rename, args=(ds["id"],))

    c1, c2, c3 = st.columns(3)
    c1.button("↶ Undo", on_click=cb_undo, width="stretch", disabled=not ds["points"],
              help="Remove the last point added")
    c2.button("Clear", on_click=cb_clear_points, width="stretch", disabled=not ds["points"],
              help="Remove all points from this dataset")
    c3.button("🗑 Delete", on_click=cb_delete_dataset, width="stretch",
              help="Delete this whole dataset")

    if M is None:
        st.info("Calibrate the axes to see coordinates.")
        return

    reorder_panel(ds, M, xlog, ylog)

    # Editable table of the active dataset - edits move the markers.
    rows = [pixel_to_data(M, px, py, xlog, ylog) for px, py in ds["points"]]
    df = pd.DataFrame(rows, columns=["x", "y"], dtype=float)
    df.index = pd.RangeIndex(1, len(df) + 1, name="#")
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


def reorder_panel(ds, M, xlog, ylog):
    """Controls for changing the order of the active dataset's points."""
    ss = st.session_state
    n = len(ds["points"])
    on = st.toggle("↕ Re-order points", key=f"reorder_{ds['id']}", disabled=n < 2,
                   help="Change the order of the points (used for the CSV rows and for "
                        "connecting lines). Point numbers are shown on the image.")
    if not on or n < 2:
        return
    sk = sel_key(ds["id"])
    ss[sk] = selected_index(ds) + 1  # clamp after deletions
    st.caption("Pick a point by number, or switch the click mode to **Select point** and "
               "click it on the image. The selected point is circled.")
    # Point picker + compact icon buttons (tooltips give the full meaning).
    c = st.columns([2, 1, 1, 1, 1], gap="small", vertical_alignment="bottom")
    c[0].number_input("Point #", min_value=1, max_value=n, step=1, key=sk)
    i = selected_index(ds)
    for col, (icon, where, tip, off) in zip(c[1:], [
        ("⤒", "first", "Move to first", i == 0),
        ("↑", "up", "Move up one", i == 0),
        ("↓", "down", "Move down one", i == n - 1),
        ("⤓", "last", "Move to last", i == n - 1),
    ]):
        col.button(icon, on_click=cb_move_point, args=(where,), help=tip, disabled=off,
                   width="stretch", key=f"mv_{where}_{ds['id']}")

    mk = f"move_to_{ds['id']}"
    ss[mk] = min(max(int(ss.get(mk) or i + 1), 1), n)
    c1, c2 = st.columns([2, 2], gap="small", vertical_alignment="bottom")
    c1.number_input("Move to position", min_value=1, max_value=n, step=1, key=mk)
    c2.button("Move", on_click=cb_move_point, args=("to",), width="stretch",
              help=f"Move point {i + 1} to the chosen position", key=f"mv_to_{ds['id']}")

    # Sorting: a dropdown shows the full axis names however narrow the panel is.
    xl, yl = ss.xlabel or "x", ss.ylabel or "y"
    sorts = {"x": f"{xl} ↑", "-x": f"{xl} ↓", "y": f"{yl} ↑", "-y": f"{yl} ↓",
             "reverse": "Reverse order"}
    c1, c2 = st.columns([3, 1], gap="small", vertical_alignment="bottom")
    how = c1.selectbox("Sort by", list(sorts), format_func=sorts.get,
                       key=f"sort_how_{ds['id']}", help="↑ = smallest first, ↓ = largest first")
    c2.button("Sort", on_click=cb_sort_points, args=(how, M, xlog, ylog),
              width="stretch", key=f"sort_btn_{ds['id']}")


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

    disp_w, show_lines, show_numbers = sidebar()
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
        modes = [MODE_CAL, MODE_ADD, MODE_SEL, MODE_DEL]
        st.radio("Click mode", modes, key="mode", horizontal=True,
                 help="What a click on the image does.")
        ads = active_ds()
        step, step_msg = calibration_status()
        if ss.mode == MODE_CAL:
            calibration_tracker(step)
            if step == "done":
                st.success(step_msg)
            elif step == "bad":
                st.warning(step_msg)
            elif step == "vals":  # point steps are shown as a banner on the image itself
                st.info(step_msg, icon="👉")
        elif M is None:
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.warning("The axes are not calibrated yet, so points can't be measured.")
            c2.button("Calibrate now", type="primary", on_click=cb_set_mode,
                      args=(MODE_CAL,), width="stretch")
        else:
            st.markdown({
                MODE_ADD: f"Clicks add points to **{ads['name']}**.",
                MODE_SEL: f"Click a point of **{ads['name']}** to select it for re-ordering.",
                MODE_DEL: f"Click a point of **{ads['name']}** to remove it.",
            }[ss.mode])

        cal_next = step if ss.mode == MODE_CAL and step in CAL_KEYS else None

        reordering = bool(ss.get(f"reorder_{ads['id']}"))
        value = digitizer_canvas(
            disp_w, show_lines,
            show_numbers=show_numbers or reordering,
            selected=selected_index(ads) if reordering else None,
            click_label={MODE_CAL: "Calibrate", MODE_ADD: "Add", MODE_SEL: "Select",
                         MODE_DEL: "Delete"}[ss.mode],
            banner=CAL_STEP_TEXT[cal_next].replace("**", "") if cal_next else None,
            cursor_tag=CAL_CURSOR[cal_next] if cal_next else None,
        )

        if value:
            sig = (value.get("seq"), value.get("t"))
            if sig != ss.last_click:
                ss.last_click = sig
                if value.get("view"):
                    ss.view = value["view"]  # remember zoom/pan across reloads
                handle_click(float(value["x"]), float(value["y"]), float(value["scale"]))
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
