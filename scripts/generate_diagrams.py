"""Writes docs/diagrams/architecture.drawio (9 pages). Run: python scripts/generate_diagrams.py
Export: draw.io -x -f png -p <page, from 1> -o docs/diagrams/<n>.png docs/diagrams/architecture.drawio
"""

import pathlib
from xml.sax.saxutils import escape

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "diagrams" / "architecture.drawio"

# One color meaning on every page
OURS = "#1971C2"  # built in this repo
EXT = "#E8590C"  # outside systems and people's tools
DATA = "#2B8A3E"  # data stores, queues, caches
INFRA = "#495057"  # hosting, CI, network
RED = "#C92A2A"  # failure path
GREY = "#868E96"
FILL = {OURS: "#E7F5FF", EXT: "#FFF4E6", DATA: "#EBFBEE", INFRA: "#F1F3F5", RED: "#FFF5F5"}

# AWS architecture icon colors (official categories)
AWS_COMPUTE = "#ED7100"
AWS_DB = "#C925D1"
AWS_STORAGE = "#7AA116"
AWS_NET = "#8C4FFF"
AWS_SEC = "#DD344C"
AWS_MGMT = "#E7157B"
AWS_APP = "#E7157B"


class Page:
    def __init__(self, key, name, w=1500, h=900):
        self.key, self.name, self.w, self.h = key, name, w, h
        self.cells, self.n = [], 1

    def id(self):
        self.n += 1
        return f"{self.key}{self.n}"

    def add(self, style, value="", x=0, y=0, w=120, h=60, parent="1", edge=False, src=None, tgt=None, points=None):
        cid = self.id()
        a = f'id="{cid}" value="{escape(value, {chr(34): "&quot;"})}" style="{style}" parent="{parent}"'
        if edge:
            a += ' edge="1"' + (f' source="{src}"' if src else "") + (f' target="{tgt}"' if tgt else "")
            pts = ""
            if points:
                pts = '<Array as="points">' + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points) + "</Array>"
            geo = f'<mxGeometry relative="1" as="geometry">{pts}</mxGeometry>'
        else:
            a += ' vertex="1"'
            geo = f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/>'
        self.cells.append(f"<mxCell {a}>{geo}</mxCell>")
        return cid

    def title(self, text, sub=""):
        self.add("text;html=1;fontSize=20;fontStyle=1;align=left;verticalAlign=middle;", text, 40, 16, 1000, 32)
        if sub:
            self.add(
                "text;html=1;fontSize=12;fontColor=#495057;align=left;verticalAlign=middle;", sub, 40, 46, 1300, 22
            )

    def box(self, label, x, y, w, h, color, bold=False, size=12):
        return self.add(
            f"rounded=1;arcSize=8;html=1;whiteSpace=wrap;fillColor={FILL.get(color, '#FFFFFF')};strokeColor={color};"
            f"strokeWidth=1.5;fontSize={size};{'fontStyle=1;' if bold else ''}",
            label,
            x,
            y,
            w,
            h,
        )

    def db(self, label, x, y, w=120, h=74, color=DATA):
        return self.add(
            f"shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=10;html=1;whiteSpace=wrap;fillColor={FILL[color]};"
            f"strokeColor={color};strokeWidth=1.5;fontSize=11;",
            label,
            x,
            y,
            w,
            h,
        )

    def queue(self, label, x, y, w=150, h=48):
        return self.add(
            f"shape=mxgraph.basic.layered_rect;dx=8;html=1;whiteSpace=wrap;fillColor={FILL[DATA]};strokeColor={DATA};"
            "strokeWidth=1.5;fontSize=11;",
            label,
            x,
            y,
            w,
            h,
        )

    def redis(self, label, x, y, size=54):
        # Official Redis logo shape from the draw.io "mscae" / "cisco" set is not stable; use the AWS ElastiCache icon.
        return self.aws("elasticache_for_redis", label, x, y, AWS_DB, size)

    def group(self, label, x, y, w, h, color, dashed=True):
        return self.add(
            f"rounded=1;arcSize=3;html=1;fillColor=none;{'dashed=1;' if dashed else ''}strokeColor={color};strokeWidth=2;"
            f"verticalAlign=top;align=left;spacingLeft=10;spacingTop=4;fontStyle=1;fontColor={color};fontSize=12;",
            label,
            x,
            y,
            w,
            h,
        )

    def aws_group(self, kind, label, x, y, w, h, stroke, dashed=False):
        icons = {
            "cloud": "group_aws_cloud_alt",
            "region": "group_region",
            "vpc": "group_vpc2",
            "public": "group_security_group",
            "private": "group_security_group",
            "az": None,
        }
        icon = icons.get(kind)
        style = (
            f"points=[];outlineConnect=0;html=1;whiteSpace=wrap;fontSize=12;fontStyle=1;container=1;collapsible=0;"
            f"recursiveResize=0;shape=mxgraph.aws4.group;grIcon=mxgraph.aws4.{icon};strokeColor={stroke};fillColor=none;"
            f"verticalAlign=top;align=left;spacingLeft=30;fontColor={stroke};{'dashed=1;' if dashed else 'dashed=0;'}"
            if icon
            else f"rounded=0;html=1;fillColor=none;dashed=1;strokeColor={stroke};verticalAlign=top;align=center;fontColor={stroke};fontSize=12;fontStyle=1;"
        )
        return self.add(style, label, x, y, w, h)

    def aws(self, res, label, x, y, color, size=54):
        return self.add(
            f"sketch=0;outlineConnect=0;fontColor=#232F3E;gradientColor=none;fillColor={color};strokeColor=#ffffff;dashed=0;"
            f"verticalLabelPosition=bottom;verticalAlign=top;align=center;html=1;fontSize=11;fontStyle=0;aspect=fixed;"
            f"shape=mxgraph.aws4.resourceIcon;resIcon=mxgraph.aws4.{res};labelBackgroundColor=#FFFFFF;",
            label,
            x,
            y,
            size,
            size,
        )

    def person(self, label, x, y):
        return self.add(
            "shape=umlActor;verticalLabelPosition=bottom;verticalAlign=top;html=1;outlineConnect=0;fontSize=12;"
            "strokeColor=#343A40;fillColor=#FFFFFF;",
            label,
            x,
            y,
            30,
            56,
        )

    def arrow(self, s, t, label="", color=GREY, dashed=False, points=None, both=False):
        return self.add(
            f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeColor={color};strokeWidth=1.5;"
            f"fontSize=10;labelBackgroundColor=#FFFFFF;{'dashed=1;' if dashed else ''}{'startArrow=block;startFill=1;' if both else ''}",
            label,
            edge=True,
            src=s,
            tgt=t,
            points=points,
        )

    def line(self, s, t, label=""):
        return self.add(
            f"endArrow=none;html=1;strokeColor={GREY};fontSize=10;labelBackgroundColor=#FFFFFF;",
            label,
            edge=True,
            src=s,
            tgt=t,
        )

    def text(self, label, x, y, w=300, h=24, size=11, bold=False, color="#212529", align="left"):
        return self.add(
            f"text;html=1;whiteSpace=wrap;align={align};verticalAlign=middle;fontSize={size};fontColor={color};"
            f"{'fontStyle=1;' if bold else ''}",
            label,
            x,
            y,
            w,
            h,
        )

    def legend(self, x, y):
        self.text("Legend", x, y, 120, 20, 12, True)
        for i, (c, t) in enumerate(
            [
                (OURS, "Built in this repo"),
                (EXT, "Outside system / user tool"),
                (DATA, "Data store / queue / cache"),
                (INFRA, "Hosting / CI / network"),
                (RED, "Failure path"),
            ]
        ):
            self.add(
                f"rounded=1;html=1;fillColor={FILL[c]};strokeColor={c};strokeWidth=1.5;", "", x, y + 26 + i * 22, 16, 14
            )
            self.text(t, x + 24, y + 21 + i * 22, 190, 22, 11)

    def table(self, title, fields, x, y, color=DATA, w=240):
        h = 26 + 16 * len(fields)
        cid = self.add(
            f"swimlane;fontStyle=1;startSize=26;fillColor={FILL.get(color, '#fff')};strokeColor={color};html=1;fontSize=12;",
            title,
            x,
            y,
            w,
            h,
        )
        self.add(
            "text;html=1;align=left;verticalAlign=top;spacingLeft=6;fontSize=10;whiteSpace=wrap;",
            "<br>".join(fields),
            0,
            26,
            w,
            h - 26,
            parent=cid,
        )
        return cid

    def az(self, path, label, x, y, size=50):
        return self.add(
            f"image;aspect=fixed;html=1;points=[];align=center;fontSize=11;image=img/lib/azure2/{path}.svg;"
            "verticalLabelPosition=bottom;verticalAlign=top;labelBackgroundColor=#FFFFFF;",
            label,
            x,
            y,
            size,
            size,
        )

    def phone(self, label, x, y, color=OURS):
        return self.add(
            f"shape=mxgraph.android.phone2;strokeWidth=2;html=1;fillColor={FILL[color]};strokeColor={color};"
            "verticalLabelPosition=bottom;verticalAlign=top;fontSize=11;whiteSpace=wrap;",
            label,
            x,
            y,
            50,
            90,
        )

    def state(self, label, x, y, color=OURS, w=150, h=50):
        return self.add(
            f"rounded=1;arcSize=30;html=1;whiteSpace=wrap;fillColor={FILL[color]};strokeColor={color};fontSize=11;",
            label,
            x,
            y,
            w,
            h,
        )

    def dot(self, x, y):
        return self.add("ellipse;html=1;fillColor=#212529;strokeColor=none;", "", x, y, 20, 20)

    def xml(self):
        edges = [c for c in self.cells if 'edge="1"' in c]
        others = [c for c in self.cells if 'edge="1"' not in c]
        body = '<mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(edges + others)
        return (
            f'<diagram id="{self.key}" name="{escape(self.name)}"><mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" '
            f'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.w}" '
            f'pageHeight="{self.h}" math="0" shadow="0"><root>{body}</root></mxGraphModel></diagram>'
        )


pages = []


def msg(p, xs, a, b, label, y, color="#212529"):
    p.add(
        f"endArrow=block;endFill=1;html=1;strokeColor={color};fontSize=10;labelBackgroundColor=#FFFFFF;verticalAlign=bottom;fontColor={color};",
        label,
        edge=True,
    )
    p.cells[-1] = p.cells[-1].replace(
        '<mxGeometry relative="1" as="geometry"></mxGeometry>',
        f'<mxGeometry relative="1" as="geometry"><mxPoint x="{xs[a]}" y="{y}" as="sourcePoint"/><mxPoint x="{xs[b]}" y="{y}" as="targetPoint"/></mxGeometry>'
        if a != b
        # A call to itself: a short loop to the right of the lifeline.
        else f'<mxGeometry relative="1" as="geometry"><mxPoint x="{xs[a]}" y="{y - 8}" as="sourcePoint"/><mxPoint x="{xs[a]}" y="{y + 8}" as="targetPoint"/>'
        f'<Array as="points"><mxPoint x="{xs[a] + 40}" y="{y - 8}"/><mxPoint x="{xs[a] + 40}" y="{y + 8}"/></Array></mxGeometry>',
    )


def lifelines(p, cols, top=90, gap=270, x0=60, height=780):
    xs = []
    for i, (n, c) in enumerate(cols):
        x = x0 + i * gap
        xs.append(x + 90)
        p.box(f"<b>{n}</b>", x, top, 180, 40, c)
        p.add(
            f"line;strokeWidth=1;direction=south;html=1;dashed=1;strokeColor={GREY};", "", x + 89, top + 40, 2, height
        )
    return xs



# 1 Context
p = Page("ctx", "1 System context", 1400, 620)
p.title("System context", "Cameras in, counts, dwell and alerts out")
cams = p.box("IP cameras (RTSP)<br>MOT16 sequences locally", 60, 230, 220, 70, EXT)
sys_ = p.box("<b>Video analytics</b><br>detect, track, zones,<br>dwell, alerts", 540, 220, 260, 100, OURS, size=13)
ops = p.person("Operator", 1080, 130)
edge = p.box("Edge device (Jetson)<br>same ONNX model, TensorRT", 1020, 380, 240, 60, EXT)
p.arrow(cams, sys_, "video")
p.arrow(sys_, ops, "live dashboard, alerts")
p.arrow(sys_, edge, "model export", dashed=True)
pages.append(p)

# 2 Containers
p = Page("cont", "2 Containers", 1600, 760)
p.title("Containers", "GPU inference in Rust (ONNX Runtime CUDA 13); tracking and analytics in Python; React dashboard")
mtx = p.box("<b>MediaMTX</b><br>RTSP server<br>(ffmpeg loops)", 40, 200, 180, 80, EXT)
an = p.box("<b>analytics</b> (FastAPI)<br>per-camera thread: ByteTrack,<br>zones, line, dwell, alerts", 330, 190, 250, 100, OURS)
inf = p.box("<b>infer</b> (Rust, axum + ort)<br>letterbox, YOLO11s ONNX,<br>NMS, class map", 690, 190, 240, 100, OURS)
gpu = p.box("RTX 5060 Ti<br>CUDA 13, cuDNN", 1040, 210, 180, 60, INFRA)
web = p.box("<b>Dashboard</b> (React)<br>MJPEG video, live stats,<br>alerts", 330, 420, 250, 90, OURS)
train = p.box("Training (Ultralytics)<br>fine-tune, eval, ONNX export", 690, 420, 240, 80, INFRA)
models = p.db("models/*.onnx", 1040, 410, 140, 80)
p.arrow(mtx, an, "RTSP over TCP")
p.arrow(an, inf, "POST /detect (JPEG)")
p.arrow(inf, gpu, "")
p.arrow(an, web, "WebSocket + MJPEG")
p.arrow(train, models, "", color=DATA)
p.arrow(models, inf, "", color=DATA, points=[(1110, 330), (810, 330)])
pages.append(p)

# 3 Deployment
p = Page("dep", "3 Deployment", 1400, 620)
p.title("Deployment", "One GPU host per site (or a Jetson per camera group); Docker Compose with the NVIDIA runtime")
p.group("GPU host (Docker, NVIDIA Container Toolkit)", 40, 100, 900, 460, INFRA)
for i, (t, c) in enumerate([("mediamtx", EXT), ("infer (GPU 1)", OURS), ("analytics", OURS), ("dashboard", OURS)]):
    p.box(t, 80 + i * 210, 180, 180, 60, c)
p.box("RTX 5060 Ti 16 GB", 290, 330, 180, 50, INFRA)
p.box("Cameras on the site LAN<br>(RTSP)", 1020, 180, 220, 60, EXT)
p.box("Jetson Orin (edge)<br>TensorRT INT8 engine<br>(todo: hardware)", 1020, 330, 220, 70, EXT)
pages.append(p)

# 4 Data flow
p = Page("df", "4 Data flow", 1600, 420)
p.title("Data flow per frame")
prev = None
for i, (t, c) in enumerate([("RTSP frame", EXT), ("JPEG encode", OURS), ("Rust: letterbox 640", OURS), ("ONNX Runtime CUDA<br>YOLO11s", OURS),
                            ("NMS, class map<br>(COCO -> 4)", OURS), ("ByteTrack<br>(conf >= 0.1)", OURS), ("zones, line, dwell,<br>alerts", OURS), ("WebSocket, MJPEG", OURS)]):
    b = p.box(t, 20 + i * 195, 170, 170, 70, c)
    if prev:
        p.arrow(prev, b, "")
    prev = b
pages.append(p)

# 5 Sequence
p = Page("seq", "5 Sequence", 1600, 760)
p.title("Sequence: one frame, with failure paths")
xs = lifelines(p, [("Camera", EXT), ("analytics", OURS), ("infer", OURS), ("GPU", INFRA), ("Dashboard", OURS)], gap=300, height=620)
y = 160
for a, b, label in [(0, 1, "frame (RTSP/TCP)"), (1, 2, "POST /detect JPEG"), (2, 3, "run YOLO (7-13 ms)"), (3, 2, "boxes"),
                    (2, 1, "detections + timings"), (1, 1, "ByteTrack, zones, dwell"), (1, 4, "stats (1 Hz), MJPEG frame")]:
    msg(p, xs, a, b, label, y)
    y += 46
y += 10
p.text("<b>Failure paths</b>", 60, y, 300, 24, color=RED)
for a, b, label in [(0, 1, "stream drops -> reconnect loop, tracker reset"), (2, 1, "CUDA unavailable -> CPU sessions (45 ms)"),
                    (1, 1, "infer timeout -> skip frame, keep tracks")]:
    y += 40
    msg(p, xs, a, b, label, y, RED)
pages.append(p)

# 6 Use cases
p = Page("uc", "6 Use cases", 1200, 560)
p.title("Use cases")
op = p.person("Operator", 80, 200)
ml = p.person("ML engineer", 1050, 200)
p.group("Video analytics", 300, 90, 600, 440, OURS)
uc = {}
for i, (k, label) in enumerate([("watch", "Watch live counts"), ("alert", "Get dwell and capacity alerts"), ("zones", "Configure zones and lines"),
                                ("train", "Fine-tune and evaluate"), ("export", "Export ONNX / TensorRT")]):
    uc[k] = p.add("ellipse;whiteSpace=wrap;html=1;fillColor=#E7F5FF;strokeColor=#1971C2;fontSize=12;", label, 400 + (i % 2) * 250, 130 + (i // 2) * 120, 220, 56)
for k in ("watch", "alert", "zones"):
    p.line(op, uc[k])
for k in ("train", "export"):
    p.line(ml, uc[k])
pages.append(p)

# 7 Modules
p = Page("mod", "7 Modules", 1300, 520)
p.title("Modules")
m = {}
for k, label, x, y, c in [("main", "infer/src/main.rs<br>sessions, HTTP", 100, 120, OURS), ("yolo", "infer/src/yolo.rs<br>letterbox, decode, NMS", 100, 300, OURS),
                          ("an", "va/analytics.py", 420, 120, OURS), ("tr", "va/train.py, train_mot.py", 740, 120, INFRA), ("ev", "va/evaluate.py, track_eval.py", 740, 300, INFRA),
                          ("ex", "va/export.py", 1040, 120, INFRA), ("web", "web/src/App.tsx", 420, 300, OURS)]:
    m[k] = p.box(label, x, y, 220, 60, c)
for a_, b_ in [("main", "yolo"), ("tr", "ev"), ("an", "web")]:
    p.arrow(m[a_], m[b_], "")
pages.append(p)

# 8 Data model
p = Page("erd", "8 Data model", 1300, 520)
p.title("Data model")
p.table("detection", ["class_id (person, bicycle, car, heavy)", "score", "x1, y1, x2, y2 (pixels)"], 60, 100)
p.table("camera stats", ["fps, people, vehicles", "in, out (line)", "zones {people, avg/max dwell}", "latency_ms, model_ms, tracks_total"], 380, 100)
p.table("alert", ["time, camera, zone", "kind (dwell, capacity)", "detail"], 720, 100, color=RED)
p.table("cameras.json", ["url (RTSP)", "zones {polygon, max_people, dwell_alert_s}", "line [p1, p2]"], 380, 320, color=DATA)
pages.append(p)

# 9 State machines
p = Page("st", "9 State machines", 1300, 480)
p.title("State machines", "A track, and a person in a zone")
d = p.dot(40, 165)
t1 = p.state("tentative (id -1)", 90, 150)
t2 = p.state("confirmed (id)", 320, 150, DATA)
t3 = p.state("lost (kept 50 frames)", 550, 150)
t4 = p.state("removed", 780, 150, RED)
p.arrow(d, t1, "")
p.arrow(t1, t2, "2 frames")
p.arrow(t2, t3, "no match")
p.arrow(t3, t2, "matched again", dashed=True, points=[(625, 110), (395, 110)])
p.arrow(t3, t4, "buffer over")
z0 = p.dot(40, 365)
z1 = p.state("outside", 90, 350)
z2 = p.state("inside (dwell timer)", 320, 350, DATA)
z3 = p.state("alerted (once)", 560, 350, RED)
p.arrow(z0, z1, "")
p.arrow(z1, z2, "enters")
p.arrow(z2, z3, "dwell > limit")
p.arrow(z2, z1, "leaves", dashed=True, points=[(395, 440), (165, 440)])
pages.append(p)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text('<mxfile host="generate_diagrams.py">' + "".join(pg.xml() for pg in pages) + "</mxfile>\n", encoding="utf-8")
print(f"{OUT}: {len(pages)} pages")
