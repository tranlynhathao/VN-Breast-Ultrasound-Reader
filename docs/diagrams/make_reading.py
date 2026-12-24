"""python docs/diagrams/make_reading.py: writes reading.drawio (icons from icons/, Tabler Icons, MIT)."""

import base64
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
BOX = "rounded=1;arcSize=8;html=0;strokeWidth=1.5;fontFamily=Helvetica;fontColor=#1C1F22;"
PLAIN, FOCAL = "fillColor=#FFFFFF;strokeColor=#1C1F22;", "fillColor=#D8F5EC;strokeColor=#0F7D62;strokeWidth=2;"
TEXT = "text;html=0;align=center;verticalAlign=top;fontFamily=Helvetica;fontColor=#1C1F22;"
EDGE = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=0;strokeColor=#56646C;strokeWidth=1.5;endArrow=block;"
NODES = (  # id, icon, title, detail, x, y, look
    ("image", "photo", "Ultrasound image", "stays on the device", 10, 110, PLAIN),
    ("square", "adjustments", "Grayscale square", "256 x 256", 210, 110, PLAIN),
    ("gate", "scan", "Image gate", "warns when unlike\na breast ultrasound", 410, 10, PLAIN),
    ("net", "file-code", "Network", "outlines a lump\nand scores it", 410, 210, FOCAL),
    ("rules", "checklist", "Rules", "calibration, when\nto say nothing", 620, 110, FOCAL),
    ("answer", "eye", "On screen", "leans malignant,\nnot sure,\nor no score", 820, 110, PLAIN),
)
ARROWS = (("image", "square"), ("square", "gate"), ("square", "net"), ("gate", "rules"), ("net", "rules"), ("rules", "answer"))
WIDE, HIGH = 165, 130

cells = []
for name, icon, title, detail, x, y, look in NODES:
    cells.append(f'<mxCell id="{name}" value="" style="{BOX}{look}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{WIDE}" height="{HIGH}" as="geometry"/></mxCell>')
    for part, value, top, high, style in (("title", title, 46, 20, "fontSize=15;fontStyle=1;"), ("detail", detail, 68, 54, "fontSize=13;")):
        text = escape(value).replace("\n", "&#10;")
        cells.append(f'<mxCell id="{name}-{part}" value="{text}" style="{TEXT}{style}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y + top}" width="{WIDE}" height="{high}" as="geometry"/></mxCell>')
    data = base64.b64encode((HERE / "icons" / f"{icon}.svg").read_bytes()).decode()
    cells.append(f'<mxCell id="{name}-icon" value="" style="shape=image;imageAspect=1;aspect=fixed;image=data:image/svg+xml,{data};" vertex="1" parent="1"><mxGeometry x="{x + WIDE / 2 - 16}" y="{y + 9}" width="32" height="32" as="geometry"/></mxCell>')
for n, (a, b) in enumerate(ARROWS):
    cells.append(f'<mxCell id="e{n}" style="{EDGE}" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')
(HERE / "reading.drawio").write_text(f'<mxfile><diagram name="p"><mxGraphModel page="0" background="#FFFFFF"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>\n')
