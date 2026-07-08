#!/usr/bin/env python3
"""Pack SVG/PNG into a minimal Microsoft Visio (.vsdx) file."""
from __future__ import annotations

import base64
import zipfile
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parent
SVG_PATH = FIG_DIR / "oscc_framework_figure3_revised.svg"
PNG_PATH = FIG_DIR / "oscc_framework_figure3_revised.png"
VSDX_PATH = FIG_DIR / "oscc_framework_figure3_revised.vsdx"

# Visio uses inches; page ~16 x 10.5 in at 96 dpi -> embed PNG scaled to page
PAGE_W = 16.0
PAGE_H = 10.5

png_b64 = base64.b64encode(PNG_PATH.read_bytes()).decode("ascii")

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/visio/document.xml" ContentType="application/vnd.ms-visio.drawing.main+xml"/>
  <Override PartName="/visio/pages/pages.xml" ContentType="application/vnd.ms-visio.pages+xml"/>
  <Override PartName="/visio/pages/page1.xml" ContentType="application/vnd.ms-visio.page+xml"/>
  <Override PartName="/visio/windows.xml" ContentType="application/vnd.ms-visio.window+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>
"""

RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/document" Target="visio/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>
"""

CORE = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/"
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>OSCC Adaptive Aggressiveness Factor Controller</dc:title>
  <dc:creator>OSCC Figure Generator</dc:creator>
  <dcterms:created xsi:type="dcterms:W3CDTF">2026-06-06T00:00:00Z</dcterms:created>
</cp:coreProperties>
"""

APP = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">
  <Application>Microsoft Visio</Application>
  <Company>OSCC</Company>
</Properties>
"""

DOCUMENT = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<VisioDocument xmlns="http://schemas.microsoft.com/office/visio/2012/main" xml:space="preserve">
  <DocumentSettings DefaultTextStyle="3" DefaultLineStyle="3" DefaultFillStyle="3"/>
  <Colors>
    <ColorEntry IX="24" RGB="#FF222222"/>
  </Colors>
  <FaceNames>
    <FaceName ID="0" Name="Arial" CharSets="1614746725" Panose="020b0604030504040204"/>
  </FaceNames>
  <StyleSheets>
    <StyleSheet ID="0" NameU="No Style" IsCustomNameU="1" Name="No Style" IsCustomName="1">
      <Cell N="LineWeight" V="0.01"/>
      <Cell N="LineColor" V="0"/>
      <Cell N="LinePattern" V="1"/>
      <Cell N="FillForegnd" V="1"/>
      <Cell N="FillBkgnd" V="0"/>
      <Cell N="FillPattern" V="1"/>
      <Cell N="Font" V="Arial"/>
      <Cell N="FontSize" V="0.16666666666666666"/>
    </StyleSheet>
    <StyleSheet ID="3" NameU="Normal" IsCustomNameU="1" Name="Normal" IsCustomName="1" LineStyle="0" FillStyle="0" TextStyle="0"/>
  </StyleSheets>
  <DocumentSheet NameU="TheDoc" IsCustomNameU="1" Name="TheDoc" IsCustomName="1" LineStyle="0" FillStyle="0" TextStyle="0">
    <Cell N="PageWidth" V="{PAGE_W}"/>
    <Cell N="PageHeight" V="{PAGE_H}"/>
    <Cell N="ShdwObliqueAngle" V="0"/>
    <Cell N="ShdwScaleFactor" V="1"/>
  </DocumentSheet>
</VisioDocument>
""".format(PAGE_W=PAGE_W, PAGE_H=PAGE_H)

DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/pages" Target="pages/pages.xml"/>
  <Relationship Id="rId2" Type="http://schemas.microsoft.com/visio/2010/relationships/windows" Target="windows.xml"/>
</Relationships>
"""

PAGES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Pages xmlns="http://schemas.microsoft.com/office/visio/2012/main" xml:space="preserve">
  <Page ID="0" NameU="Page-1" Name="Page-1" ViewScale="1" ViewCenterX="8" ViewCenterY="5.25">
    <PageSheet LineStyle="0" FillStyle="0" TextStyle="0">
      <Cell N="PageWidth" V="{PAGE_W}"/>
      <Cell N="PageHeight" V="{PAGE_H}"/>
      <Cell N="ShdwOffsetX" V="0.125"/>
      <Cell N="ShdwOffsetY" V="-0.125"/>
      <Cell N="PageScale" V="1" U="IN"/>
      <Cell N="DrawingScale" V="1" U="IN"/>
      <Cell N="DrawingSizeType" V="0"/>
      <Cell N="DrawingScaleType" V="0"/>
      <Cell N="InhibitSnap" V="0"/>
      <Cell N="PageLockReplace" V="0" F="No Formula"/>
      <Cell N="PageLockDuplicate" V="0" F="No Formula"/>
      <Cell N="UIVisibility" V="0"/>
      <Cell N="ShdwType" V="0"/>
      <Cell N="ShdwObliqueAngle" V="0"/>
      <Cell N="ShdwScaleFactor" V="1"/>
      <Cell N="DrawingResizeType" V="1"/>
    </PageSheet>
    <Rel r:id="rId1"/>
  </Page>
</Pages>
""".format(PAGE_W=PAGE_W, PAGE_H=PAGE_H)

PAGES_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/page" Target="page1.xml"/>
</Relationships>
"""

PAGE1_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/image1.png"/>
</Relationships>
"""

# Embed diagram as a single foreign bitmap shape covering the page
PAGE1 = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<PageContents xmlns="http://schemas.microsoft.com/office/visio/2012/main" xml:space="preserve">
  <Shapes>
    <Shape ID="1" NameU="Diagram" Name="Diagram" Type="Foreign" LineStyle="3" FillStyle="3" TextStyle="3">
      <XForm>
        <PinX V="{PAGE_W / 2}"/>
        <PinY V="{PAGE_H / 2}"/>
        <Width V="{PAGE_W}"/>
        <Height V="{PAGE_H}"/>
      </XForm>
      <ForeignData ForeignType="Bitmap" CompressionType="PNG" ObjectType="2">
        <Rel r:id="rId1"/>
      </ForeignData>
      <Text/>
    </Shape>
  </Shapes>
</PageContents>
"""

WINDOWS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Windows xmlns="http://schemas.microsoft.com/office/visio/2012/main">
  <Window ID="0" WindowType="Drawing" WindowState="1073741824" WindowLeft="100" WindowTop="100" WindowWidth="1600" WindowHeight="900" ContainerType="Page" Page="0"/>
</Windows>
"""


def build_vsdx() -> None:
    if not PNG_PATH.exists():
        raise SystemExit(f"Missing PNG: {PNG_PATH}")

    with zipfile.ZipFile(VSDX_PATH, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("docProps/core.xml", CORE)
        z.writestr("docProps/app.xml", APP)
        z.writestr("visio/document.xml", DOCUMENT)
        z.writestr("visio/_rels/document.xml.rels", DOC_RELS)
        z.writestr("visio/pages/pages.xml", PAGES)
        z.writestr("visio/pages/_rels/pages.xml.rels", PAGES_RELS)
        z.writestr("visio/pages/page1.xml", PAGE1)
        z.writestr("visio/pages/_rels/page1.xml.rels", PAGE1_RELS)
        z.writestr("visio/windows.xml", WINDOWS)
        z.writestr("visio/media/image1.png", PNG_PATH.read_bytes())

    print(f"Wrote {VSDX_PATH} ({VSDX_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build_vsdx()
