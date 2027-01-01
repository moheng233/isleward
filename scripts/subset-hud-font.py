# /// script
# dependencies = ["fonttools==4.69.1"]
# ///
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from sys import argv
from urllib.request import urlopen

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

root = Path(__file__).resolve().parents[1]
fonts = root / "assets/fonts"
revision = "2894aab31764f10f29c421bdfd2340d3b382d384"
url = f"https://raw.githubusercontent.com/google/fonts/{revision}/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf"
if len(argv) == 2:
    source = Path(argv[1]).read_bytes()
elif len(argv) == 1:
    with urlopen(url, timeout=60) as response:
        source = response.read()
else:
    raise SystemExit("usage: subset-hud-font.py [SOURCE_TTF]")
if sha256(source).hexdigest() != "a3041811a78c361b1de50f953c805e0244951c21c5bd412f7232ef0d899af0da":
    raise ValueError("Unexpected Noto Sans SC source")

font = TTFont(BytesIO(source), recalcTimestamp=False)
codepoints = set(range(32, 127))
for path in (
    *sorted((root / "examples/workshop/panel").glob("*.rs")),
    *sorted((root / "examples/workshop/pvs").glob("*.rs")),
    "examples/workshop/mechanisms.rs", "examples/workshop/mechanisms/display.rs",
    "examples/workshop/pvs.rs", "examples/workshop/rotor.rs",
    "examples/workshop/platforms.rs", "examples/workshop/voyage.rs",
    "examples/workshop/helm.rs",
    "crates/isleward_logic/src/logic/physics/rotor.rs", "crates/isleward_logic/src/logic/physics.rs",
    "examples/workshop/mod.rs", "examples/workshop/build.rs", "examples/workshop/panel.rs", "examples/workshop/forest.rs",
    "examples/workshop/fittings.rs", "examples/workshop/overlay.rs", "examples/workshop/gravity.rs",
    "examples/workshop/weld.rs", "src/scenes/mod.rs", "src/scenes/hud.rs",
    "examples/workshop/inspector.rs", "examples/workshop/inspector/display.rs",
    "examples/workshop/inspector/draw.rs", "examples/workshop/inspector/solver.rs",
    "crates/isleward_logic/src/logic/physics/objects.rs",
):
    text = (root / path).read_text(encoding="utf-8")
    codepoints.update(ord(c) for c in text if not c.isascii())
if missing := codepoints - font.getBestCmap().keys():
    raise ValueError(f"Missing glyphs: {sorted(map(chr, missing))}")

subsetter = subset.Subsetter()
subsetter.populate(unicodes=codepoints)
subsetter.subset(font)
instantiateVariableFont(font, {"wght": 500}, inplace=True, updateFontNames=True)
font["name"].setName((fonts / "OFL.txt").read_text(encoding="utf-8"), 13, 3, 1, 0x409)
font.save(fonts / "NotoSansSC-Hud.ttf")
