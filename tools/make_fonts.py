"""Convert the profile's OTF fonts to WOFF2 for the web (run once; output is committed).

Redaction comes from ~/Desktop/visual-profile; STIX Two and Fira Mono from TeX Live.
All are under the SIL Open Font License; the licence texts are copied alongside.
"""
from pathlib import Path
from fontTools.ttLib import TTFont

PROFILE = Path.home() / "Desktop/visual-profile/fonts/redaction"
TL = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public")
OUT = Path(__file__).resolve().parents[1] / "site/fonts"

SOURCES = {
    "Redaction-Regular": PROFILE / "Redaction-Regular.otf",
    "Redaction-Italic": PROFILE / "Redaction-Italic.otf",
    "Redaction-Bold": PROFILE / "Redaction-Bold.otf",
    "STIXTwoMath-Regular": TL / "stix2-otf/STIXTwoMath-Regular.otf",
    "STIXTwoText-Regular": TL / "stix2-otf/STIXTwoText-Regular.otf",
    "STIXTwoText-Italic": TL / "stix2-otf/STIXTwoText-Italic.otf",
    "FiraMono-Regular": TL / "fira/FiraMono-Regular.otf",
}

OUT.mkdir(parents=True, exist_ok=True)
for name, src in SOURCES.items():
    font = TTFont(src)
    font.flavor = "woff2"
    font.save(OUT / f"{name}.woff2")
    print(f"{name}: {(OUT / f'{name}.woff2').stat().st_size // 1024} KiB")
