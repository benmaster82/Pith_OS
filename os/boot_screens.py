"""Boot screens for GRUB: the Pithos mark, a themed menu and a loading bar.

GRUB reads the model in pieces; after each piece the image switches the
background to the next frame, so the bar advances while the model loads.
Writes theme.txt, menu.png and load-00.png ... load-NN.png into a directory.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1024, 768                  # the mode GRUB sets and the kernel keeps
PAGE, TRACK = (0x00, 0x00, 0x00), (0x1a, 0x22, 0x28)
TEXT, MUTED, FAINT = (0xe6, 0xf2, 0xf8), (0x93, 0xa4, 0xae), (0x5c, 0x6a, 0x73)
ACCENT = (0xd6, 0xf0, 0xfb)
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BAR_WIDTH, BAR_TOP = 420, 500


def header(mark, subtitle):
    """Page colour, the mark, "Pithos CORE" and the model line."""
    image = Image.new("RGB", (WIDTH, HEIGHT), PAGE)
    logo = mark.resize((150, 150), Image.LANCZOS)
    image.paste(logo, ((WIDTH - 150) // 2, 150), logo)
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(BOLD, 44)
    first, second = "Pithos ", "CORE"
    width = draw.textlength(first, font=title) + draw.textlength(second, font=title)
    x = (WIDTH - width) / 2
    draw.text((x, 320), first, font=title, fill=TEXT)
    draw.text((x + draw.textlength(first, font=title), 320), second, font=title, fill=ACCENT)
    small = ImageFont.truetype(REGULAR, 18)
    draw.text((WIDTH / 2, 392), subtitle, font=small, fill=MUTED, anchor="mm")
    return image


def frame(base, fraction, label):
    image = base.copy()
    draw = ImageDraw.Draw(image)
    left = (WIDTH - BAR_WIDTH) // 2
    draw.rounded_rectangle((left, BAR_TOP, left + BAR_WIDTH, BAR_TOP + 8), radius=4, fill=TRACK)
    filled = round(BAR_WIDTH * fraction)
    if filled >= 8:
        draw.rounded_rectangle((left, BAR_TOP, left + filled, BAR_TOP + 8), radius=4, fill=ACCENT)
    small = ImageFont.truetype(REGULAR, 16)
    draw.text((WIDTH / 2, BAR_TOP + 34), label, font=small, fill=FAINT, anchor="mm")
    return image


THEME = """# Pithos CORE boot menu
title-text: ""
desktop-image: "menu.png"
desktop-color: "#000000"
terminal-font: "{font}"

+ boot_menu {{
    left = 30%
    top = 450
    width = 40%
    height = 120
    item_font = "{font}"
    item_color = "#93a4ae"
    selected_item_font = "{font}"
    selected_item_color = "#f6fcff"
    item_height = 30
    item_spacing = 6
    item_padding = 0
    icon_width = 0
    icon_height = 0
    item_icon_space = 0
    scrollbar = false
}}

+ label {{
    left = 0
    top = 600
    width = 100%
    align = "center"
    id = "__timeout__"
    text = "Starting the first entry in %d s  ·  ↑ ↓ choose  ·  Enter starts"
    color = "#5c6a73"
    font = "{font}"
}}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mark", type=Path, help="square RGBA logo")
    parser.add_argument("output", type=Path)
    parser.add_argument("--subtitle", default="LFM3-1.7B · Q4_K_M")
    parser.add_argument("--frames", type=int, default=20, help="pieces of the model")
    parser.add_argument("--font", default="DejaVu Sans Regular 18", help="GRUB font name for the menu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mark = Image.open(args.mark).convert("RGBA")
    base = header(mark, args.subtitle)
    base.save(args.output / "menu.png", optimize=True)
    for index in range(args.frames + 1):
        fraction = index / args.frames
        label = "Starting…" if index == args.frames else f"Loading the model into memory  {round(fraction * 100)}%"
        frame(base, fraction, label).save(args.output / f"load-{index:02d}.png", optimize=True)
    (args.output / "theme.txt").write_text(THEME.format(font=args.font), encoding="utf-8")


if __name__ == "__main__":
    main()
