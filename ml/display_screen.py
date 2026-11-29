# WasteSort Display Interface

import tkinter as tk
from PIL import Image, ImageTk, ImageFilter
from pathlib import Path

# Black outline to improve visibility.
def add_outline(image):
    alpha = image.getchannel("A")
    expanded = alpha.filter(ImageFilter.MaxFilter(3))

    outline = Image.new("RGBA", image.size, (0, 0, 0, 0))
    outline.putalpha(expanded)

    return Image.alpha_composite(outline, image)


# Display dimensions so it works well on the display screen

WIDTH = 405
HEIGHT = 720

# Design reference previously designed, now used as a background image for the WasteSort display interface

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "docs" / "assets" / "display_screen.png"

# To create window 

root = tk.Tk()
root.title("WasteSort")
# Leaf window icon
icon_path = BASE_DIR / "docs" / "assets" / "wastesort_icon.png"
app_icon = tk.PhotoImage(file=str(icon_path))
root.iconphoto(True, app_icon)

root.geometry(f"{WIDTH}x{HEIGHT}")
root.resizable(False, False)

# To load design

image = Image.open(IMAGE_PATH)
image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
background = ImageTk.PhotoImage(image)

# To display the image

canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT,
                   highlightthickness=0)
canvas.pack()
canvas.create_image(0, 0, image=background, anchor="nw")

# WasteSort title should be at the top center of the screen.

canvas.create_text(
    WIDTH // 2-15, 35,
    text="WasteSort",
    font=("Arial Black", 36),
    fill="#F5F5F5",
    anchor="center"
)

# Green leaf on the side of the title.
# Same as the existing leaf icon but smaller size.

leaf = Image.open(icon_path).convert("RGBA")
leaf.thumbnail((42,42), Image.Resampling.LANCZOS)
leaf_image = ImageTk.PhotoImage(leaf)

canvas.create_image(
    340, 44,
    image=leaf_image,
    anchor="center"
)

# Slogan is elow the WasteSort title.
# Gold should be the final part of the message.

canvas.create_text(
    WIDTH // 2, 72,
    text="OUR PLANET. OUR CHOICES.",
    font=("Arial", 10, "italic"),
    fill="#F5F5F5",
    anchor="center"
)

canvas.create_text(
    WIDTH // 2, 94,
    text="OUR FUTURE.",
    font=("Arial Black", 10, "italic"),
    fill="#FFC94D",
    anchor="center"
)

# Scanner design
# Dashed circle to indicate the scanning area for the camera.

for angle in range(0, 360, 20):
    canvas.create_arc(
        115, 258, 290, 433,
        start=angle,
        extent=12,
        style=tk.ARC,
        outline="#FFC94D",
        width=2
    )

# Scanner corners to indicate the area where the camera will focus to detect

corners = [
    (108, 277, 108, 251, 134, 251),
    (271, 251, 297, 251, 297, 277),
    (297, 414, 297, 440, 271, 440),
    (134, 440, 108, 440, 108, 414)
]

for corner in corners:
    canvas.create_line(
        *corner,
        fill="#FFC94D",
        width=3,
        capstyle=tk.ROUND,
        joinstyle=tk.ROUND
    )


# The plastic bottle to use as a visual guide to help users position their waste items.

bottle_path = BASE_DIR / "docs" / "assets" / "bottle_outline.png"
bottle = Image.open(bottle_path).convert("RGBA")
bottle = bottle.crop(bottle.getbbox())
bottle.thumbnail((75, 125), Image.Resampling.LANCZOS)
bottle_image = ImageTk.PhotoImage(bottle)

canvas.create_image(
    WIDTH // 2, 346,
    image=bottle_image,
    anchor="center",
    tags="bottle_guide"
)

# Cross helps users center items in the scanner.

canvas.create_line(
    137, 346, 267, 346,
    fill="#BFC5C9",
    width=1,
    tags="cross"
)

canvas.create_line(
    WIDTH // 2, 281, WIDTH // 2, 411,
    fill="#BFC5C9",
    width=1,
    tags="cross"
)

# Label of camera that identifies the preview area of the scanner. 
canvas.create_text(
    WIDTH // 2, 505,
    text="LIVE CAMERA",
    font=("Arial", 10, "bold"),
    fill="#FFFFFF",
    tags="camera_label"
)

canvas.create_text(
    WIDTH // 2, 525,
    text="POSITION YOUR ITEM",
    font=("Arial", 14, "bold"),
    fill="#FFFFFF"
)

canvas.create_text(
    WIDTH // 2, 545,
    text="I N  T H E  S C A N N E R",
    font=("Arial", 10),
    fill="#FFFFFF"
)

# Runded SCAN button
canvas.create_oval(
    105, 565, 155, 615,
    fill="#FFC94D", outline=""
)
canvas.create_rectangle(
    130, 565, 275, 615,
    fill="#FFC94D", outline=""
)
canvas.create_oval(
    250, 565, 300, 615,
    fill="#FFC94D", outline=""
)
canvas.create_arc(
    105, 565, 155, 615,
    start=90, extent=180,
    style=tk.ARC, outline="#000000", width=2
)
canvas.create_arc(
    250, 565, 300, 615,
    start=-90, extent=180,
    style=tk.ARC, outline="#000000", width=2
)
canvas.create_line(
    130, 565, 275, 565,
    fill="#000000", width=2
)
canvas.create_line(
    130, 615, 275, 615,
    fill="#000000", width=2
)
canvas.create_text(
    WIDTH // 2 + 18, 590,
    text="SCAN",
    font=("Arial Black", 20),
    fill="#101820",
    tags="scan_text"
)

# Camera icon in the scan button
camera_path = BASE_DIR / "docs" / "assets" / "camera_outline.png"
camera_icon = Image.open(camera_path).convert("RGBA")
camera_icon = camera_icon.crop(camera_icon.getbbox())
camera_icon.thumbnail((80,80), Image.Resampling.LANCZOS)
camera_image = ImageTk.PhotoImage(camera_icon)

canvas.create_image(
    145, 588,
    image=camera_image,
    anchor="center",
    tags="scan_camera_icon"
)

# Landfill icon.
landfill_path = BASE_DIR / "docs" / "assets" / "landfill_icon.png"
landfill_icon = Image.open(landfill_path).convert("RGBA")
landfill_icon = landfill_icon.crop(landfill_icon.getbbox())
landfill_icon.thumbnail((64, 64), Image.Resampling.LANCZOS)
landfill_icon = add_outline(landfill_icon)
landfill_image = ImageTk.PhotoImage(landfill_icon)

canvas.create_image(
    80, 653,
    image=landfill_image,
    anchor="center",
    tags="landfill_icon"
)
canvas.create_text(
    80, 693,
    text="LANDFILL",
    font=("Arial", 12, "bold"),
    fill="#FFFFFF",
    tags="landfill_label"
)

# Recycle icon.
recycle_path = BASE_DIR / "docs" / "assets" / "recycle_icon.png"
recycle_icon = Image.open(recycle_path).convert("RGBA")
recycle_icon = recycle_icon.crop(recycle_icon.getbbox())
recycle_icon.thumbnail((64, 64), Image.Resampling.LANCZOS)
recycle_icon = add_outline(recycle_icon)
recycle_image = ImageTk.PhotoImage(recycle_icon)

canvas.create_image(
    WIDTH // 2, 653,
    image=recycle_image,
    anchor="center",
    tags="recycle_icon"
)
canvas.create_text(
    WIDTH // 2, 693,
    text="RECYCLE",
    font=("Arial", 12, "bold"),
    fill="#FFFFFF",
    tags="recycle_label"
)

#  Compost icon.
compost_path = BASE_DIR / "docs" / "assets" / "compost_icon.png"
compost_icon = Image.open(compost_path).convert("RGBA")
compost_icon = compost_icon.crop(compost_icon.getbbox())
compost_icon.thumbnail((96,96), Image.Resampling.LANCZOS)
compost_icon = add_outline(compost_icon)
compost_image = ImageTk.PhotoImage(compost_icon)

canvas.create_image(
    325, 653,
    image=compost_image,
    anchor="center",
    tags="compost_icon"
)
canvas.create_text(
    325, 693,
    text="COMPOST",
    font=("Arial", 12, "bold"),
    fill="#FFFFFF",
    tags="compost_label"
)

# Add black outline to category labels and icons so they are easier to read against the bright background
for tag in ("compost_label", "recycle_label", "landfill_label"):
    x, y = canvas.coords(tag)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shadow = canvas.create_text(
            x + dx, y + dy,
            text=canvas.itemcget(tag, "text"),
            font=("Arial", 12, "bold"),
            fill="#000000"
        )
        canvas.tag_lower(shadow, tag)

# Restore scan button to original
def reset_scan():
    canvas.itemconfigure(
        "scan_camera_icon", state="normal"
    )
    canvas.coords("scan_text", WIDTH // 2 + 18, 590)
    canvas.itemconfigure(
        "scan_text",
        text="SCAN",
        font=("Arial Black", 20)
    )

# SCAN button
def on_scan_click(event):
    x, y = event.x, event.y
    # To not have additional clicks on scan while in progress
    if canvas.itemcget("scan_text", "text") == "SCANNING...":
        return
    if 105 <= x <= 300 and 565 <= y <= 615:
        canvas.itemconfigure(
            "scan_camera_icon", state="hidden"
        )
        canvas.coords("scan_text", WIDTH // 2, 590)
        canvas.itemconfigure(
            "scan_text",
            text="SCANNING...",
            font=("Arial Black", 14)
        )
        # Test scanning for three seconds.
        root.after(3000, reset_scan)

# Clicks on the display.
canvas.bind("<Button-1>", on_scan_click)


root.mainloop()
