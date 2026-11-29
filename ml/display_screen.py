# WasteSort Display Interface

import tkinter as tk
from PIL import Image, ImageTk
from pathlib import Path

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

root.mainloop()