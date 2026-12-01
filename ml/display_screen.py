# WasteSort Display Interface

import tkinter as tk
from unittest import result
from PIL import Image, ImageTk, ImageFilter, ImageOps, ImageDraw
from pathlib import Path
from pi_demo import FrameSource, Classifier, Arduino
import platform

# Black outline to improve visibility.
def add_outline(image):
    alpha = image.getchannel("A")
    expanded = alpha.filter(ImageFilter.MaxFilter(3))

    outline = Image.new("RGBA", image.size, (0, 0, 0, 0))
    outline.putalpha(expanded)

    return Image.alpha_composite(outline, image)

# White icon
def make_white_icon(image):
    image = image.convert("RGBA")
    white_icon = Image.new("RGBA", image.size, "white")
    white_icon.putalpha(image.getchannel("A"))
    return white_icon


# Display dimensions so it works well on the display screen

WIDTH = 405
HEIGHT = 720

DESIGN_WIDTH = WIDTH
DESIGN_HEIGHT = HEIGHT

SCALE = 720 / DESIGN_WIDTH if platform.system() == "Linux" else 1.0

# original design to device coordinates to be able to have full screen on Raspberry Pi
def scale(value):
    return round(value * SCALE)

# circular camera preview.
PREVIEW_SIZE = scale(175)
camera_mask = Image.new("L", (PREVIEW_SIZE, PREVIEW_SIZE), 0)
ImageDraw.Draw(camera_mask).ellipse(
    (0, 0, PREVIEW_SIZE - 1, PREVIEW_SIZE - 1),
    fill=255
)

#Store connection to live camera feed and the latest frame for AI classification
camera_source = None
latest_frame = None

# Design reference previously designed, now used as a background image for the WasteSort display interface

BASE_DIR = Path(__file__).resolve().parent.parent
# model.
CHECKPOINT_PATH = (
    BASE_DIR / "reports" /
    "week5_realwaste_layer4_seed42" /
    "layer4" / "best.pt"
)

IMAGE_PATH = BASE_DIR / "docs" / "assets" / "display_screen.png"

# To create window 

root = tk.Tk()
root.title("WasteSort")
# Leaf window icon
icon_path = BASE_DIR / "docs" / "assets" / "wastesort_icon.png"
app_icon = tk.PhotoImage(file=str(icon_path))
root.iconphoto(True, app_icon)

# Set window size
root.geometry(f"{round(WIDTH * SCALE)}x{round(HEIGHT * SCALE)}")
root.resizable(False, False)

# To have fullscreen on Raspberry Pi.
if platform.system() == "Linux":
    root.attributes("-fullscreen", True)
    root.bind("<Escape>", lambda event: close_app())

# To load design

image = Image.open(IMAGE_PATH)
image = image.resize(
    (round(WIDTH * SCALE), round(HEIGHT * SCALE)),
    Image.Resampling.LANCZOS
)
background = ImageTk.PhotoImage(image)

# To display the image

canvas = tk.Canvas(
    root,
    width=round(WIDTH * SCALE),
    height=round(HEIGHT * SCALE),
    highlightthickness=0
)
canvas.pack()

# close button touchscreen fullscreen mode.
if platform.system() == "Linux":
    close_button = tk.Button(
        root,
        text="✕",
        font=("Arial", 16, "bold"),
        bg="#101820",
        fg="#FFFFFF",
        relief="flat",
        command=lambda: close_app()
    )

    close_button.place(
        relx=0.98,
        rely=0.01,
        anchor="ne"
    )

canvas.create_image(0, 0, image=background, anchor="nw")

# Camera feed inside circular scan
camera_preview = canvas.create_image(
    scale(WIDTH // 2), scale(346),
    anchor="center",
    tags="camera_preview"
)

# WasteSort title should be at the top center of the screen.

canvas.create_text(
    scale(WIDTH // 2 - 15), scale(35),
    text="WasteSort",
    font=("Arial Black", scale(36)),
    fill="#F5F5F5",
    anchor="center"
)

# Green leaf on the side of the title.
# Same as the existing leaf icon but smaller size.

leaf = Image.open(icon_path).convert("RGBA")
leaf.thumbnail(
    (scale(42), scale(42)),
    Image.Resampling.LANCZOS
)
leaf_image = ImageTk.PhotoImage(leaf)

canvas.create_image(
    scale(340), scale(44),
    image=leaf_image,
    anchor="center"
)

# Slogan is elow the WasteSort title.
# Gold should be the final part of the message.

canvas.create_text(
    scale(WIDTH // 2), scale(72),
    text="OUR PLANET. OUR CHOICES.",
    font=("Arial", scale(10), "italic"),
    fill="#F5F5F5",
    anchor="center"
)

canvas.create_text(
    scale(WIDTH // 2), scale(94),
    text="OUR FUTURE.",
    font=("Arial Black", scale(10), "italic"),
    fill="#FFC94D",
    anchor="center"
)

# Scanner design
# Dashed circle to indicate the scanning area for the camera.

for angle in range(0, 360, 20):
    canvas.create_arc(
        scale(115), scale(258),
        scale(290), scale(433),
        start=angle,
        extent=12,
        style=tk.ARC,
        outline="#FFC94D",
        width=scale(2)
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
        *(scale(value) for value in corner),
        fill="#FFC94D",
        width=scale(3),
        capstyle=tk.ROUND,
        joinstyle=tk.ROUND
    )


# The plastic bottle to use as a visual guide to help users position their waste items.

bottle_path = BASE_DIR / "docs" / "assets" / "bottle_outline.png"
bottle = Image.open(bottle_path).convert("RGBA")
bottle = bottle.crop(bottle.getbbox())
bottle.thumbnail(
    (scale(75), scale(125)),
    Image.Resampling.LANCZOS
)
bottle_image = ImageTk.PhotoImage(bottle)

canvas.create_image(
    scale(WIDTH // 2), scale(346),
    image=bottle_image,
    anchor="center",
    tags="bottle_guide"
)

# Cross helps users center items in the scanner.

canvas.create_line(
    scale(137), scale(346),
    scale(267), scale(346),
    fill="#BFC5C9",
    width=scale(1),
    tags="cross"
)

canvas.create_line(
    scale(WIDTH // 2), scale(281),
    scale(WIDTH // 2), scale(411),
    fill="#BFC5C9",
    width=scale(1),
    tags="cross"
)

# Label of camera that identifies the preview area of the scanner. 
canvas.create_text(
    scale(WIDTH // 2), scale(505),
    text="LIVE CAMERA",
    font=("Arial", scale(10), "bold"),
    fill="#FFFFFF",
    tags="camera_label"
)

canvas.create_text(
    scale(WIDTH // 2), scale(525),
    text="POSITION YOUR ITEM",
    font=("Arial", scale(14), "bold"),
    fill="#FFFFFF",
    tags="position_label"
)

canvas.create_text(
    scale(WIDTH // 2), scale(545),
    text="I N  T H E  S C A N N E R",
    font=("Arial", scale(10)),
    fill="#FFFFFF",
    tags="scanner_label"
)

# Runded SCAN button
canvas.create_oval(
    scale(105), scale(565),
    scale(155), scale(615),
    fill="#FFC94D", outline=""
)
canvas.create_rectangle(
    scale(130), scale(565),
    scale(275), scale(615),
    fill="#FFC94D", outline=""
)
canvas.create_oval(
    scale(250), scale(565),
    scale(300), scale(615),
    fill="#FFC94D", outline=""
)
canvas.create_arc(
    scale(105), scale(565),
    scale(155), scale(615),
    start=90, extent=180,
    style=tk.ARC,
    outline="#000000",
    width=scale(2)
)
canvas.create_arc(
    scale(250), scale(565),
    scale(300), scale(615),
    start=-90, extent=180,
    style=tk.ARC,
    outline="#000000",
    width=scale(2)
)
canvas.create_line(
    scale(130), scale(565),
    scale(275), scale(565),
    fill="#000000", width=scale(2)
)
canvas.create_line(
    scale(130), scale(615),
    scale(275), scale(615),
    fill="#000000", width=scale(2)
)
canvas.create_text(
    scale(WIDTH // 2 + 18), scale(590),
    text="SCAN",
    font=("Arial Black", scale(20)),
    fill="#101820",
    tags="scan_text"
)

# Camera icon in the scan button
camera_path = BASE_DIR / "docs" / "assets" / "camera_outline.png"
camera_icon = Image.open(camera_path).convert("RGBA")
camera_icon = camera_icon.crop(camera_icon.getbbox())
camera_icon.thumbnail(
    (scale(80), scale(80)),
    Image.Resampling.LANCZOS
)
camera_image = ImageTk.PhotoImage(camera_icon)

canvas.create_image(
    scale(145), scale(588),
    image=camera_image,
    anchor="center",
    tags="scan_camera_icon"
)

# Landfill icon.
landfill_path = BASE_DIR / "docs" / "assets" / "landfill_icon.png"
landfill_icon = Image.open(landfill_path).convert("RGBA")
landfill_icon = landfill_icon.crop(landfill_icon.getbbox())
landfill_icon.thumbnail(
    (scale(64), scale(64)),
    Image.Resampling.LANCZOS
)
landfill_icon = add_outline(landfill_icon)
landfill_image = ImageTk.PhotoImage(landfill_icon)

canvas.create_image(
    scale(80), scale(653),
    image=landfill_image,
    anchor="center",
    tags="landfill_icon"
)
canvas.create_text(
    scale(80), scale(693),
    text="LANDFILL",
    font=("Arial", scale(12), "bold"),
    fill="#FFFFFF",
    tags="landfill_label"
)

# Recycle icon.
recycle_path = BASE_DIR / "docs" / "assets" / "recycle_icon.png"
recycle_icon = Image.open(recycle_path).convert("RGBA")
recycle_icon = recycle_icon.crop(recycle_icon.getbbox())
recycle_icon.thumbnail(
    (scale(64), scale(64)),
    Image.Resampling.LANCZOS
)
recycle_icon = add_outline(recycle_icon)
recycle_image = ImageTk.PhotoImage(recycle_icon)

canvas.create_image(
    scale(WIDTH // 2), scale(653),
    image=recycle_image,
    anchor="center",
    tags="recycle_icon"
)
canvas.create_text(
    scale(WIDTH // 2), scale(693),
    text="RECYCLE",
    font=("Arial", scale(12), "bold"),
    fill="#FFFFFF",
    tags="recycle_label"
)

#  Compost icon.
compost_path = BASE_DIR / "docs" / "assets" / "compost_icon.png"
compost_icon = Image.open(compost_path).convert("RGBA")
compost_icon = compost_icon.crop(compost_icon.getbbox())
compost_icon.thumbnail(
    (scale(96), scale(96)),
    Image.Resampling.LANCZOS
)
compost_icon = add_outline(compost_icon)
compost_image = ImageTk.PhotoImage(compost_icon)

canvas.create_image(
    scale(325), scale(653),
    image=compost_image,
    anchor="center",
    tags="compost_icon"
)
canvas.create_text(
    scale(325), scale(693),
    text="COMPOST",
    font=("Arial", scale(12), "bold"),
    fill="#FFFFFF",
    tags="compost_label"
)

# Add black outline to category labels and icons so they are easier to read against the bright background
for tag in ("compost_label", "recycle_label", "landfill_label"):
    x, y = canvas.coords(tag)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shadow = canvas.create_text(
            x + scale(dx), y + scale(dy),
            text=canvas.itemcget(tag, "text"),
            font=("Arial", scale(12), "bold"),
            fill="#000000"
        )
        canvas.tag_lower(shadow, tag)

# White icons for result circles.
result_icons = {
    "Recyclable": ImageTk.PhotoImage(
        make_white_icon(recycle_icon)
    ),
    "Compost": ImageTk.PhotoImage(
        make_white_icon(compost_icon)
    ),
    "Landfill": ImageTk.PhotoImage(
        make_white_icon(landfill_icon)
    )
}

# Background colors for classifications
RESULT_COLORS = {
    "Recyclable": "#185FA5",
    "Compost": "#3B6D11",
    "Landfill": "#A32D2D",
    "Needs review": "#A67C00"
}

# Circular background for classification
result_circle = canvas.create_oval(
    scale(110), scale(253),
    scale(295), scale(438),
    fill="#185FA5",
    outline="",
    state="hidden"
)
# Show the correct icon in white
result_icon = canvas.create_image(
    scale(WIDTH // 2), scale(315),
    anchor="center",
    state="hidden"
)
# Show the predicted category
result_category = canvas.create_text(
    scale(WIDTH // 2), scale(365),
    text="",
    font=("Arial Black", scale(12)),
    fill="#FFFFFF",
    anchor="center",
    state="hidden"
)

# Show corresponding waste bin
result_bin = canvas.create_text(
    scale(WIDTH // 2), scale(389),
    text="",
    font=("Arial", scale(9)),
    fill="#FFFFFF",
    anchor="center",
    width=scale(135),
    justify="center",
    state="hidden"
)
RESULT_BINS = {
    "Recyclable": "Place in the blue bin",
    "Compost": "Place in the green bin",
    "Landfill": "Place in the red bin",
    "Needs review": "Please scan again"
}

# Warning triangle for needs review
review_symbol = canvas.create_polygon(
    scale(202), scale(280),
    scale(170), scale(337),
    scale(234), scale(337),
    fill="",
    outline="#FFFFFF",
    width=scale(4),
    state="hidden"
)

review_mark = canvas.create_text(
    scale(WIDTH // 2), scale(317),
    text="!",
    font=("Arial Black", scale(26)),
    fill="#FFFFFF",
    state="hidden"
)

# Restore scan button to original
def reset_scan():
    canvas.itemconfigure("scan_camera_icon", state="normal")
    canvas.coords(
        "scan_text",
        scale(WIDTH // 2 + 18), scale(590)
    )
    canvas.itemconfigure(
        "scan_text",
        text="SCAN",
        font=("Arial Black", scale(20))
    )

# Hide result and restore scanner.
def hide_result():
    canvas.itemconfigure(result_circle, state="hidden")
    canvas.itemconfigure(result_icon, state="hidden")
    canvas.itemconfigure(result_category, state="hidden")
    canvas.itemconfigure(result_bin, state="hidden")
    canvas.itemconfigure(review_symbol, state="hidden")
    canvas.itemconfigure(review_mark, state="hidden")

    # Turn off LEDs when result screen resets
    arduino.send(b"X")

     # Back to original scanner
    canvas.itemconfigure(
        "camera_label",
        text="LIVE CAMERA" if latest_frame is not None
        else "CAMERA UNAVAILABLE"
    )

    canvas.itemconfigure(
        "position_label",
        text="POSITION YOUR ITEM"
    )

    canvas.itemconfigure(
        "scanner_label",
        text="I N  T H E  S C A N N E R"
    )
    # Restore button
    reset_scan()

#show the result
def show_result(result):
    category = result["category"]
     # classification results to Arduino LED
    led_commands = {
        "Recyclable": b"R",
        "Landfill": b"L",
        "Compost": b"C",
        "Needs review": b"X"
    }
    arduino.send(led_commands.get(category, b"X"))

    # background color.
    canvas.itemconfigure(
        result_circle,
        fill=RESULT_COLORS[category],
        state="normal"
    )

    #name.
    canvas.itemconfigure(
        result_category,
        text=category.upper(),
        state="normal"
    )

    # correct bin
    canvas.itemconfigure(
        result_bin,
        text=RESULT_BINS[category],
        state="normal"
    )

     # symbol
    if category == "Needs review":
        canvas.itemconfigure(result_icon, state="hidden")
        canvas.itemconfigure(review_symbol, state="normal")
        canvas.itemconfigure(review_mark, state="normal")
    else:
        canvas.itemconfigure(review_symbol, state="hidden")
        canvas.itemconfigure(review_mark, state="hidden")

        canvas.itemconfigure(
            result_icon,
            image=result_icons[category],
            state="normal"
        )
    # Detected item and model confidence
    canvas.itemconfigure(
        "camera_label",
        text="SCAN COMPLETE"
    )

    canvas.itemconfigure(
        "position_label",
        text=f"DETECTED: {result['label'].upper()}"
    )

    canvas.itemconfigure(
        "scanner_label",
        text=f"CONFIDENCE: {result['confidence']:.1%}"
    )
     # classification complete.
    canvas.itemconfigure(
        "scan_text",
        text="COMPLETE"
    )
    # result visible
    root.after(10000, hide_result)

# Classify camera frame using trained AI model.
def classify_item():
    if latest_frame is None:
        print("No camera frame available.")
        reset_scan()
        return
    
    try:
        result = classifier.predict(latest_frame.copy())
       # TEST
        # result = {
        #     "label": "Plastic",
        #     "confidence": 0.95,
        #     "category": "Recyclable"
        # }
        # TEST
        # result = {
        #     "label": "Food Organics",
        #     "confidence": 0.92,
        #     "category": "Compost"
        # }
        # TEST
        # result = {
        #     "label": "Textile Trash",
        #     "confidence": 0.93,
        #     "category": "Landfill"
        # }
        # TEST
        # result = {
        #     "label": "Plastic",
        #     "confidence": 0.42,
        #     "category": "Needs review"
        # }
    

        # Print the prediction in the terminal for testing.
        print("Detected:", result["label"])
        print("Confidence:", f"{result['confidence']:.1%}")
        print("Category:", result["category"])
        show_result(result)

    except Exception as error:
        print(f"Classification error: {error}")
        reset_scan()

# To give user time to place item before scan
def scan_countdown(seconds):
    if seconds > 0:
        canvas.itemconfigure(
            "scan_text",
            text=str(seconds)
        )

        root.after(1000, lambda: scan_countdown(seconds - 1))
    else:
        canvas.itemconfigure(
            "scan_text",
            text="SCANNING..."
        )

        root.after(100, classify_item)

# SCAN button
def on_scan_click(event):
    x, y = event.x, event.y
    # To not have additional clicks on scan while in progress
    if canvas.itemcget("scan_text", "text") != "SCAN":
        return
    if scale(105) <= x <= scale(300) and scale(565) <= y <= scale(615):
        canvas.itemconfigure(
            "scan_camera_icon", state="hidden"
        )
        canvas.coords(
            "scan_text",
            scale(WIDTH // 2), scale(590)
        )
        canvas.itemconfigure(
            "scan_text",
            text="SCANNING...",
            font=("Arial Black", scale(14))
        )
        # Start countdown before scanning to give user time to place item in scanner
        scan_countdown(3)

# Clicks on the display.
canvas.bind("<Button-1>", on_scan_click)


# Stops camera before closing
def close_app():
    arduino.close()
    if camera_source is not None:
        camera_source.close()
    root.destroy()

# Window close button safely.
root.protocol("WM_DELETE_WINDOW", close_app)


# Camera preview inside the circular scanner
def update_camera():
    global latest_frame

    # Camera read failures without crashing
    try:
        frame = camera_source.read()
        latest_frame = frame.copy()
    except Exception as error:
        latest_frame = None
        print(f"Camera error: {error}")
        canvas.itemconfigure("camera_label", text="CAMERA UNAVAILABLE")
        return

    preview = ImageOps.fit(
        Image.fromarray(frame),
        (PREVIEW_SIZE, PREVIEW_SIZE)
    )
    preview.putalpha(camera_mask)

    photo = ImageTk.PhotoImage(preview)
    canvas.itemconfigure(camera_preview, image=photo)
    canvas.camera_photo = photo

    # Refresh every 100 milliseconds.
    root.after(100, update_camera)

# Load model for waste classification.
classifier = Classifier(
    checkpoint=CHECKPOINT_PATH,
    threshold=0.60,
    review_rule="any"
)
arduino = Arduino()

# Initialize camera and start live preview.
try:
    # Camera based on system.
    camera_type = "picamera2" if platform.system() == "Linux" else "opencv"
    camera_source = FrameSource(camera_type)
    
    update_camera()
except Exception as error:
    print(f"Camera initialization failed: {error}")
    canvas.itemconfigure(
        "camera_label",
        text="CAMERA UNAVAILABLE"
    )

root.mainloop()
