"""A native, full-resolution image viewer for desktop inspections."""

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk


class MapLens:
    """One input lens shared by all anomaly maps for the current result."""

    def __init__(self, source, display, original, caption, factor=2):
        self.factor = factor
        self.source, self.display = source, display
        self.original, self.caption = original, caption
        self.size = original.width(), original.height()
        self.pinned = False
        self.point = None

    def attach(self, widget, size, model):
        widget.configure(cursor="crosshair")
        widget.bind("<Motion>", lambda event: self.follow(event, size, model))
        widget.bind("<Leave>", lambda _: self.restore())
        widget.bind("<Button-1>", lambda event: self.toggle(event, size, model))

    def restore(self):
        if not self.pinned:
            self.point = None
            self.display.configure(image=self.original)
            self.caption.configure(text="Orijinal görüntü")
            self.photo = None

    def toggle(self, event, size, model):
        if self.pinned:
            self.pinned = False
            self.restore()
        else:
            self.follow(event, size, model)
            if self.point is not None:
                self.pinned = True
                self.update_caption()

    def update_caption(self):
        level = f"{self.factor:g}".replace(".", ",")
        state = "sabit" if self.pinned else "yakın plan"
        self.caption.configure(text=f"{self.model} · {level}× {state}")

    def set_factor(self, factor):
        self.factor = factor
        if self.point is not None:
            self.render()

    def follow(self, event, size, model):
        if self.pinned:
            return
        # Exclude the label border and map pixel centers to the uncolored input.
        w, h = size
        x = event.x - (event.widget.winfo_width() - w) // 2
        y = event.y - (event.widget.winfo_height() - h) // 2
        if not (0 <= x < w and 0 <= y < h):
            self.restore()
            return
        self.point = (x + .5) / w, (y + .5) / h
        self.model = model
        self.render()

    def render(self):
        u, v = self.point
        width, height = self.size
        sx = self.source.width / (self.factor * width)
        sy = self.source.height / (self.factor * height)
        cx, cy = width // 2, height // 2
        view = self.source.transform(
            self.size, Image.Transform.AFFINE,
            (sx, 0, u * self.source.width - (cx + .5) * sx,
             0, sy, v * self.source.height - (cy + .5) * sy),
            resample=Image.Resampling.BILINEAR, fillcolor="#0E141D")
        draw = ImageDraw.Draw(view)
        for radius, color in ((13, "#0E141D"), (12, "#63F6D2"), (10, "#0E141D")):
            draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), outline=color)
        self.photo = ImageTk.PhotoImage(view, master=self.display)
        self.display.configure(image=self.photo)
        self.update_caption()


class ImageZoom:
    def __init__(self, parent, image, filename, defect_box=None, point=None, factor=2):
        self.initial_factor = factor
        self.image = image
        self.defect_box = defect_box
        self.window = tk.Toplevel(parent)
        self.window.title(f"Görüntüyü büyüt · {filename}")
        self.window.geometry(f"{min(1120, parent.winfo_screenwidth() - 70)}x"
                             f"{min(820, parent.winfo_screenheight() - 100)}")
        self.window.minsize(520, 340)
        self.window.transient(parent)
        bar = ttk.Frame(self.window, padding=(12, 8))
        bar.pack(fill="x")
        for label, callback in (
            ("−", lambda: self.zoom(1 / 1.25)),
            ("+", lambda: self.zoom(1.25)),
            ("Sığdır", self.fit),
            ("%100", lambda: self.zoom(1 / self.scale)),
        ):
            ttk.Button(bar, text=label, command=callback).pack(side="left", padx=(0, 6))
        if self.defect_box:
            ttk.Button(bar, text="Gerçek kusura git", command=self.focus_defect).pack(side="left", padx=(6, 0))
        self.level = ttk.Label(bar, text="")
        self.level.pack(side="right")
        self.canvas = tk.Canvas(self.window, background="#0E141D", highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        self.display = self.canvas.create_image(0, 0, anchor="nw")
        self.marker = self.canvas.create_rectangle(0, 0, 0, 0, outline="#FFC46C", width=2, state="hidden")
        ttk.Label(self.window, text="Tekerlekle büyüt veya küçült · Görüntüyü sürükle · Esc ile kapat",
                  style="Muted.TLabel", padding=(12, 8)).pack(fill="x")
        self.scale = 1.0
        self.left = self.top = 0.0
        self.auto_fit = True
        self.show_defect = False
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<ButtonPress-1>", self.pan_start)
        self.canvas.bind("<B1-Motion>", self.pan_move)
        self.canvas.bind("<Double-Button-1>", lambda event: self.zoom(1.5, event.x, event.y))
        self.window.bind("<Escape>", lambda _: self.window.destroy())
        self.window.bind("<plus>", lambda _: self.zoom(1.25))
        self.window.bind("<minus>", lambda _: self.zoom(1 / 1.25))
        self.initial_point = point
        self.window.after_idle(self.fit_initial)

    def fit_initial(self):
        if self.auto_fit:
            self.fit()

    def size(self):
        return self.canvas.winfo_width(), self.canvas.winfo_height()

    def fit(self):
        width, height = self.size()
        if min(width, height) <= 2:
            return
        self.auto_fit = True
        self.show_defect = False
        self.scale = min((width - 2) / self.image.width, (height - 2) / self.image.height)
        self.left = (width - self.image.width * self.scale) / 2
        self.top = (height - self.image.height * self.scale) / 2
        if self.initial_point is not None:
            u, v = self.initial_point
            self.initial_point = None
            self.scale = min(12, self.scale * self.initial_factor)
            self.left = width / 2 - u * self.image.width * self.scale
            self.top = height / 2 - v * self.image.height * self.scale
            self.auto_fit = False
        self.draw()

    def resize(self, _):
        if self.auto_fit:
            self.fit()
        else:
            self.draw()

    def zoom(self, factor, x=None, y=None):
        width, height = self.size()
        x = width / 2 if x is None else x
        y = height / 2 if y is None else y
        minimum = min(width / self.image.width, height / self.image.height, 1) / 2
        new_scale = min(12, max(minimum, self.scale * factor))
        multiplier = new_scale / self.scale
        self.left = x - (x - self.left) * multiplier
        self.top = y - (y - self.top) * multiplier
        self.scale = new_scale
        self.auto_fit = False
        self.draw()

    def wheel(self, event):
        self.zoom(1.25 ** (event.delta / 120), event.x, event.y)
        return "break"

    def pan_start(self, event):
        self.last_pointer = (event.x, event.y)

    def pan_move(self, event):
        previous_x, previous_y = self.last_pointer
        self.left += event.x - previous_x
        self.top += event.y - previous_y
        self.last_pointer = (event.x, event.y)
        self.auto_fit = False
        self.draw()

    def focus_defect(self):
        left, top, right, bottom = self.defect_box
        width, height = self.size()
        self.scale = min(width / (right - left), height / (bottom - top), 12) * 0.62
        self.left = width / 2 - (left + right) / 2 * self.scale
        self.top = height / 2 - (top + bottom) / 2 * self.scale
        self.auto_fit = False
        self.show_defect = True
        self.draw()

    def draw(self):
        width, height = self.size()
        if min(width, height) <= 2:
            return
        ratio = 1 / self.scale
        # Render just the visible viewport, even at high zoom on a large photograph.
        shown = self.image.transform((width, height), Image.Transform.AFFINE,
                                     (ratio, 0, -self.left * ratio, 0, ratio, -self.top * ratio),
                                     resample=Image.Resampling.BICUBIC, fillcolor="#0E141D")
        self.photo = ImageTk.PhotoImage(shown, master=self.canvas)
        self.canvas.itemconfigure(self.display, image=self.photo)
        self.canvas.itemconfigure(self.marker, state="normal" if self.show_defect else "hidden")
        if self.show_defect:
            left, top, right, bottom = self.defect_box
            self.canvas.coords(self.marker, self.left + left * self.scale, self.top + top * self.scale,
                               self.left + right * self.scale, self.top + bottom * self.scale)
        self.level.configure(text=f"%{100 * self.scale:.0f}  ·  {self.image.width} × {self.image.height} px")

