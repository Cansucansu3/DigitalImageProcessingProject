"""Manually annotate genuine differences in the original Image A coordinates."""
import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.annotation_data import Annotation, dataset, load, next_region_id, save, source_point


class Annotator:
    def __init__(self, root, cases):
        self.root, self.cases = root, cases
        self.index = 0
        self.tool = tk.StringVar(value="box")
        self.layer = tk.StringVar(value="difference")
        self.region = tk.StringVar(value="difference-01")
        self.reuse_box_id = tk.BooleanVar(value=False)
        self.radius = tk.IntVar(value=5)
        self.overlay = tk.BooleanVar(value=True)
        self.message = tk.StringVar()
        self.dirty = False
        self.photos = []
        root.title("Manual Spot-the-Difference Annotation")
        root.geometry("1320x800")
        root.minsize(850, 560)
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        for label, command in (("Previous", lambda: self.navigate(-1)),
                               ("Next", lambda: self.navigate(1)), ("Save draft", self.save_draft),
                               ("Mark complete", self.complete), ("Undo", self.undo),
                               ("Redo", self.redo), ("Clear", self.clear)):
            ttk.Button(top, text=label, command=command).pack(side="left", padx=3)
        ttk.Label(top, textvariable=self.message).pack(side="left", padx=12)
        tools = ttk.Frame(root, padding=(8, 0, 8, 8))
        tools.pack(fill="x")
        for label, value in (("Box", "box"), ("Polygon", "polygon"), ("Brush", "brush"), ("Eraser", "eraser")):
            ttk.Radiobutton(tools, text=label, value=value, variable=self.tool,
                            command=self.cancel_pending).pack(side="left")
        ttk.Button(tools, text="Finish polygon", command=self.finish_polygon).pack(side="left", padx=4)
        ttk.Label(tools, text="Radius (px)").pack(side="left", padx=(6, 0))
        ttk.Spinbox(tools, from_=1, to=100, textvariable=self.radius, width=4).pack(side="left")
        ttk.Combobox(tools, values=("difference", "ignore"), textvariable=self.layer,
                     width=11, state="readonly").pack(side="left", padx=6)
        ttk.Label(tools, text="Region ID").pack(side="left")
        ttk.Entry(tools, textvariable=self.region, width=14).pack(side="left", padx=3)
        ttk.Checkbutton(tools, text="Group boxes", variable=self.reuse_box_id).pack(side="left", padx=4)
        ttk.Checkbutton(tools, text="Show overlay", variable=self.overlay,
                        command=self.render).pack(side="left", padx=6)
        ttk.Button(tools, text="Fit", command=self.fit).pack(side="left")
        ttk.Button(tools, text="+", width=3, command=lambda: self.zoom(1.25)).pack(side="left")
        ttk.Button(tools, text="-", width=3, command=lambda: self.zoom(0.8)).pack(side="left")
        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        self.canvases = []
        for label in ("Image A · draw on this reference", "Image B · visual reference"):
            frame = ttk.Frame(body, padding=4)
            frame.pack(side="left", fill="both", expand=True)
            ttk.Label(frame, text=label).pack()
            canvas = tk.Canvas(frame, bg="#20242a", highlightthickness=0, width=1, height=1)
            canvas.pack(fill="both", expand=True)
            for button in (2, 3):
                canvas.bind(f"<ButtonPress-{button}>", self.pan_start)
                canvas.bind(f"<B{button}-Motion>", self.pan)
            canvas.bind("<MouseWheel>", lambda event: self.zoom(1.25 if event.delta > 0 else 0.8))
            canvas.bind("<Configure>", lambda _: self.defer_render())
            self.canvases.append(canvas)
        a = self.canvases[0]
        a.bind("<Button-1>", self.start_mark)
        a.bind("<B1-Motion>", self.move_mark)
        a.bind("<ButtonRelease-1>", self.end_mark)
        ttk.Label(root, padding=7, wraplength=1150, text=(
            "Draw on A only. Box: click and drag. Polygon: click vertices, then Enter. "
            "Boxes get new IDs by default. Check Group boxes to reuse the entered ID. "
            "Brush and eraser use the entered ID. "
            "Mouse wheel zooms. Right or middle drag pans both views. Gray borders are outside valid overlap."
        )).pack(fill="x")
        root.bind("<Return>", lambda _: self.finish_polygon())
        root.bind("<Escape>", lambda _: self.cancel_pending())
        root.bind("<Control-s>", lambda _: self.save_draft())
        root.bind("<Control-z>", lambda _: self.undo())
        root.bind("<Control-y>", lambda _: self.redo())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.pending_draw = None
        self.load_pair(0)

    def load_pair(self, index):
        case = self.cases[index]
        images = case.images()
        annotation = load(case, images[0].shape[:2])
        self.index, self.case, self.images, self.annotation = index, case, images, annotation
        self.valid = case.valid_mask(annotation.shape)
        self.status = annotation.status
        self.redos, self.points, self.stroke = [], [], None
        self.dirty = False
        self.reuse_box_id.set(False)
        self.region.set(next((action["region"] for action in reversed(annotation.actions)
                              if action["layer"] == "difference"), "difference-01"))
        self.fit()
        self.update_progress()

    def update_progress(self):
        completed, total = 0, 0
        for case in self.cases:
            if case.control:
                continue
            total += 1
            try:
                current = self.annotation if case == self.case else load(case, case.images()[0].shape[:2])
                completed += current.status == "complete"
            except (OSError, ValueError, KeyError):
                continue
        state = self.annotation.status.replace("_", " ")
        self.message.set(f"{self.index + 1}/{len(self.cases)}  {self.case.name}  |  "
                         f"{state}{' *' if self.dirty else ''}  |  {completed}/{total} real pairs complete")

    def fit(self):
        self.factor, self.shift = 1.0, (0, 0)
        self.defer_render()

    def defer_render(self):
        if self.pending_draw is not None:
            self.root.after_cancel(self.pending_draw)
        self.pending_draw = self.root.after_idle(self.render)

    def zoom(self, multiplier):
        self.factor = min(12.0, max(0.25, self.factor * multiplier))
        self.render()

    def pan_start(self, event):
        self.drag_origin = (event.x, event.y, self.shift)

    def pan(self, event):
        x, y, (dx, dy) = self.drag_origin
        self.shift = (dx + event.x - x, dy + event.y - y)
        self.render()

    def render(self):
        if self.pending_draw is not None:
            self.root.after_cancel(self.pending_draw)
            self.pending_draw = None
        h, w = self.annotation.shape
        fit = min(min(c.winfo_width() / w, c.winfo_height() / h) for c in self.canvases)
        scale = max(1 / max(h, w), fit * self.factor)
        dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
        truth, ignored, _ = self.annotation.masks(include_boxes=True)
        self.photos = []
        for i, (canvas, original) in enumerate(zip(self.canvases, self.images)):
            pixels = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            pixels[~self.valid] = 85
            if i == 0 and self.overlay.get():
                for mask, color in ((truth, (255, 65, 65)), (ignored, (30, 180, 255))):
                    selected = (mask == 255) & self.valid
                    pixels[selected] = np.rint(0.45 * pixels[selected] + 0.55 * np.array(color)).astype(np.uint8)
            left = (canvas.winfo_width() - dw) // 2 + self.shift[0]
            top = (canvas.winfo_height() - dh) // 2 + self.shift[1]
            photo = ImageTk.PhotoImage(Image.fromarray(pixels).resize((dw, dh), Image.Resampling.NEAREST))
            self.photos.append(photo)
            canvas.delete("all")
            canvas.create_image(left, top, image=photo, anchor="nw")
            if i == 0:
                self.geometry = left, top, dw, dh, w, h
        self.draw_pending()

    def draw_pending(self):
        if not hasattr(self, "geometry"):
            return
        canvas = self.canvases[0]
        canvas.delete("pending")
        left, top, dw, dh, w, h = self.geometry
        points = self.stroke or self.points
        coords = [(left + (x + .5) * dw / w, top + (y + .5) * dh / h) for x, y in points]
        if self.stroke and self.tool.get() == "box":
            canvas.create_rectangle(*coords[0], *coords[-1], outline="#ffe367", width=2, tags="pending")
            return
        if len(coords) >= 2:
            canvas.create_line(*[v for point in coords for v in point], fill="#ffe367",
                               width=2, tags="pending")
        for x, y in coords if self.stroke is None else coords[-1:]:
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, outline="#ffe367", tags="pending")

    def start_mark(self, event):
        if self.case.control:
            return
        point = source_point(event.x, event.y, *self.geometry)
        if point is None or not self.valid[point[1], point[0]]:
            return
        if self.tool.get() == "polygon":
            self.points.append(point)
        else:
            self.stroke = [point]
        self.draw_pending()

    def move_mark(self, event):
        if self.stroke is not None:
            point = source_point(event.x, event.y, *self.geometry, clamp=True)
            if point != self.stroke[-1]:
                self.stroke.append(point)
            self.draw_pending()

    def end_mark(self, event):
        if self.stroke is not None:
            self.move_mark(event)
            points, self.stroke = self.stroke, None
            if self.tool.get() == "box":
                if points[0] != points[-1]:
                    self.add_action("box", [points[0], points[-1]])
                else:
                    self.draw_pending()
            else:
                self.add_action(self.tool.get(), points)

    def finish_polygon(self):
        if len(set(self.points)) >= 3:
            points, self.points = self.points, []
            self.add_action("polygon", points)

    def cancel_pending(self):
        self.points, self.stroke = [], None
        self.draw_pending()

    def add_action(self, kind, points):
        region = self.region.get().strip()
        if self.layer.get() == "difference" and kind == "box" and not self.reuse_box_id.get():
            region = next_region_id(self.annotation.actions)
        if self.layer.get() == "difference" and not region:
            messagebox.showwarning("Region ID", "Enter a name for this genuine difference.")
            return
        try:
            radius = self.radius.get()
            if not 1 <= radius <= 100:
                raise ValueError
        except (ValueError, tk.TclError):
            messagebox.showwarning("Brush radius", "Enter a radius from 1 to 100 pixels.")
            return
        self.annotation.actions.append({"kind": kind, "layer": self.layer.get(), "region": region,
                                        "radius": radius, "points": [list(p) for p in points]})
        if self.layer.get() == "difference":
            self.region.set(region)
        self.redos.clear()
        self.changed()

    def changed(self):
        self.annotation.status = "in_progress"
        self.dirty = True
        self.update_progress()
        self.render()

    def undo(self):
        if self.points:
            self.points.pop()
            self.draw_pending()
        elif self.annotation.actions:
            self.redos.append(self.annotation.actions.pop())
            self.changed()

    def redo(self):
        if self.redos:
            self.annotation.actions.append(self.redos.pop())
            self.changed()

    def clear(self):
        if not self.case.control and self.annotation.actions and messagebox.askyesno(
                "Clear annotations", "Clear all difference and ignore annotations for this pair?"):
            self.annotation.actions.clear()
            self.redos.clear()
            self.cancel_pending()
            self.changed()

    def store(self, status):
        if self.case.control:
            messagebox.showinfo("Identical control", "The identical control is verified and read-only.")
            return False
        if self.points or self.stroke:
            messagebox.showwarning("Unfinished mark", "Finish or cancel the in-progress mark before saving.")
            return False
        try:
            save(self.case, self.annotation, status)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save", str(error))
            return False
        self.dirty = False
        self.update_progress()
        return True

    def save_draft(self):
        status = "complete" if self.annotation.status == "complete" and not self.dirty else "in_progress"
        return self.store(status)

    def complete(self):
        if self.case.control:
            return self.store("complete")
        truth, ignored, _ = self.annotation.masks(include_boxes=True)
        prompt = ("Confirm that all intentional differences and uncertain areas have been reviewed?"
                  if np.any((truth != 0) & (ignored == 0) & self.valid) else
                  "This annotation has no genuine difference pixels outside ignored areas. "
                  "Mark it complete only if that is intentional. Continue?")
        if messagebox.askyesno("Mark pair complete", prompt):
            self.store("complete")

    def may_leave(self):
        if not self.dirty and not self.points and not self.stroke:
            return True
        response = messagebox.askyesnocancel("Unsaved work", "Save this pair as a draft before leaving?")
        return response is False or (response is True and self.save_draft())

    def navigate(self, delta):
        index = self.index + delta
        if 0 <= index < len(self.cases) and self.may_leave():
            try:
                self.load_pair(index)
            except (OSError, ValueError, KeyError) as error:
                messagebox.showerror("Cannot open pair", str(error))

    def close(self):
        if self.may_leave():
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "independent"), default="development")
    parser.add_argument("--verify-control", action="store_true", help="Verify and export the identical control only")
    args = parser.parse_args()
    cases = dataset(args.split)
    if not cases:
        parser.error("No image pairs are available in this split")
    for case in cases:
        if case.control:
            a, _ = case.images()
            annotation = load(case, a.shape[:2])
            if annotation.status != "verified_control":
                save(case, Annotation(a.shape[:2]), "verified_control")
    if args.verify_control:
        if not any(case.control for case in cases):
            parser.error("This split does not have an identical-image control")
        return
    root = tk.Tk()
    Annotator(root, cases)
    root.mainloop()


if __name__ == "__main__":
    main()
