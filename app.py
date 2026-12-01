"""Tkinter interface for manual seal annotation review.

Install once:
    python -m pip install pandas numpy matplotlib Pillow scikit-learn

Start the local app:
    python app.py
"""

from ast import literal_eval
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from json import dumps
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

import viewpoint_annotation_correction as backend


BACKGROUND = "#171d25"
FIELD = "#10161e"
BUTTON = "#2c3949"
BORDER = "#465569"
TEXT = "#eef3fa"
MUTED = "#b1bfce"
ACCENT = "#7cdac8"
SELECTION = "#305f69"


def apply_night_theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(background=BACKGROUND)
    style.configure(".", background=BACKGROUND, foreground=TEXT, fieldbackground=FIELD,
                    bordercolor=BORDER, darkcolor=BACKGROUND, lightcolor=BACKGROUND,
                    focuscolor=ACCENT, troughcolor=FIELD, arrowcolor=TEXT,
                    selectbackground=SELECTION, selectforeground=TEXT, insertcolor=TEXT)
    style.configure("TButton", background=BUTTON, padding=(7, 4))
    style.map("TButton", background=[("disabled", BACKGROUND), ("pressed", SELECTION),
                                     ("active", BORDER)], foreground=[("disabled", MUTED)])
    for widget in ("TEntry", "TCombobox"):
        style.map(widget, fieldbackground=[("readonly", FIELD), ("focus", FIELD)],
                  foreground=[("readonly", TEXT)], bordercolor=[("focus", ACCENT)])
    style.map("TCombobox", background=[("active", BORDER), ("readonly", BUTTON)],
              arrowcolor=[("readonly", TEXT)])
    style.map("TRadiobutton", background=[("active", BACKGROUND)],
              indicatorbackground=[("selected", ACCENT), ("!selected", FIELD)])
    style.configure("Horizontal.TProgressbar", background=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT)
    style.configure("Horizontal.TScale", background=MUTED)
    style.configure("Review.TLabelframe.Label", font=("Segoe UI", 14, "bold"))
    style.configure("Review.TLabel", font=("Segoe UI", 12))
    style.configure("Strong.Review.TLabel", font=("Segoe UI", 12, "bold"))
    style.configure("Review.TButton", font=("Segoe UI", 12), padding=(10, 7))
    style.configure("Review.TCombobox", padding=(6, 5), arrowsize=18)
    style.configure("Review.Horizontal.TScale", sliderlength=32, sliderthickness=20)
    root.option_add("*annotation_picker*Listbox.font", "{Segoe UI} 12")
    for option, color in (("background", FIELD), ("foreground", TEXT),
                          ("selectBackground", SELECTION), ("selectForeground", TEXT)):
        root.option_add(f"*TCombobox*Listbox.{option}", color)


def value_or_default(row, column, default=None):
    value = row.get(column, default)
    return default if pd.isna(value) else value


@rc_context({"axes.facecolor": FIELD, "axes.edgecolor": BORDER, "axes.labelcolor": MUTED,
             "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
             "grid.color": MUTED, "legend.facecolor": BACKGROUND, "legend.edgecolor": BORDER})
def plot_review(figure, data, source, annotation_uuid):
    row = data.loc[annotation_uuid]
    image = None
    warning = ""
    try:
        image = backend.read_image(source, value_or_default(row, "path"))
    except FileNotFoundError:
        warning = "The image for this annotation is missing from the dataset."
    except backend.DATA_ERRORS + (Image.DecompressionBombError,) as error:
        warning = f"Could not open the image. {error}"

    if image is not None and value_or_default(row, "bbox") is not None:
        try:
            x, y, width, height = (float(value) for value in literal_eval(str(row["bbox"])))
            ImageDraw.Draw(image).rectangle([x, y, x + width, y + height], outline="yellow", width=4)
        except (ValueError, TypeError, SyntaxError, OverflowError):
            warning = "The bounding box for this annotation could not be drawn."

    figure.clear()
    points = data.dropna(subset=backend.COORDINATES) if all(column in data for column in backend.COORDINATES) else None
    has_embedding = points is not None and not points.empty
    if not has_embedding and image is None:
        return warning
    panels = figure.subplots(1, 2 if has_embedding and image is not None else 1, squeeze=False)[0]
    if has_embedding:
        ax = panels[0]
        x_col, y_col = backend.COORDINATES
        if "viewpoint" in points:
            viewpoints = points["viewpoint"].fillna("missing").astype(str)
            for label, group in points.groupby(viewpoints):
                ax.scatter(group[x_col], group[y_col], s=8, alpha=0.7, label=f"{label} ({len(group)})")
            ax.legend(markerscale=2, fontsize=8, loc="best")
        else:
            ax.scatter(points[x_col], points[y_col], s=8, alpha=0.7, color=ACCENT)
        if row[backend.COORDINATES].notna().all():
            ax.scatter([row[x_col]], [row[y_col]], s=180, marker="*", c="yellow",
                       edgecolors="black", linewidths=1.2, zorder=10)
        ax.set(xlabel="Embedding dimension 0", ylabel="Embedding dimension 1", title="Embedding scatter")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.25)

    if image is not None:
        ax = panels[-1]
        ax.imshow(image)
        ax.set_title(str(value_or_default(row, "viewpoint", "unknown")))
        ax.axis("off")
    return warning


class ReviewApp:
    def __init__(self, root, storage):
        self.root = root
        apply_night_theme(root)
        self.storage = storage
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.uuids = []
        self.corrected = pd.DataFrame(columns=backend.CORRECTION_COLUMNS)
        root.title("Seal Review")
        root.geometry("1320x820")
        root.minsize(1000, 620)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        self.build_sidebar()
        self.build_review()
        root.bind("<Left>", lambda event: self.navigate_with_key(event, -1))
        root.bind("<Right>", lambda event: self.navigate_with_key(event, 1))
        self.refresh_datasets()

    def build_sidebar(self):
        sidebar = ttk.Frame(self.root, padding=12)
        sidebar.grid(row=0, column=0, sticky="ns")
        sidebar.columnconfigure(0, weight=1)
        ttk.Label(sidebar, text="Datasets", font=("TkDefaultFont", 14, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 10)
        )
        add = ttk.LabelFrame(sidebar, text="Add a dataset", padding=8)
        add.grid(row=1, column=0, sticky="ew")
        add.columnconfigure(0, weight=1)
        self.mode = tk.StringVar(value="classify")
        ttk.Label(add, text="Import method").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(add, text="Upload files and classify", value="classify",
                        variable=self.mode, command=self.show_import_form).grid(row=1, column=0, sticky="w")
        ttk.Radiobutton(add, text="Open a dataset ZIP", value="zip",
                        variable=self.mode, command=self.show_import_form).grid(row=2, column=0, sticky="w")
        self.classify_form = ttk.Frame(add)
        self.name = tk.StringVar()
        ttk.Label(self.classify_form, text="Dataset name (optional)").pack(anchor="w", pady=(6, 0))
        ttk.Entry(self.classify_form, textvariable=self.name).pack(fill="x")
        self.csv_path = self.add_file_picker(self.classify_form, "Annotations CSV", "*.csv")
        self.npz_path = self.add_file_picker(self.classify_form, "Embeddings NPZ", "*.npz")
        self.image_root = self.add_file_picker(self.classify_form, "Image folder")
        self.classify_button = ttk.Button(self.classify_form, text="Classify dataset", command=self.classify)
        self.classify_button.pack(fill="x", pady=(10, 0))
        self.zip_form = ttk.Frame(add)
        self.zip_path = self.add_file_picker(self.zip_form, "Dataset ZIP", "*.zip")
        self.zip_button = ttk.Button(self.zip_form, text="Save dataset", command=self.import_zip)
        self.zip_button.pack(fill="x", pady=(10, 0))
        self.show_import_form()

        ttk.Label(sidebar, text="Review dataset").grid(row=2, column=0, sticky="w", pady=(14, 2))
        self.dataset_picker = ttk.Combobox(sidebar, state="readonly", width=27)
        self.dataset_picker.grid(row=3, column=0, sticky="ew")
        self.dataset_picker.bind("<<ComboboxSelected>>", self.select_dataset)
        self.import_status = tk.StringVar()
        ttk.Label(sidebar, textvariable=self.import_status, wraplength=230, justify="left").grid(
            row=4, column=0, sticky="nw", pady=(8, 0)
        )

    def add_file_picker(self, parent, label, pattern=None):
        value = tk.StringVar()
        ttk.Label(parent, text=label).pack(anchor="w", pady=(7, 0))
        field = ttk.Frame(parent)
        field.pack(fill="x")
        entry = ttk.Entry(field, textvariable=value, width=17, state="readonly")
        entry.pack(side="left", fill="x", expand=True)

        def browse():
            if pattern:
                selected = filedialog.askopenfilename(parent=self.root, title=label, filetypes=[(label, pattern)])
            else:
                selected = filedialog.askdirectory(parent=self.root, title=label, mustexist=True)
            if selected:
                value.set(selected)
                entry.xview_moveto(1)

        ttk.Button(field, text="Browse", width=7, command=browse).pack(side="right", padx=(4, 0))
        return value

    def show_import_form(self):
        self.classify_form.grid_remove()
        self.zip_form.grid_remove()
        form = self.classify_form if self.mode.get() == "classify" else self.zip_form
        form.grid(row=3, column=0, sticky="ew", pady=(4, 0))

    def classify(self):
        paths = (self.csv_path.get(), self.npz_path.get(), self.image_root.get())
        if not all(paths):
            self.import_status.set("Choose the annotations CSV, embeddings NPZ, and image folder.")
            return
        self.start_import("Checking files and classifying annotations...", backend.save_classified_dataset,
                          self.name.get(), *(Path(value) for value in paths))

    def import_zip(self):
        if not self.zip_path.get():
            self.import_status.set("Choose a dataset ZIP.")
            return
        self.start_import("Saving and checking the dataset ZIP...", backend.save_dataset, Path(self.zip_path.get()))

    def start_import(self, message, operation, *args):
        self.classify_button.state(["disabled"])
        self.zip_button.state(["disabled"])
        self.import_status.set(message)
        job = self.executor.submit(operation, self.storage, *args)
        self.root.after(100, self.finish_import, job)

    def finish_import(self, job):
        if not job.done():
            self.root.after(100, self.finish_import, job)
            return
        self.classify_button.state(["!disabled"])
        self.zip_button.state(["!disabled"])
        try:
            result = job.result()
        except backend.DATA_ERRORS as error:
            self.import_status.set("Import failed.")
            messagebox.showerror("Could not import dataset", str(error), parent=self.root)
            return
        if isinstance(result, tuple):
            dataset, scored, flagged = result
            message = f"Scored {scored:,} annotations and flagged {flagged:,} for review."
        else:
            dataset = result
            message = "Dataset saved."
        self.refresh_datasets(dataset)
        if not self.import_status.get().startswith("Some saved datasets"):
            self.import_status.set(message)

    def refresh_datasets(self, selected=None):
        unavailable = []
        options = backend.saved_datasets(self.storage, on_error=unavailable.append)
        if (backend.APP_DIR / "anomalies.csv").is_file():
            options.append((backend.APP_DIR, "Bundled seal anomalies"))
        counts = Counter(name for _, name in options)
        self.datasets = [path for path, _ in options]
        titles = [f"{name} ({path.name.removeprefix('local-')[:8]})" if counts[name] > 1 else name
                  for path, name in options]
        self.dataset_picker.configure(values=titles)
        self.import_status.set("Some saved datasets are unavailable. Check access to the datasets folder."
                               if unavailable else "")
        if self.datasets:
            index = self.datasets.index(selected) if selected in self.datasets else 0
            self.dataset_picker.current(index)
            self.select_dataset()
        else:
            self.dataset_picker.set("")
            self.show_empty("Add a dataset to begin manual review.")

    def build_review(self):
        review = ttk.Frame(self.root, padding=(12, 12, 12, 8))
        review.grid(row=0, column=1, sticky="nsew")
        review.columnconfigure(0, weight=1)
        review.rowconfigure(4, weight=1)
        ttk.Label(review, text="Anomaly Review & Annotation", font=("TkDefaultFont", 17, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        self.progress_text = tk.StringVar()
        ttk.Label(review, textvariable=self.progress_text).grid(row=1, column=0, columnspan=2, sticky="w", pady=(12, 2))
        self.progress = ttk.Progressbar(review, maximum=100)
        self.progress.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 12))

        self.viewing = tk.StringVar()
        ttk.Label(review, textvariable=self.viewing).grid(row=3, column=0, sticky="w")

        self.figure = Figure(figsize=(5, 4), layout="constrained", facecolor=BACKGROUND)
        self.canvas = FigureCanvasTkAgg(self.figure, master=review)
        self.canvas.get_tk_widget().configure(background=BACKGROUND, highlightthickness=0)
        self.canvas.get_tk_widget().grid(row=4, column=0, sticky="nsew", padx=(0, 12), pady=8)
        self.image_message = tk.StringVar()
        ttk.Label(review, textvariable=self.image_message, wraplength=500).grid(
            row=5, column=0, sticky="w", pady=(0, 4)
        )
        details = ttk.LabelFrame(review, text="Annotation details", padding=8)
        details.grid(row=6, column=0, sticky="ew", padx=(0, 12))
        self.details = tk.StringVar()
        ttk.Label(details, textvariable=self.details, wraplength=560, justify="left").pack(anchor="w")

        self.controls = ttk.LabelFrame(review, text="Controls", padding=(10, 6), style="Review.TLabelframe")
        self.controls.grid(row=3, column=1, rowspan=4, sticky="nsew")
        viewport = tk.Canvas(self.controls, background=BACKGROUND, highlightthickness=0, width=1, height=1)
        scrollbar = ttk.Scrollbar(self.controls, orient="vertical", command=viewport.yview)
        scrollbar.pack(side="right", fill="y")
        viewport.pack(fill="both", expand=True)
        viewport.configure(yscrollcommand=scrollbar.set)
        content = ttk.Frame(viewport, padding=(2, 2, 6, 4))
        window = viewport.create_window(0, 0, anchor="nw", window=content)
        content.bind("<Configure>", lambda event: viewport.configure(scrollregion=viewport.bbox("all")))
        viewport.bind("<Configure>", lambda event: viewport.itemconfigure(window, width=event.width))
        navigation = ttk.Frame(content)
        navigation.pack(fill="x", pady=(0, 16))
        navigation.columnconfigure((0, 1), weight=1, uniform="navigation")
        self.previous_button = ttk.Button(navigation, style="Review.TButton", text="Prev", command=lambda: self.navigate(-1))
        self.next_button = ttk.Button(navigation, style="Review.TButton", text="Next", command=lambda: self.navigate(1))
        self.previous_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.next_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        ttk.Label(content, style="Review.TLabel", text="Select annotation by UUID").pack(anchor="w")
        self.uuid_picker = ttk.Combobox(content, name="annotation_picker", style="Review.TCombobox",
                                        state="readonly", font=("Segoe UI", 12), width=39)
        viewport.configure(width=self.uuid_picker.winfo_reqwidth() + 8)
        self.uuid_picker.pack(fill="x", pady=(6, 0))
        self.uuid_picker.bind("<<ComboboxSelected>>", self.select_annotation)
        summary = ttk.Frame(content)
        summary.pack(fill="x", pady=(14, 4))
        self.original_line = ttk.Label(summary, style="Strong.Review.TLabel", wraplength=300)
        self.predicted_line = ttk.Label(summary, style="Strong.Review.TLabel", wraplength=300)
        self.corrected_line = ttk.Label(summary, style="Review.TLabel", wraplength=300)
        for row, line in enumerate((self.original_line, self.predicted_line, self.corrected_line)):
            line.grid(row=row, column=0, sticky="w", pady=4)
        ttk.Separator(content).pack(fill="x", pady=(8, 14))
        ttk.Label(content, style="Review.TLabel", text="Select the correct label").pack(anchor="w")
        self.label_buttons = ttk.Frame(content)
        self.label_buttons.pack(fill="x", pady=(8, 12))
        for column in (0, 1):
            self.label_buttons.columnconfigure(column, weight=1)

        ttk.Separator(content).pack(fill="x", pady=(8, 14))
        ttk.Label(content, style="Review.TLabel", text="Continuous viewpoint (soft label)").pack(anchor="w")
        ttk.Label(content, style="Review.TLabel", text="Left/Right ratio").pack(anchor="w", pady=(8, 4))
        self.ratio = tk.DoubleVar(value=0.5)
        self.ratio_text = tk.StringVar(value="0.50")
        ttk.Scale(content, style="Review.Horizontal.TScale", from_=0, to=1, variable=self.ratio,
                  command=lambda value: self.ratio_text.set(f"{self.round_ratio(float(value)):.2f}")).pack(fill="x")
        ttk.Label(content, style="Review.TLabel", textvariable=self.ratio_text).pack(anchor="w", pady=(4, 0))
        ttk.Button(content, style="Review.TButton", text="Save soft label", command=self.save_soft_label).pack(fill="x", pady=(8, 12))
        ttk.Separator(content).pack(fill="x", pady=(8, 14))
        ttk.Button(content, style="Review.TButton", text="Export corrected CSV", command=self.export_corrections).pack(fill="x")

    def select_dataset(self, _event=None):
        index = self.dataset_picker.current()
        if index < 0:
            return
        dataset = self.datasets[index]
        try:
            source = dataset if dataset == backend.APP_DIR else backend.registered_source(dataset)
            data, queue, labels, kind = backend.read_review_data(source)
            corrected = backend.load_corrected(dataset / backend.CORRECTED_CSV)
        except backend.DATA_ERRORS as error:
            self.show_empty(f"Could not load this dataset. {error}")
            return

        self.dataset, self.source, self.data, self.queue = dataset, source, data, queue
        self.corrected, self.kind = corrected, kind
        if queue.empty:
            self.show_empty(f"There are no {kind} to review in this dataset.")
            return

        self.uuids = queue.index.tolist()
        self.controls.grid()
        self.previous_button.state(["!disabled"])
        self.next_button.state(["!disabled"])
        for button in self.label_buttons.winfo_children():
            button.destroy()
        for index, label in enumerate(labels):
            ttk.Button(self.label_buttons, style="Review.TButton", text=label, command=lambda value=label: self.save_label(value)).grid(
                row=index // 2, column=index % 2, sticky="ew", padx=2, pady=4
            )

        corrected_uuids = set(corrected[backend.UUID])
        first = next((uuid for uuid in self.uuids if uuid not in corrected_uuids), self.uuids[0])
        self.show_annotation(first)

    def show_empty(self, message):
        self.uuids = []
        self.controls.grid_remove()
        self.previous_button.state(["disabled"])
        self.next_button.state(["disabled"])
        self.progress.configure(value=0)
        self.progress_text.set("")
        self.viewing.set("")
        self.details.set("")
        self.image_message.set(message)
        self.figure.clear()
        self.canvas.draw_idle()

    def show_annotation(self, uuid):
        self.selected = uuid
        row = self.data.loc[uuid]
        anomaly = self.queue.loc[uuid]
        self.original = value_or_default(anomaly, "viewpoint", value_or_default(row, "viewpoint", "unknown"))
        self.predicted = value_or_default(anomaly, "pred_viewpoint")
        corrected_uuids = set(self.corrected[backend.UUID])
        reviewed = len(corrected_uuids.intersection(self.uuids))
        self.progress.configure(value=100 * reviewed / len(self.uuids))
        self.progress_text.set(f"Reviewed {reviewed} / {len(self.uuids)} {self.kind}")
        self.uuid_picker.configure(values=[f"{'✓' if item in corrected_uuids else '○'} {item}" for item in self.uuids])
        self.uuid_picker.current(self.uuids.index(uuid))
        self.viewing.set(f"Viewing: {uuid}")

        self.original_line.configure(text=f"Original label: {self.original}")
        if self.predicted is None:
            self.predicted_line.grid_remove()
        else:
            self.predicted_line.configure(text=f"KNN predicted: {self.predicted}")
            self.predicted_line.grid()
        previous = self.corrected.loc[self.corrected[backend.UUID] == uuid]
        if previous.empty:
            self.corrected_line.grid_remove()
        else:
            self.corrected_line.configure(text=f"Already corrected: {previous.iloc[0]['corrected_viewpoint']}")
            self.corrected_line.grid()

        details = [f"Identity: {value_or_default(row, 'identity', 'N/A')}",
                   f"Viewpoint: {value_or_default(row, 'viewpoint', 'N/A')}"]
        score = pd.to_numeric(anomaly.get("suspicion_score"), errors="coerce")
        if pd.notna(score):
            details.append(f"Suspicion score: {score:.3f}")
        details.extend([f"Image path: {value_or_default(row, 'path', 'N/A')}",
                        f"BBox: {value_or_default(row, 'bbox', 'N/A')}"])
        details.extend(f"{column}: {coordinate:.6f}" for column in backend.COORDINATES
                       if (coordinate := value_or_default(row, column)) is not None)
        self.details.set("\n".join(details))
        self.image_message.set(plot_review(self.figure, self.data, self.source, uuid))
        self.canvas.draw_idle()

    def select_annotation(self, _event):
        index = self.uuid_picker.current()
        if index >= 0:
            self.show_annotation(self.uuids[index])

    def navigate(self, step):
        if self.uuids:
            index = (self.uuids.index(self.selected) + step) % len(self.uuids)
            self.show_annotation(self.uuids[index])

    def navigate_with_key(self, event, step):
        if not isinstance(event.widget, (ttk.Entry, ttk.Combobox, ttk.Scale)):
            self.navigate(step)

    @staticmethod
    def round_ratio(ratio):
        return round(round(ratio / 0.05) * 0.05, 2)

    def save_soft_label(self):
        right = self.round_ratio(self.ratio.get())
        self.save_label("continuous", dumps({"left": round(1 - right, 2), "right": right}))

    def save_label(self, label, soft=""):
        path = self.dataset / backend.CORRECTED_CSV
        try:
            corrected_uuids = backend.save_correction(path, self.selected, self.original, self.predicted, label, soft)
            self.corrected = backend.load_corrected(path)
        except backend.DATA_ERRORS as error:
            messagebox.showerror("Could not save correction", str(error), parent=self.root)
            return
        self.show_annotation(backend.get_next_unreviewed(self.uuids, corrected_uuids, self.selected))

    def export_corrections(self):
        target = filedialog.asksaveasfilename(parent=self.root, title="Export corrected CSV",
                                              initialfile=backend.CORRECTED_CSV, defaultextension=".csv",
                                              filetypes=[("CSV file", "*.csv")])
        if target:
            try:
                self.corrected.to_csv(target, index=False)
            except OSError as error:
                messagebox.showerror("Could not export corrections", str(error), parent=self.root)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise SystemExit(f"Could not start Tkinter. Check that python -m tkinter opens a window.\n{error}") from None
    ReviewApp(root, backend.dataset_storage())
    root.mainloop()


if __name__ == "__main__":
    main()
