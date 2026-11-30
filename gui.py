"""
Eye of Knowledge - desktop GUI (tkinter) for the Student Performance project.

Tabs:  Data | Analysis | Charts | Predict | Summary
Run:   python gui.py     (or python run.py to see the intro first)
"""
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import analysis

# ---------------- colors (same palette as the plots and the intro) ----------------
BG = "#14111a"
PANEL = "#1f1a29"
PANEL2 = "#2a2336"
FG = "#f1eef6"
MUTED = "#9d95ad"
ACCENT = "#d6336c"
ACCENT_HI = "#ef4f8a"
GOOD = "#3ddc97"
WARN = "#ffb347"

# ---------------- prediction form description ----------------
# key, label, min, max, default
INT_FIELDS = [
    ("G1", "G1 · period 1", 0, 20, 10),
    ("G2", "G2 · period 2", 0, 20, 10),
    ("studytime", "Study time (1–4)", 1, 4, 2),
    ("failures", "Past failures (0–3)", 0, 3, 0),
    ("absences", "Absences", 0, 93, 4),
    ("age", "Age (15–22)", 15, 22, 17),
    ("health", "Health (1–5)", 1, 5, 3),
    ("traveltime", "Commute (1–4)", 1, 4, 1),
    ("famrel", "Family relations", 1, 5, 4),
    ("freetime", "Free time", 1, 5, 3),
    ("goout", "Going out", 1, 5, 3),
    ("Dalc", "Alcohol · weekdays", 1, 5, 1),
    ("Walc", "Alcohol · weekends", 1, 5, 2),
    ("Medu", "Mother's education (0–4)", 0, 4, 3),
    ("Fedu", "Father's education (0–4)", 0, 4, 3),
]
# key, label, options, default
CHOICE_FIELDS = [
    ("sex", "Sex", ["F", "M"], "F"),
    ("address", "Home area (U/R)", ["U", "R"], "U"),
    ("internet", "Internet", ["yes", "no"], "yes"),
    ("higher", "Higher education", ["yes", "no"], "yes"),
    ("schoolsup", "School support", ["yes", "no"], "no"),
    ("paid", "Extra classes", ["yes", "no"], "no"),
    ("romantic", "Relationship", ["yes", "no"], "no"),
]


class App(tk.Tk):
    def __init__(self, start_hidden=False):
        super().__init__()
        if start_hidden:
            self.withdraw()   # stay invisible until the intro is over
        self.title("Eye of Knowledge")
        self.configure(bg=BG)
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1120, screen_w - 60), min(740, screen_h - 90)
        self.minsize(900, 620)
        x = max(0, (screen_w - w) // 2)
        y = max(0, (screen_h - h) // 2)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.fullscreen = False

        self.queue = queue.Queue()
        self.df = None
        self.result = None
        self.bundle = analysis.load_bundle()
        self.canvas_widget = None

        self._setup_style()
        self._build_header()
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        self._build_data_tab()
        self._build_analysis_tab()
        self._build_charts_tab()
        self._build_predict_tab()
        self._build_conclusions_tab()
        self._build_footer()

        self.bind("<F11>", lambda e: self.toggle_fullscreen())
        self.bind("<Escape>", lambda e: self.set_fullscreen(False))
        self.set_fullscreen(True)  # launch the main application in full screen; F11 toggles it

        self.after(100, self._poll)
        # Do not load the dataset on startup. The user must choose when to load it.
        if self.bundle is not None:
            self.status_var.set("No dataset loaded · click Load dataset when you are ready. Saved model available.")
        elif analysis.MODEL_PATH.exists():
            self.status_var.set("No dataset loaded · click Load dataset when ready. Saved model needs rebuilding.")
        else:
            self.status_var.set("No dataset loaded · click Load dataset to begin.")

    # ------------------------------------------------------------------
    # Style
    # ------------------------------------------------------------------
    def _setup_style(self):
        base = font.nametofont("TkDefaultFont")
        base.configure(family="Segoe UI", size=10)
        font.nametofont("TkTextFont").configure(family="Segoe UI", size=10)
        self.option_add("*TCombobox*Listbox.background", PANEL2)
        self.option_add("*TCombobox*Listbox.foreground", FG)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, fieldbackground=PANEL2,
                    bordercolor=PANEL2, lightcolor=PANEL2, darkcolor=PANEL2, troughcolor=PANEL2)
        s.configure("TFrame", background=BG)
        s.configure("Card.TFrame", background=PANEL)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("Card.TLabel", background=PANEL, foreground=FG)
        s.configure("Muted.TLabel", background=BG, foreground=MUTED)
        s.configure("CardMuted.TLabel", background=PANEL, foreground=MUTED)
        s.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI", 18, "bold"))
        s.configure("Big.TLabel", background=PANEL, foreground=ACCENT_HI, font=("Segoe UI", 44, "bold"))
        s.configure("Section.TLabel", background=PANEL, foreground=FG, font=("Segoe UI", 12, "bold"))

        s.configure("TButton", background=PANEL2, foreground=FG, padding=(14, 8), borderwidth=0,
                    focusthickness=0, focuscolor=PANEL2)
        s.map("TButton", background=[("active", "#3a3248"), ("disabled", PANEL)],
              foreground=[("disabled", MUTED)])
        s.configure("Accent.TButton", background=ACCENT, foreground="white",
                    font=("Segoe UI", 10, "bold"))
        s.map("Accent.TButton", background=[("active", ACCENT_HI), ("disabled", "#5a2a40")],
              foreground=[("disabled", "#c9a0b3")])

        s.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 6, 0, 0))
        s.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(22, 10),
                    borderwidth=0, font=("Segoe UI", 10, "bold"))
        s.map("TNotebook.Tab", background=[("selected", ACCENT), ("active", PANEL2)],
              foreground=[("selected", "white"), ("active", FG)])

        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG,
                    rowheight=26, borderwidth=0)
        s.configure("Treeview.Heading", background=PANEL2, foreground=FG, padding=(8, 6),
                    font=("Segoe UI", 10, "bold"), borderwidth=0)
        s.map("Treeview", background=[("selected", ACCENT)], foreground=[("selected", "white")])
        s.map("Treeview.Heading", background=[("active", "#3a3248")])

        s.configure("TEntry", fieldbackground=PANEL2, foreground=FG, insertcolor=FG, padding=6)
        s.configure("TSpinbox", fieldbackground=PANEL2, foreground=FG, arrowcolor=FG,
                    background=PANEL2, insertcolor=FG, padding=4)
        s.map("TSpinbox", fieldbackground=[("disabled", PANEL)], foreground=[("disabled", MUTED)])
        s.configure("TCombobox", fieldbackground=PANEL2, foreground=FG, arrowcolor=FG,
                    background=PANEL2, padding=4)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)])
        s.configure("TCheckbutton", background=PANEL, foreground=FG)
        s.map("TCheckbutton", background=[("active", PANEL)], indicatorcolor=[("selected", ACCENT)])
        s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL2, borderwidth=0,
                    thickness=10)
        s.configure("TScrollbar", background=PANEL2, troughcolor=BG, arrowcolor=FG, borderwidth=0)

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------
    def _build_header(self):
        head = ttk.Frame(self)
        head.pack(fill="x", padx=20, pady=(16, 6))
        ttk.Label(head, text="Eye of Knowledge", style="Title.TLabel").pack(anchor="w")
        ttk.Label(head, text="Load data  →  Run analysis  →  Predict",
                  style="Muted.TLabel").pack(anchor="w")
        self.fs_btn = ttk.Button(head, command=self.toggle_fullscreen)
        self.fs_btn.place(relx=1.0, rely=0.0, anchor="ne")

    def reveal(self):
        """Show the window (called by the intro right before it fades out)."""
        self.deiconify()
        self.set_fullscreen(True)
        self.update()
        self.lift()
        self.focus_force()

    def set_fullscreen(self, on):
        self.fullscreen = bool(on)
        self.attributes("-fullscreen", self.fullscreen)
        self.fs_btn.configure(text="Exit full screen  (F11 / Esc)" if self.fullscreen
                              else "Full screen  (F11)")

    def toggle_fullscreen(self):
        self.set_fullscreen(not self.fullscreen)

    def _build_footer(self):
        foot = ttk.Frame(self)
        foot.pack(fill="x", padx=20, pady=(0, 10))
        self.status_var = tk.StringVar(value="Load the dataset to begin.")
        ttk.Label(foot, textvariable=self.status_var, style="Muted.TLabel").pack(anchor="w")
        ttk.Label(foot, style="Muted.TLabel",
                  text="Research and student support only · small Portugal dataset (~400 records). "
                       "Not for grading or selection.").pack(anchor="w")

    def _tab(self, title):
        frame = ttk.Frame(self.nb, padding=14)
        self.nb.add(frame, text=title)
        return frame

    @staticmethod
    def _scrolled_tree(parent, columns, widths=None, stretch=True):
        wrap = ttk.Frame(parent)
        tree = ttk.Treeview(wrap, columns=columns, show="headings", selectmode="browse")
        ys = ttk.Scrollbar(wrap, orient="vertical", command=tree.yview)
        xs = ttk.Scrollbar(wrap, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        for i, c in enumerate(columns):
            tree.heading(c, text=c)
            tree.column(c, width=(widths[i] if widths else 100), anchor="w", stretch=stretch)
        tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        return wrap, tree

    # ------------------------------------------------------------------
    # Tab: Data
    # ------------------------------------------------------------------
    def _build_data_tab(self):
        tab = self._tab("Data")
        tab.rowconfigure(2, weight=1)
        tab.columnconfigure(0, weight=1)

        bar = ttk.Frame(tab)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        bar.columnconfigure(1, weight=1)
        ttk.Label(bar, text="Dataset file").grid(row=0, column=0, padx=(0, 10))
        self.path_var = tk.StringVar(value="")
        ttk.Entry(bar, textvariable=self.path_var).grid(row=0, column=1, sticky="ew")
        ttk.Button(bar, text="Browse...", command=self.browse).grid(row=0, column=2, padx=8)
        self.load_btn = ttk.Button(bar, text="Load dataset", style="Accent.TButton",
                                   command=self.load_dataset)
        self.load_btn.grid(row=0, column=3)

        card = ttk.Frame(tab, style="Card.TFrame", padding=14)
        card.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        self.summary_var = tk.StringVar(
            value="No dataset loaded. Choose student-mat.csv or leave the path empty and click "
                  "Load dataset to use the included dataset.")
        ttk.Label(card, textvariable=self.summary_var, style="Card.TLabel", justify="left").pack(anchor="w")

        self.data_tree_holder = ttk.Frame(tab)
        self.data_tree_holder.grid(row=2, column=0, sticky="nsew")
        self.data_tree_holder.rowconfigure(0, weight=1)
        self.data_tree_holder.columnconfigure(0, weight=1)

    def browse(self):
        path = filedialog.askopenfilename(title="Select student-mat.csv",
                                          filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.path_var.set(path)
            self.load_dataset()

    def load_dataset(self):
        raw_path = self.path_var.get().strip()
        path = Path(raw_path) if raw_path else analysis.DEFAULT_DATA
        self.path_var.set(str(path))
        self.set_busy(True, "Loading dataset...")
        self.run_in_background(lambda: analysis.load_data(path, log=self._log_cb), self._on_loaded)

    def _on_loaded(self, df):
        self.df = df
        self.set_busy(False, f"Dataset loaded: {len(df)} students, {df.shape[1]} columns.")
        self.summary_var.set(analysis.eda_text(df))
        for child in self.data_tree_holder.winfo_children():
            child.destroy()
        wrap, tree = self._scrolled_tree(self.data_tree_holder, list(df.columns),
                                         widths=[85] * df.shape[1], stretch=False)
        wrap.grid(row=0, column=0, sticky="nsew")
        for row in df.head(200).itertuples(index=False):
            tree.insert("", "end", values=list(row))
        self.run_btn.state(["!disabled"])

    # ------------------------------------------------------------------
    # Tab: Analysis
    # ------------------------------------------------------------------
    def _build_analysis_tab(self):
        tab = self._tab("Analysis")
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=1)
        tab.rowconfigure(3, weight=1)

        bar = ttk.Frame(tab)
        bar.grid(row=0, column=0, sticky="ew")
        bar.columnconfigure(1, weight=1)
        self.run_btn = ttk.Button(bar, text="Run analysis", style="Accent.TButton",
                                  command=self.run_analysis)
        self.run_btn.grid(row=0, column=0, padx=(0, 14))
        self.run_btn.state(["disabled"])
        self.progress = ttk.Progressbar(bar, mode="indeterminate")
        self.progress.grid(row=0, column=1, sticky="ew")
        self.criterion_var = tk.StringVar(value="")
        self.criterion_lbl = ttk.Label(bar, textvariable=self.criterion_var,
                                       font=("Segoe UI", 10, "bold"))
        self.criterion_lbl.grid(row=0, column=2, padx=(14, 0))

        ttk.Label(tab, text="Model comparison", style="Muted.TLabel").grid(
            row=1, column=0, sticky="w", pady=(14, 4))
        cols = ["Scenario", "Model", "MAE", "RMSE", "R2 (test)", "R2 (CV mean)", "R2 (CV std)"]
        wrap, self.res_tree = self._scrolled_tree(tab, cols, widths=[150, 150, 80, 80, 100, 110, 100])
        wrap.grid(row=2, column=0, sticky="nsew")

        log_wrap = ttk.Frame(tab)
        log_wrap.grid(row=3, column=0, sticky="nsew", pady=(12, 0))
        log_wrap.rowconfigure(0, weight=1)
        log_wrap.columnconfigure(0, weight=1)
        self.log = tk.Text(log_wrap, height=5, bg=PANEL, fg=FG, insertbackground=FG, relief="flat",
                           font=("Consolas", 9), wrap="word", state="disabled", padx=10, pady=8)
        ys = ttk.Scrollbar(log_wrap, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=ys.set)
        self.log.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        self._append_log("Analysis log. Click 'Run analysis' after the dataset is loaded.")

    def _append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def run_analysis(self):
        if self.df is None:
            messagebox.showinfo("No data", "Load the dataset first.")
            self.nb.select(0)
            return
        df = self.df

        def job():
            res = analysis.run_analysis(df, log=self._log_cb)
            out = analysis.save_outputs(res)
            self._log_cb(f"\nPlots, tables and the model were saved to: {out}")
            return res

        self.set_busy(True, "Training models... this takes a few seconds.")
        self.run_in_background(job, self._on_analysis_done)

    def _on_analysis_done(self, res):
        self.result = res
        self.bundle = res["bundle"]
        self.set_busy(False, "Analysis finished. See Charts, Predict and Conclusions.")

        self.res_tree.delete(*self.res_tree.get_children())
        for row in res["results"].itertuples(index=False):
            vals = [row[0], row[1]] + [f"{v:.3f}" for v in row[2:]]
            self.res_tree.insert("", "end", values=vals)

        met = res["criterion_met"]
        self.criterion_var.set(f"Best R² on test: {res['r2_best']:.3f}  -  "
                               f"{'criterion R² ≥ 0.7 MET' if met else 'criterion R² ≥ 0.7 NOT met'}")
        self.criterion_lbl.configure(foreground=GOOD if met else WARN)

        self.chart_list.delete(0, "end")
        for name in res["figures"]:
            self.chart_list.insert("end", name)
        self.chart_list.selection_set(0)
        self.show_chart()

        self.concl_text.configure(state="normal")
        self.concl_text.delete("1.0", "end")
        self.concl_text.insert("1.0", res["conclusions"])
        self.concl_text.configure(state="disabled")
        self._refresh_model_info()

    # ------------------------------------------------------------------
    # Tab: Charts
    # ------------------------------------------------------------------
    def _build_charts_tab(self):
        tab = self._tab("Charts")
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)

        left = ttk.Frame(tab, style="Card.TFrame", padding=8)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        ttk.Label(left, text="Charts", style="Section.TLabel").pack(anchor="w", pady=(0, 8))
        self.chart_list = tk.Listbox(left, width=28, bg=PANEL, fg=FG, relief="flat", activestyle="none",
                                     selectbackground=ACCENT, selectforeground="white",
                                     highlightthickness=0, font=("Segoe UI", 10), exportselection=False)
        self.chart_list.pack(fill="y", expand=True)
        self.chart_list.bind("<<ListboxSelect>>", lambda e: self.show_chart())
        ttk.Button(left, text="Save chart as PNG...", command=self.save_chart).pack(fill="x", pady=(10, 0))

        self.chart_area = ttk.Frame(tab, style="Card.TFrame")
        self.chart_area.grid(row=0, column=1, sticky="nsew")
        self.chart_placeholder = ttk.Label(self.chart_area, style="CardMuted.TLabel",
                                           text="Run the analysis to see the charts.")
        self.chart_placeholder.place(relx=0.5, rely=0.5, anchor="center")

    def _current_figure(self):
        sel = self.chart_list.curselection()
        if not sel or self.result is None:
            return None
        return self.result["figures"][self.chart_list.get(sel[0])]

    def show_chart(self):
        fig = self._current_figure()
        if fig is None:
            return
        if self.canvas_widget is not None:
            self.canvas_widget.destroy()
            self.canvas_widget = None
        self.chart_placeholder.place_forget()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_area)
        self.canvas_widget = canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True, padx=6, pady=6)
        canvas.draw()

    def save_chart(self):
        fig = self._current_figure()
        if fig is None:
            messagebox.showinfo("No chart", "Run the analysis first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")])
        if path:
            fig.savefig(path, dpi=150)
            self.status_var.set(f"Chart saved to {path}")

    # ------------------------------------------------------------------
    # Tab: Predict
    # ------------------------------------------------------------------
    def _build_predict_tab(self):
        tab = self._tab("Predict")
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(0, weight=1)

        form = ttk.Frame(tab, style="Card.TFrame", padding=12)
        form.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        form.columnconfigure(0, weight=1)
        form.rowconfigure(2, weight=1)
        ttk.Label(form, text="Student profile", style="Section.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 5))

        self.use_grades = tk.BooleanVar(value=True)
        ttk.Checkbutton(form, text="Use G1 / G2 grades",
                        variable=self.use_grades, command=self._toggle_grades).grid(
            row=1, column=0, sticky="w", pady=(0, 8))

        # Scrollable two-column form: compact without hiding any input.
        body = ttk.Frame(form, style="Card.TFrame")
        body.grid(row=2, column=0, sticky="nsew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        canvas = tk.Canvas(body, bg=PANEL, highlightthickness=0, borderwidth=0)
        scroll = ttk.Scrollbar(body, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        inner = ttk.Frame(canvas, style="Card.TFrame", padding=(2, 2, 8, 2))
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window_id, width=e.width))
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        inner.columnconfigure(0, weight=1)
        inner.columnconfigure(1, weight=1)

        self.int_vars, self.int_widgets, self.cmb_vars = {}, {}, {}

        def make_group(col, title):
            group = ttk.Frame(inner, style="Card.TFrame", padding=(6, 4))
            group.grid(row=0, column=col, sticky="new", padx=(0, 8 if col == 0 else 0))
            ttk.Label(group, text=title, style="Section.TLabel").grid(
                row=0, column=0, columnspan=2, sticky="w", pady=(0, 5))
            group.columnconfigure(0, weight=1)
            return group

        study = make_group(0, "Study")
        life = make_group(1, "Lifestyle & family")

        def add_numeric(group, row, field):
            key, label, lo, hi, default = field
            var = tk.StringVar(value="")
            ttk.Label(group, text=label, style="Card.TLabel").grid(
                row=row, column=0, sticky="w", pady=3, padx=(0, 6))
            spin = ttk.Spinbox(group, from_=lo, to=hi, textvariable=var, width=5, wrap=False)
            spin.grid(row=row, column=1, sticky="e", pady=3)
            self.int_vars[key] = (var, lo, hi, label)
            self.int_widgets[key] = spin

        study_keys = {"G1", "G2", "studytime", "failures", "absences", "age", "health", "traveltime"}
        study_fields = [field for field in INT_FIELDS if field[0] in study_keys]
        life_fields = [field for field in INT_FIELDS if field[0] not in study_keys]
        for row, field in enumerate(study_fields, start=1):
            add_numeric(study, row, field)
        for row, field in enumerate(life_fields, start=1):
            add_numeric(life, row, field)

        choice_start = len(life_fields) + 2
        ttk.Label(life, text="Other", style="Section.TLabel").grid(
            row=choice_start - 1, column=0, columnspan=2, sticky="w", pady=(8, 4))
        for offset, (key, label, options, default) in enumerate(CHOICE_FIELDS):
            var = tk.StringVar(value="")
            ttk.Label(life, text=label, style="Card.TLabel").grid(
                row=choice_start + offset, column=0, sticky="w", pady=3, padx=(0, 6))
            ttk.Combobox(life, values=options, textvariable=var, state="readonly",
                         width=6).grid(row=choice_start + offset, column=1, sticky="e", pady=3)
            self.cmb_vars[key] = var

        ttk.Button(form, text="Clear fields", command=self.reset_predict_form).grid(
            row=3, column=0, sticky="w", pady=(8, 0))

        right = ttk.Frame(tab, style="Card.TFrame", padding=18)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        ttk.Label(right, text="Predicted final grade", style="Section.TLabel").grid(
            row=0, column=0, sticky="w")
        self.result_var = tk.StringVar(value="—")
        ttk.Label(right, textvariable=self.result_var, style="Big.TLabel").grid(
            row=1, column=0, pady=(22, 2))
        ttk.Label(right, text="G3 · out of 20", style="CardMuted.TLabel").grid(row=2, column=0)
        self.grade_bar = ttk.Progressbar(right, maximum=20, mode="determinate")
        self.grade_bar.grid(row=3, column=0, sticky="ew", pady=(18, 14))
        ttk.Button(right, text="Predict", style="Accent.TButton",
                   command=self.on_predict).grid(row=4, column=0, sticky="ew")
        self.model_info = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.model_info, style="CardMuted.TLabel",
                  wraplength=260, justify="left").grid(row=5, column=0, sticky="w", pady=(18, 0))
        ttk.Label(right, text="Fields start empty. Blank fields use typical training-set values. MAE is average test error, not a confidence interval. Prediction is an estimate.",
                  style="CardMuted.TLabel", wraplength=260, justify="left").grid(
            row=6, column=0, sticky="w", pady=(12, 0))
        self._refresh_model_info()

    def reset_predict_form(self):
        """Clear the prediction form; never insert example student values silently."""
        for var, _lo, _hi, _label in self.int_vars.values():
            var.set("")
        for var in self.cmb_vars.values():
            var.set("")
        self.result_var.set("—")
        self.grade_bar["value"] = 0

    def _toggle_grades(self):
        state = "normal" if self.use_grades.get() else "disabled"
        for key in analysis.GRADE_COLS:
            self.int_widgets[key].configure(state=state)
        self._refresh_model_info()

    def _refresh_model_info(self):
        if self.bundle is None:
            self.model_info.set("No model yet. Run Analysis first.")
            return
        part = self.bundle["with_grades" if self.use_grades.get() else "without_grades"]
        extra = "\nLower accuracy without G1 / G2." if not self.use_grades.get() else ""
        mae = part.get("mae")
        error = f" · test MAE {mae:.1f} pts" if mae is not None else ""
        self.model_info.set(f"{part['name']} · test R² {part['r2']:.2f}{error}{extra}")

    def on_predict(self):
        if self.bundle is None:
            messagebox.showinfo("No model", "Run the analysis first (Analysis tab).")
            return
        use = self.use_grades.get()
        values = {}
        for key, (var, lo, hi, label) in self.int_vars.items():
            if not use and key in analysis.GRADE_COLS:
                continue
            raw = var.get().strip()
            if not raw:
                continue  # omitted fields use documented training-set defaults
            try:
                number = float(raw)
            except ValueError:
                messagebox.showwarning("Check input", f"{label}: enter a whole number from {lo} to {hi}.")
                return
            if not number.is_integer() or not lo <= number <= hi:
                messagebox.showwarning("Check input", f"{label}: allowed range is {lo}–{hi} (whole numbers).")
                return
            values[key] = int(number)
        for key, var in self.cmb_vars.items():
            raw = var.get().strip()
            if raw:
                values[key] = raw
        if not values:
            messagebox.showinfo("No input", "Enter at least one student feature before predicting.")
            return
        pred = analysis.predict_grade(self.bundle, values, use)
        self.result_var.set(f"{pred:.1f}")
        self.grade_bar["value"] = pred
        self.status_var.set("Prediction complete · use as an estimate, not a final grade.")
        self._refresh_model_info()

    # ------------------------------------------------------------------
    # Tab: Conclusions
    # ------------------------------------------------------------------
    def _build_conclusions_tab(self):
        tab = self._tab("Summary")
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=1)
        self.concl_text = tk.Text(tab, bg=PANEL, fg=FG, relief="flat", wrap="word", padx=18, pady=14,
                                  font=("Segoe UI", 11), state="normal", spacing3=4)
        ys = ttk.Scrollbar(tab, orient="vertical", command=self.concl_text.yview)
        self.concl_text.configure(yscrollcommand=ys.set)
        self.concl_text.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        self.concl_text.insert("1.0", "Run the analysis to see the conclusions.")
        self.concl_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Background work (keeps the window responsive)
    # ------------------------------------------------------------------
    def _log_cb(self, text):
        self.queue.put(("log", text))

    def run_in_background(self, fn, on_success):
        def worker():
            try:
                result = fn()
            except Exception as exc:  # shown in a dialog by _poll
                self.queue.put(("error", exc))
                return
            self.queue.put(("done", on_success, result))

        threading.Thread(target=worker, daemon=True).start()

    def _poll(self):
        try:
            while True:
                item = self.queue.get_nowait()
                if item[0] == "log":
                    self._append_log(item[1])
                elif item[0] == "done":
                    item[1](item[2])
                elif item[0] == "error":
                    self.set_busy(False, "Something went wrong.")
                    messagebox.showerror("Error", str(item[1]))
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def set_busy(self, busy, message=None):
        if message:
            self.status_var.set(message)
        if busy:
            self.progress.start(12)
            self.load_btn.state(["disabled"])
            self.run_btn.state(["disabled"])
        else:
            self.progress.stop()
            self.load_btn.state(["!disabled"])
            if self.df is not None:
                self.run_btn.state(["!disabled"])


def main(show_intro=False):
    if sys.platform.startswith("win"):
        try:  # crisp text on high-DPI Windows screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    app = App(start_hidden=show_intro)
    if show_intro:
        import intro
        # the application stays hidden; the intro plays first and then fades into it
        if not intro.play_intro(master=app, on_reveal=app.reveal):
            app.reveal()   # no graphics for the intro -> just show the application
    app.mainloop()


if __name__ == "__main__":
    main()
