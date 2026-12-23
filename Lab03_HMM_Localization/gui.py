"""Tkinter teaching GUI: live reality/belief/Viterbi, averaged curves, sensor explorer.

IMPORTANT: all Tkinter and Matplotlib calls occur on the GUI thread. A worker
thread computes Monte Carlo data only, posting progress/results to a Queue.
"""

import csv
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib
from matplotlib import cm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from config import (ACCENT, BG, BLUE, DEFAULT_EPS, DEFAULT_SEED, EPS_COLORS,
                    EPS_STYLES, EPS_VALUES, MAX_RUNS, MAX_STEPS, MUTED, N_RUNS,
                    N_STEPS, PANEL, PANEL_ALT, PLOT_BG, RED, TEXT, YELLOW)
from experiments import ExperimentCancelled, monte_carlo
from inference import analyze_single_run
from model import (ALL_OBSERVATIONS, Maze, bits_string, build_sensor_vectors,
                   sample_run)


class SimulatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('HMM Localization Lab  |  Reality · Belief · Viterbi')
        self.geometry('1510x940')
        self.minsize(1120, 740)
        self.configure(bg=BG)
        self._setup_style()

        self.maze = Maze()
        self.eps = DEFAULT_EPS
        self.current_t = 0
        self.states = None
        self.observations = None
        self.analysis = None
        self.result_data = None
        self.playing = False
        self.play_job = None
        self.worker = None
        self.cancel_event = None
        self.events = queue.Queue()
        self.selected_cell = 0

        self.eps_slider_var = tk.DoubleVar(value=DEFAULT_EPS)
        self.eps_text_var = tk.StringVar(value=f'{DEFAULT_EPS:.2f}')
        self.steps_var = tk.StringVar(value=str(N_STEPS))
        self.runs_var = tk.StringVar(value=str(N_RUNS))
        self.seed_var = tk.StringVar(value=str(DEFAULT_SEED))
        self.speed_var = tk.DoubleVar(value=4.0)
        self.heatmap_var = tk.BooleanVar(value=True)
        self.true_path_var = tk.BooleanVar(value=True)
        self.estimate_path_var = tk.BooleanVar(value=True)
        self.viterbi_var = tk.BooleanVar(value=True)
        self.sensor_var = tk.BooleanVar(value=True)
        self.overlay_var = tk.BooleanVar(value=False)
        self.observation_var = tk.StringVar(value='0000')
        self.progress_var = tk.DoubleVar(value=0)
        self.status_var = tk.StringVar(value='Ready. Press Step or Play to begin.')
        self.sensor_caption_var = tk.StringVar()

        self.readouts = {
            key: tk.StringVar(value='—')
            for key in ('t', 'true', 'estimated', 'error', 'accuracy', 'observed', 'wall')
        }
        self._build_ui()
        self._new_run()
        self._refresh_sensor()
        self.after(75, self._poll_events)
        self.protocol('WM_DELETE_WINDOW', self._close)

    def _setup_style(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('.', font=('Segoe UI', 10), background=BG, foreground=TEXT)
        style.configure('TFrame', background=BG)
        style.configure('Panel.TFrame', background=PANEL)
        style.configure('Panel.TLabel', background=PANEL, foreground=TEXT)
        style.configure('Muted.TLabel', background=PANEL, foreground=MUTED)
        style.configure('TLabel', background=BG, foreground=TEXT)
        style.configure('TButton', padding=(10, 7), background=PANEL_ALT, foreground=TEXT, borderwidth=0)
        style.map('TButton', background=[('active', '#29526b'), ('pressed', '#205165')])
        style.configure('Accent.TButton', background='#0e776f', foreground='#ffffff', font=('Segoe UI', 10, 'bold'))
        style.map('Accent.TButton', background=[('active', '#168f84')])
        style.configure('Danger.TButton', background='#68333c', foreground=TEXT)
        style.configure('TEntry', fieldbackground='#eaf1fb', foreground='#101820', insertcolor='#0b1827', padding=5)
        style.configure('TCombobox', fieldbackground='#eaf1fb', foreground='#101820', arrowcolor=TEXT)
        style.configure('TCheckbutton', background=PANEL, foreground=TEXT)
        style.map('TCheckbutton', background=[('active', PANEL)], foreground=[('active', TEXT)])
        style.configure('TNotebook', background=BG, borderwidth=0)
        style.configure('TNotebook.Tab', padding=(15, 11), background=PANEL_ALT, foreground=MUTED)
        style.map('TNotebook.Tab', background=[('selected', '#25445c')], foreground=[('selected', TEXT)])
        style.configure('Horizontal.TProgressbar', background=ACCENT, troughcolor=PANEL_ALT, borderwidth=0)
        style.configure('Treeview', background=PANEL_ALT, fieldbackground=PANEL_ALT, foreground=TEXT, rowheight=26)
        style.configure('Treeview.Heading', background='#2a4359', foreground=TEXT, relief='flat')

    def _section(self, parent, title):
        label = ttk.Label(parent, text=title.upper(), style='Muted.TLabel',
                          font=('Segoe UI', 9, 'bold'))
        label.pack(anchor='w', padx=15, pady=(17, 8))
        return label

    def _control_button(self, parent, text, callback, style='TButton'):
        return ttk.Button(parent, text=text, command=callback, style=style)

    def _field(self, parent, label, var, width=11):
        f = ttk.Frame(parent, style='Panel.TFrame')
        ttk.Label(f, text=label, style='Muted.TLabel').pack(side='left')
        entry = ttk.Entry(f, textvariable=var, width=width)
        entry.pack(side='right')
        f.pack(fill='x', padx=15, pady=3)
        return entry

    def _build_ui(self):
        header = ttk.Frame(self)
        header.pack(side='top', fill='x', padx=18, pady=(12, 11))
        ttk.Label(header, text='HMM / ROBOT LOCALIZATION', font=('Segoe UI', 19, 'bold'),
                  foreground=TEXT).pack(side='left')
        ttk.Label(header, text='AIMA Fig. 15.8   •   42 states   •   N / E / W / S sensors',
                  foreground=MUTED).pack(side='right', padx=8)

        body = ttk.Frame(self)
        body.pack(fill='both', expand=True, padx=13, pady=(0, 10))
        sidebar = tk.Frame(body, bg=PANEL, width=272, highlightthickness=1,
                           highlightbackground='#253c53')
        sidebar.pack(side='left', fill='y', padx=(0, 11))
        sidebar.pack_propagate(False)
        sidebar_canvas = tk.Canvas(sidebar, bg=PANEL, borderwidth=0, highlightthickness=0)
        sidebar_scroll = ttk.Scrollbar(sidebar, orient='vertical', command=sidebar_canvas.yview)
        sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)
        sidebar_scroll.pack(side='right', fill='y')
        sidebar_canvas.pack(side='left', fill='both', expand=True)
        controls = ttk.Frame(sidebar_canvas, style='Panel.TFrame')
        sid = sidebar_canvas.create_window((0, 0), window=controls, anchor='nw')
        controls.bind('<Configure>', lambda e: sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox('all')))
        sidebar_canvas.bind('<Configure>', lambda e: sidebar_canvas.itemconfigure(sid, width=e.width))

        self._section(controls, '01  Sensor and experiment')
        row = ttk.Frame(controls, style='Panel.TFrame')
        row.pack(fill='x', padx=15)
        ttk.Label(row, text='Flip probability  ε', style='Panel.TLabel').pack(side='left')
        self.eps_entry = ttk.Entry(row, textvariable=self.eps_text_var, width=7)
        self.eps_entry.pack(side='right')
        self.eps_entry.bind('<Return>', lambda _e: self._apply_epsilon())
        self.eps_entry.bind('<FocusOut>', lambda _e: self._apply_epsilon())
        slider = ttk.Scale(controls, from_=0, to=0.30, orient='horizontal',
                           variable=self.eps_slider_var, command=self._slider_epsilon)
        slider.pack(fill='x', padx=15, pady=(6, 3))
        slider.bind('<ButtonRelease-1>', lambda _e: self._apply_epsilon())
        ticks = ttk.Frame(controls, style='Panel.TFrame')
        ticks.pack(fill='x', padx=15)
        ttk.Label(ticks, text='0.00', style='Muted.TLabel').pack(side='left')
        ttk.Label(ticks, text='0.30', style='Muted.TLabel').pack(side='right')
        self._field(controls, 'Number of scans', self.steps_var)
        self._field(controls, 'Monte-Carlo runs', self.runs_var)
        self._field(controls, 'Random seed', self.seed_var)
        ttk.Label(controls, text='Changing ε or scans starts a new run.',
                  style='Muted.TLabel', wraplength=245).pack(anchor='w', padx=15, pady=(4, 0))

        self._section(controls, '02  Single run controls')
        btns = ttk.Frame(controls, style='Panel.TFrame')
        btns.pack(fill='x', padx=15)
        self._control_button(btns, 'New Run', self._new_run).grid(row=0, column=0, sticky='ew', padx=2, pady=3)
        self._control_button(btns, 'Step →', self._step, 'Accent.TButton').grid(row=0, column=1, sticky='ew', padx=2, pady=3)
        self.play_btn = self._control_button(btns, '▶ Play', self._toggle_play)
        self.play_btn.grid(row=1, column=0, sticky='ew', padx=2, pady=3)
        self._control_button(btns, 'Reset', self._reset).grid(row=1, column=1, sticky='ew', padx=2, pady=3)
        btns.grid_columnconfigure((0, 1), weight=1)
        self._control_button(controls, 'Load maze (.txt)', self._load_maze).pack(fill='x', padx=15, pady=(8, 3))
        self.speed_label = ttk.Label(controls, text='Playback: 4 scans/s', style='Muted.TLabel')
        self.speed_label.pack(anchor='w', padx=15, pady=(10, 1))
        ttk.Scale(controls, from_=1, to=20, variable=self.speed_var,
                  command=self._speed_changed).pack(fill='x', padx=15)

        self._section(controls, '03  Show on maze')
        for title, var in (('Belief heatmap', self.heatmap_var),
                           ('True trajectory (solid)', self.true_path_var),
                           ('Argmax trajectory', self.estimate_path_var),
                           ('Viterbi path (dashed)', self.viterbi_var),
                           ('Sensor readings', self.sensor_var)):
            ttk.Checkbutton(controls, text=title, variable=var,
                            command=self._draw_live).pack(anchor='w', padx=15, pady=2)

        self._section(controls, '04  Live measurements')
        titles = [('t', 'Observations'), ('true', 'Actual (row, col)'),
                  ('estimated', 'Estimated (row, col)'), ('error', 'Manhattan error'),
                  ('accuracy', 'Viterbi path accuracy'), ('observed', 'Observed N E W S'),
                  ('wall', 'True walls N E W S')]
        for key, caption in titles:
            bar = ttk.Frame(controls, style='Panel.TFrame')
            bar.pack(fill='x', padx=15, pady=3)
            ttk.Label(bar, text=caption, style='Muted.TLabel', font=('Segoe UI', 9)).pack(anchor='w')
            ttk.Label(bar, textvariable=self.readouts[key], style='Panel.TLabel',
                      font=('Consolas', 12, 'bold')).pack(anchor='w')
        self._control_button(controls, 'Run 400 Monte-Carlo', self._start_experiments,
                             'Accent.TButton').pack(fill='x', padx=15, pady=(19, 8))

        main_area = ttk.Frame(body)
        main_area.pack(side='left', fill='both', expand=True)
        self.notebook = ttk.Notebook(main_area)
        self.notebook.pack(fill='both', expand=True)
        self.tab_live = ttk.Frame(self.notebook)
        self.tab_averaged = ttk.Frame(self.notebook)
        self.tab_sensor = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_live, text='01   Live Run: Reality vs Estimate')
        self.notebook.add(self.tab_averaged, text='02   Averages · Fig. 15.8')
        self.notebook.add(self.tab_sensor, text='03   Sensor Model Explorer')
        self._build_live_tab()
        self._build_average_tab()
        self._build_sensor_tab()
        status = ttk.Frame(self)
        status.pack(fill='x', padx=20, pady=(0, 8))
        ttk.Label(status, textvariable=self.status_var, foreground=ACCENT,
                  font=('Segoe UI', 10)).pack(side='left')
        ttk.Label(status, text='TIP: Click a cell on the Sensor tab to inspect its 16 likelihoods.',
                  foreground=MUTED).pack(side='right')

    def _new_figure(self, width, height):
        fig = Figure(figsize=(width, height), dpi=100, facecolor=PLOT_BG)
        return fig

    def _style_axis(self, ax, title='', xlabel='', ylabel=''):
        ax.set_facecolor(PLOT_BG)
        ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=13)
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color('#344b60')
        ax.grid(True, alpha=0.16, color='#b2cde0')

    def _build_live_tab(self):
        top = ttk.Frame(self.tab_live)
        top.pack(side='top', fill='both', expand=True, padx=9, pady=10)
        top.columnconfigure(0, weight=5)
        top.columnconfigure(1, weight=3)
        top.rowconfigure(0, weight=1)
        lf = ttk.Frame(top)
        rf = ttk.Frame(top)
        lf.grid(row=0, column=0, sticky='nsew', padx=(0, 5))
        rf.grid(row=0, column=1, sticky='nsew', padx=(5, 0))
        self.live_map_fig = self._new_figure(8.6, 5.0)
        self.live_ax = self.live_map_fig.add_axes([0.05, 0.17, 0.85, 0.76])
        self.live_cax = self.live_map_fig.add_axes([0.92, 0.28, 0.018, 0.49])
        self.live_canvas = FigureCanvasTkAgg(self.live_map_fig, master=lf)
        self.live_canvas.get_tk_widget().pack(fill='both', expand=True)
        self.live_chart_fig = self._new_figure(4.3, 5.0)
        self.live_error_ax = self.live_chart_fig.add_subplot(211)
        self.live_acc_ax = self.live_chart_fig.add_subplot(212)
        self.live_chart_fig.subplots_adjust(left=0.17, right=0.96, top=0.91, bottom=0.1, hspace=0.55)
        self.live_chart_canvas = FigureCanvasTkAgg(self.live_chart_fig, master=rf)
        self.live_chart_canvas.get_tk_widget().pack(fill='both', expand=True)

        pane = ttk.Frame(self.tab_live)
        pane.pack(side='bottom', fill='x', padx=12, pady=(0, 10))
        ttk.Label(pane, text='PATH COMPARISON  /  ACTUAL  ·  VITERBI  ·  MATCH FLAG',
                  font=('Segoe UI', 10, 'bold'), foreground=TEXT).pack(anchor='w', pady=(0, 7))
        table_wrap = ttk.Frame(pane)
        table_wrap.pack(fill='x')
        self.path_canvas = tk.Canvas(table_wrap, height=128, bg=PANEL,
                                     highlightthickness=0)
        self.path_scroll = ttk.Scrollbar(table_wrap, orient='horizontal',
                                         command=self.path_canvas.xview)
        self.path_canvas.configure(xscrollcommand=self.path_scroll.set)
        self.path_canvas.pack(fill='x', expand=True)
        self.path_scroll.pack(fill='x')
        self.path_inner = tk.Frame(self.path_canvas, bg=PANEL)
        self.path_window = self.path_canvas.create_window((0, 0), window=self.path_inner, anchor='nw')
        self.path_inner.bind('<Configure>', lambda _e: self.path_canvas.configure(
            scrollregion=self.path_canvas.bbox('all')))

    def _build_average_tab(self):
        toolbar = ttk.Frame(self.tab_averaged)
        toolbar.pack(fill='x', padx=13, pady=(13, 3))
        self.run_all_btn = self._control_button(toolbar, '▶ Run all five ε values',
                                                 self._start_experiments, 'Accent.TButton')
        self.run_all_btn.pack(side='left', padx=(0, 7))
        self.cancel_btn = self._control_button(toolbar, '✕ Cancel', self._cancel_experiments,
                                               'Danger.TButton')
        self.cancel_btn.pack(side='left', padx=4)
        self.cancel_btn.configure(state='disabled')
        self._control_button(toolbar, 'Save PNG', self._save_png).pack(side='right', padx=5)
        self._control_button(toolbar, 'Export CSV', self._export_csv).pack(side='right', padx=5)
        ttk.Checkbutton(toolbar, text='Overlay current run', variable=self.overlay_var,
                        command=self._draw_averages).pack(side='right', padx=15)
        self.average_progress = ttk.Progressbar(self.tab_averaged, variable=self.progress_var,
                                                maximum=100, mode='determinate')
        self.average_progress.pack(fill='x', padx=15, pady=(5, 0))
        self.average_label = tk.StringVar(value='Run the experiment to produce AIMA-style averaged curves.')
        ttk.Label(self.tab_averaged, textvariable=self.average_label,
                  foreground=MUTED).pack(anchor='w', padx=18, pady=(7, 0))
        self.avg_fig = self._new_figure(12, 6)
        self.avg_ax1, self.avg_ax2 = self.avg_fig.subplots(1, 2)
        self.avg_fig.subplots_adjust(left=0.075, right=0.965, top=0.83, bottom=0.14, wspace=0.31)
        self.avg_canvas = FigureCanvasTkAgg(self.avg_fig, master=self.tab_averaged)
        self.avg_canvas.get_tk_widget().pack(fill='both', expand=True, padx=8, pady=5)
        ttk.Label(self.tab_averaged,
                  text='Each point is an average over independent random trajectories. '
                       'A new Viterbi path is backtracked for every observation prefix.',
                  foreground=MUTED, wraplength=750).pack(anchor='w', padx=17, pady=(0, 12))
        self._draw_averages()

    def _build_sensor_tab(self):
        ribbon = ttk.Frame(self.tab_sensor)
        ribbon.pack(fill='x', padx=13, pady=(15, 5))
        ttk.Label(ribbon, text='Observation  e = [N,E,W,S]', font=('Segoe UI', 10, 'bold')).pack(side='left')
        choose = ttk.Combobox(ribbon, textvariable=self.observation_var, width=9,
                               values=[bits_string(row) for row in ALL_OBSERVATIONS], state='readonly')
        choose.pack(side='left', padx=14)
        choose.bind('<<ComboboxSelected>>', lambda _e: self._refresh_sensor())
        ttk.Label(ribbon, textvariable=self.sensor_caption_var, foreground=ACCENT,
                  font=('Consolas', 11, 'bold')).pack(side='left', padx=17)
        main = ttk.Frame(self.tab_sensor)
        main.pack(fill='both', expand=True, padx=10, pady=10)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)
        left = ttk.Frame(main)
        right = ttk.Frame(main)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 7))
        right.grid(row=0, column=1, sticky='nsew', padx=(7, 0))
        self.sensor_fig = self._new_figure(7.3, 5.0)
        self.sensor_ax = self.sensor_fig.add_axes([0.06, 0.18, 0.83, 0.72])
        self.sensor_cax = self.sensor_fig.add_axes([0.92, 0.3, 0.02, 0.43])
        self.sensor_canvas = FigureCanvasTkAgg(self.sensor_fig, master=left)
        self.sensor_canvas.get_tk_widget().pack(fill='both', expand=True)
        self.sensor_canvas.mpl_connect('button_press_event', self._sensor_click)
        ttk.Label(right, text='SENSOR LIKELIHOODS · ALL 16 OBSERVATIONS',
                  font=('Segoe UI', 10, 'bold'), foreground=TEXT).pack(anchor='w', pady=(10, 9))
        ttk.Label(right, text='Each bit flips independently with probability ε.\n'
                  'd = Hamming distance to this cell’s true wall bits.',
                  foreground=MUTED).pack(anchor='w', pady=(0, 9))
        table_container = ttk.Frame(right)
        table_container.pack(fill='both', expand=True)
        fields = ('observation', 'd', 'formula', 'likelihood')
        self.sensor_table = ttk.Treeview(table_container, columns=fields,
                                         show='headings', height=16, selectmode='none')
        for key, name, w in [('observation','NE W S',75), ('d','d',35),
                              ('formula','Formula',155), ('likelihood','P(e | x)',100)]:
            self.sensor_table.heading(key, text=name)
            self.sensor_table.column(key, width=w, anchor='center', minwidth=35)
        vscroll = ttk.Scrollbar(table_container, orient='vertical', command=self.sensor_table.yview)
        self.sensor_table.configure(yscrollcommand=vscroll.set)
        self.sensor_table.pack(side='left', fill='both', expand=True)
        vscroll.pack(side='right', fill='y')
        self.sensor_table.tag_configure('exact', background='#234c40')
        self.sensor_table.tag_configure('other', background=PANEL_ALT)

    def _parse_number(self, var, name, minimum, maximum, as_int=True):
        try:
            value = int(var.get()) if as_int else float(var.get())
            if not minimum <= value <= maximum:
                raise ValueError()
            return value
        except ValueError:
            raise ValueError(f'{name} must be between {minimum} and {maximum}.')

    def _parameters(self):
        return (self._parse_number(self.steps_var, 'Scans', 1, MAX_STEPS),
                self._parse_number(self.runs_var, 'Runs', 1, MAX_RUNS),
                self._parse_number(self.seed_var, 'Seed', 0, 2**32-1))

    def _slider_epsilon(self, value):
        self.eps_text_var.set(f'{round(float(value), 2):.2f}')

    def _apply_epsilon(self):
        try:
            val = self._parse_number(self.eps_text_var, 'ε', 0, 0.30, as_int=False)
            self.eps = round(val, 2)
        except ValueError as exc:
            messagebox.showerror('Invalid ε', str(exc))
            self.eps_text_var.set(f'{self.eps:.2f}')
            return
        self.eps_slider_var.set(self.eps)
        self.eps_text_var.set(f'{self.eps:.2f}')
        if self.states is not None:
            self._new_run()
            self._refresh_sensor()

    def _speed_changed(self, _value):
        self.speed_label.configure(text=f'Playback: {round(self.speed_var.get())} scans/s')

    def _new_run(self):
        self._stop_play()
        try:
            steps, _runs, seed = self._parameters()
        except ValueError as exc:
            messagebox.showerror('Invalid setting', str(exc))
            return
        self.eps = round(float(self.eps_slider_var.get()), 2)
        self.eps_text_var.set(f'{self.eps:.2f}')
        rng = np.random.default_rng(seed)
        self.states, self.observations = sample_run(self.maze, steps, self.eps, rng)
        self.analysis = analyze_single_run(self.maze, self.states, self.observations, self.eps)
        self.current_t = 0
        self.status_var.set(f'New reproducible run • seed {seed} • ε={self.eps:.2f} • '
                            f'{self.maze.n} free states.  Press Step to scan.')
        self._draw_live()
        if self.overlay_var.get():
            self._draw_averages()

    def _reset(self):
        self._stop_play()
        self.current_t = 0
        self.status_var.set('Reset to before the first scan. Same hidden trajectory and observations.')
        self._draw_live()

    def _step(self):
        if self.states is None:
            self._new_run()
        if self.current_t >= len(self.states):
            self._stop_play()
            self.status_var.set('Finished. Press Reset or New Run.')
            return
        self.current_t += 1
        self.status_var.set(f'Scan {self.current_t}/{len(self.states)}  '
                            '· forward filter updated · prefix Viterbi backtracked')
        self._draw_live()
        if self.overlay_var.get():
            self._draw_averages()
        if self.current_t == len(self.states):
            self._stop_play()

    def _toggle_play(self):
        if self.playing:
            self._stop_play()
            return
        if self.current_t >= len(self.states):
            self._reset()
        self.playing = True
        self.play_btn.configure(text='Ⅱ Pause')
        self._play_tick()

    def _play_tick(self):
        if not self.playing:
            return
        self._step()
        if self.playing:
            self.play_job = self.after(max(45, round(1000 / self.speed_var.get())), self._play_tick)

    def _stop_play(self):
        self.playing = False
        if self.play_job is not None:
            self.after_cancel(self.play_job)
            self.play_job = None
        if hasattr(self, 'play_btn'):
            self.play_btn.configure(text='▶ Play')

    def _load_maze(self):
        filename = filedialog.askopenfilename(title='Load # / . maze',
                                              filetypes=[('Maze text file','*.txt'),('All files','*.*')])
        if not filename:
            return
        try:
            new_maze = Maze.from_file(filename)
            if not new_maze.is_connected():
                messagebox.showwarning('Disconnected maze', 'Maze has more than one connected component. '
                                       'The experiment will still work, but localization differs.')
            self.maze = new_maze
            self.selected_cell = 0
            self.result_data = None
            self._new_run()
            self._refresh_sensor()
            self._draw_averages()
        except Exception as exc:
            messagebox.showerror('Cannot load maze', str(exc))

    def _render_grid(self, ax, values, *, title, vmin=0, vmax=1, cmap='YlGnBu'):
        grid = np.full((self.maze.height, self.maze.width), np.nan)
        for i, (r, c) in enumerate(self.maze.coords):
            grid[r, c] = values[i]
        cmap_obj = matplotlib.colormaps[cmap].copy()
        cmap_obj.set_bad('#303f52')
        image = ax.imshow(np.ma.masked_invalid(grid), origin='upper', cmap=cmap_obj,
                          vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest')
        ax.set_xlim(-0.5, self.maze.width - 0.5)
        ax.set_ylim(self.maze.height - 0.5, -0.5)
        ax.set_xticks(np.arange(self.maze.width))
        ax.set_yticks(np.arange(self.maze.height))
        ax.set_xticks(np.arange(-0.5, self.maze.width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.maze.height, 1), minor=True)
        ax.grid(which='minor', color='#62788e', alpha=0.60, linewidth=0.6)
        ax.grid(which='major', visible=False)
        self._style_axis(ax, title, 'Column', 'Row')
        return image

    def _draw_live(self):
        if self.states is None:
            return
        t = self.current_t
        belief = (self.analysis['beliefs'][t - 1] if t else
                  np.full(self.maze.n, 1.0 / self.maze.n))
        ax = self.live_ax
        ax.clear()
        self.live_cax.clear()
        if self.heatmap_var.get():
            im = self._render_grid(ax, belief, title='MAZE · CURRENT BELIEF P(Xₜ | e₁:ₜ)',
                                   vmin=0, vmax=max(float(belief.max()), 0.05), cmap='YlGnBu')
        else:
            im = self._render_grid(ax, np.zeros(self.maze.n), title='MAZE · REALITY vs ESTIMATE',
                                   vmin=0, vmax=1, cmap='Greys')
        cb = self.live_map_fig.colorbar(im, cax=self.live_cax)
        cb.set_label('Belief' if self.heatmap_var.get() else 'Cell', color=MUTED)
        cb.ax.tick_params(colors=MUTED, labelsize=8)
        cb.outline.set_edgecolor('#40566c')
        if t:
            true_coords = self.maze.coords[self.states[:t]]
            est_coords = self.maze.coords[np.asarray(self.analysis['estimates'][:t])]
            real = true_coords[-1]
            est = est_coords[-1]
            if self.true_path_var.get():
                ax.plot(true_coords[:, 1], true_coords[:, 0], color=BLUE, lw=2.8,
                        ls='-', marker='.', markersize=4, label='Actual / solid', zorder=5)
            if self.estimate_path_var.get():
                ax.plot(est_coords[:, 1], est_coords[:, 0], color=RED, lw=1.8,
                        alpha=0.8, label='Argmax belief', zorder=6)
            if self.viterbi_var.get():
                vit_coords = self.maze.coords[self.analysis['viterbi_paths'][t - 1]]
                ax.plot(vit_coords[:, 1], vit_coords[:, 0], color=YELLOW, lw=2.2,
                        ls='--', label='Viterbi / dashed', zorder=7)
            # Draw different marker SHAPES; shift markers when true and estimated coincide.
            same = np.array_equal(real, est)
            delta = 0.15 if same else 0
            ax.scatter(real[1] - delta, real[0], color=BLUE, marker='o', s=230,
                       edgecolors='white', linewidths=1.8, zorder=12)
            ax.scatter(est[1] + delta, est[0], color=RED, marker='X', s=225,
                       edgecolors='white', linewidths=1.4, zorder=13)
            error = self.analysis['errors'][t - 1]
            if error:
                ax.annotate('', xy=(real[1], real[0]), xytext=(est[1], est[0]),
                            arrowprops={'arrowstyle':'<->','lw':2,'color':'white'}, zorder=11)
            if self.sensor_var.get():
                measured = bits_string(ALL_OBSERVATIONS[int(self.observations[t - 1])])
                ax.text(0.02, -0.29, f'Observed [N E W S]:  {" ".join(measured)}   '
                        f'    Manhattan error: {error}', transform=ax.transAxes,
                        color=TEXT, fontsize=10, ha='left', va='center')
            self.readouts['t'].set(f'{t} / {len(self.states)}')
            self.readouts['true'].set(str(tuple(int(x) for x in real)))
            self.readouts['estimated'].set(str(tuple(int(x) for x in est)))
            self.readouts['error'].set(str(error))
            self.readouts['accuracy'].set(f'{self.analysis["accuracies"][t - 1]:.2%}')
            self.readouts['observed'].set(' '.join(bits_string(ALL_OBSERVATIONS[int(self.observations[t-1])])) )
            self.readouts['wall'].set(' '.join(bits_string(self.maze.true_bits[self.states[t - 1]])))
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.49), ncol=3,
                      frameon=False, fontsize=8, labelcolor=TEXT)
        else:
            self.readouts['t'].set(f'0 / {len(self.states)}')
            for key in ('true', 'estimated', 'error', 'accuracy', 'observed', 'wall'):
                self.readouts[key].set('—')
        self.live_canvas.draw_idle()
        self._draw_live_charts()
        self._draw_path_table()

    def _draw_live_charts(self):
        t = self.current_t
        ts = np.arange(1, t + 1)
        top, bottom = self.live_error_ax, self.live_acc_ax
        top.clear()
        bottom.clear()
        self._style_axis(top, 'A  /  LOCALIZATION ERROR', 'Number of observations', 'Manhattan distance')
        self._style_axis(bottom, 'B  /  VITERBI PATH ACCURACY', 'Number of observations', 'Correct path fraction')
        if t:
            top.plot(ts, self.analysis['errors'][:t], '-o', color=RED, lw=2, ms=3)
            bottom.plot(ts, self.analysis['accuracies'][:t], '-o', color=ACCENT, lw=2, ms=3)
        top.set_xlim(0, max(5, len(self.states)))
        top.set_ylim(bottom=0)
        bottom.set_xlim(0, max(5, len(self.states)))
        bottom.set_ylim(-0.02, 1.03)
        self.live_chart_canvas.draw_idle()

    def _draw_path_table(self):
        for item in self.path_inner.winfo_children():
            item.destroy()
        headers = ['STEP t', 'ACTUAL', 'VITERBI', 'MATCH (1/0)']
        for r, title in enumerate(headers):
            tk.Label(self.path_inner, text=title, fg=MUTED, bg=PANEL,
                     font=('Segoe UI', 9, 'bold'), width=16,
                     anchor='w', padx=8).grid(row=r, column=0, sticky='nsew', pady=3)
        for j in range(self.current_t):
            actual = tuple(int(x) for x in self.maze.coords[self.states[j]])
            # Path displayed here is the CURRENT prefix's best sequence.
            # On a later scan earlier cells can be retrospectively revised.
            vpath = self.analysis['viterbi_paths'][self.current_t - 1]
            predicted = tuple(int(x) for x in self.maze.coords[vpath[j]])
            match = int(actual == predicted)
            entries = (str(j + 1), str(actual), str(predicted), str(match))
            for r, value in enumerate(entries):
                bg = ('#205142' if match else '#613b46') if r == 3 else PANEL_ALT
                fg = ACCENT if r == 3 and match else (RED if r == 3 else TEXT)
                tk.Label(self.path_inner, text=value, bg=bg, fg=fg,
                         font=('Consolas', 10, 'bold' if r == 3 else 'normal'),
                         width=9, padx=4, pady=3).grid(row=r, column=j + 1, padx=1, pady=2)
        self.path_inner.update_idletasks()
        self.path_canvas.configure(scrollregion=self.path_canvas.bbox('all'))
        self.path_canvas.xview_moveto(1.0 if self.current_t > 12 else 0.0)

    def _draw_averages(self):
        left, right = self.avg_ax1, self.avg_ax2
        left.clear()
        right.clear()
        self._style_axis(left, '(a)  Localization error',
                         'Number of observations', 'Localization error')
        self._style_axis(right, '(b)  Viterbi path accuracy',
                         'Number of observations', 'Path accuracy')
        if self.result_data:
            for idx, (eps, data) in enumerate(sorted(self.result_data.items())):
                label = f'ε = {eps:.2f}'
                left.plot(data['t'], data['avg_error'], linestyle=EPS_STYLES[idx % 5],
                          color=EPS_COLORS[idx % 5], lw=2.0, label=label)
                right.plot(data['t'], data['avg_path_acc'], linestyle=EPS_STYLES[idx % 5],
                           color=EPS_COLORS[idx % 5], lw=2.0, label=label)
            max_t = max(len(entry['t']) for entry in self.result_data.values())
            self.avg_fig.suptitle(f'HMM LOCALIZATION  /  averaged over {self._result_n_runs} runs',
                                  color=TEXT, fontsize=15, fontweight='bold', y=0.97)
            for axis in (left, right):
                axis.legend(loc='best', fontsize=8, frameon=True,
                            facecolor=PANEL, edgecolor='#38566d', labelcolor=TEXT)
        else:
            max_t = N_STEPS
            self.avg_fig.suptitle('HMM LOCALIZATION  /  RUN EXPERIMENT TO SEE AVERAGES',
                                  color=TEXT, fontsize=14, y=0.97)
        if self.overlay_var.get() and self.current_t and self.analysis:
            tt = np.arange(1, self.current_t + 1)
            left.plot(tt, self.analysis['errors'][:self.current_t], color='#ffffff',
                      lw=1.1, alpha=0.65, label='Current single run')
            right.plot(tt, self.analysis['accuracies'][:self.current_t], color='#ffffff',
                       lw=1.1, alpha=0.65, label='Current single run')
        for axis in (left, right):
            axis.set_xlim(0, max_t)
        left.set_ylim(bottom=0)
        right.set_ylim(0, 1.04)
        self.avg_canvas.draw_idle()

    def _start_experiments(self):
        if self.worker and self.worker.is_alive():
            self.notebook.select(self.tab_averaged)
            return
        try:
            steps, runs, seed = self._parameters()
        except ValueError as exc:
            messagebox.showerror('Invalid setting', str(exc))
            return
        self.notebook.select(self.tab_averaged)
        self.progress_var.set(0)
        self.cancel_event = threading.Event()
        self.run_all_btn.configure(state='disabled')
        self.cancel_btn.configure(state='normal')
        self.average_label.set(f'Computing {runs} independent paths × {len(EPS_VALUES)} ε values × {steps} scans…')
        self.status_var.set('Monte-Carlo computing in background. GUI remains interactive.')
        self._result_n_runs = runs
        # Capture selected maze and inputs: a GUI change cannot corrupt the worker.
        working_maze = self.maze
        def compute():
            def report(done, total):
                if done == total or done % max(1, total // 100) == 0:
                    self.events.put(('progress', done / total * 100, done, total))
            try:
                data = monte_carlo(EPS_VALUES, runs, steps, seed, working_maze,
                                   progress=report, cancel_event=self.cancel_event)
                self.events.put(('done', data, working_maze, runs))
            except ExperimentCancelled:
                self.events.put(('cancelled',))
            except Exception as exc:
                self.events.put(('error', str(exc)))
        self.worker = threading.Thread(target=compute, daemon=True, name='HMMMonteCarlo')
        self.worker.start()

    def _cancel_experiments(self):
        if self.cancel_event:
            self.cancel_event.set()
            self.status_var.set('Cancellation requested. Waiting for current numeric step…')

    def _poll_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == 'progress':
                    _tag, val, done, total = event
                    self.progress_var.set(val)
                    self.average_label.set(f'Progress: {done}/{total} scan batches  ({val:.0f}%)')
                elif event[0] == 'done':
                    _tag, data, working_maze, runs = event
                    self.run_all_btn.configure(state='normal')
                    self.cancel_btn.configure(state='disabled')
                    if self.maze is working_maze:
                        self.result_data = data
                        self._result_n_runs = runs
                        self._draw_averages()
                        self.progress_var.set(100)
                        self.average_label.set(f'Completed: {runs} runs per ε, '
                                               f'{len(EPS_VALUES)} error levels, '
                                               f'{len(next(iter(data.values()))["t"])} observations.')
                        self.status_var.set('Experiment complete. Save PNG or export the raw averages as CSV.')
                    else:
                        self.average_label.set('Results discarded because the maze changed during computation.')
                elif event[0] == 'cancelled':
                    self.run_all_btn.configure(state='normal')
                    self.cancel_btn.configure(state='disabled')
                    self.average_label.set('Cancelled. Previous averaged curves were retained.')
                    self.status_var.set('Experiment cancelled.')
                elif event[0] == 'error':
                    self.run_all_btn.configure(state='normal')
                    self.cancel_btn.configure(state='disabled')
                    self.status_var.set('Experiment failed.')
                    messagebox.showerror('Monte-Carlo error', event[1])
        except queue.Empty:
            pass
        self.after(80, self._poll_events)

    def _save_png(self):
        if not self.result_data:
            messagebox.showinfo('Nothing to save', 'Run the Monte-Carlo experiment first.')
            return
        filename = filedialog.asksaveasfilename(title='Save AIMA-style curves',
                                                defaultextension='.png',
                                                filetypes=[('PNG image','*.png')],
                                                initialfile='hmm_figure_15_8.png')
        if filename:
            self.avg_fig.savefig(filename, dpi=220, facecolor=self.avg_fig.get_facecolor())
            self.status_var.set(f'Saved figure: {filename}')

    def _export_csv(self):
        if not self.result_data:
            messagebox.showinfo('Nothing to export', 'Run the Monte-Carlo experiment first.')
            return
        filename = filedialog.asksaveasfilename(title='Export averaged data',
                                                defaultextension='.csv',
                                                filetypes=[('CSV file','*.csv')],
                                                initialfile='hmm_monte_carlo.csv')
        if filename:
            with open(filename, 'w', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle)
                writer.writerow(['eps', 't', 'avg_error', 'avg_path_acc'])
                for eps, data in sorted(self.result_data.items()):
                    for t, error, acc in zip(data['t'], data['avg_error'], data['avg_path_acc']):
                        writer.writerow([f'{eps:.2f}', int(t), f'{error:.8f}', f'{acc:.8f}'])
            self.status_var.set(f'Saved CSV: {filename}')

    def _sensor_click(self, event):
        if event.inaxes is not self.sensor_ax or event.xdata is None or event.ydata is None:
            return
        col, row = round(event.xdata), round(event.ydata)
        idx = self.maze.cell_index(row, col)
        if idx is not None:
            self.selected_cell = idx
            self._refresh_sensor()

    def _refresh_sensor(self):
        if not hasattr(self, 'sensor_ax'):
            return
        eps = self.eps
        O = build_sensor_vectors(self.maze, eps)
        idx = self.selected_cell
        real = self.maze.true_bits[idx]
        code_str = self.observation_var.get()
        code = int(code_str, 2)
        row, col = self.maze.coords[idx]
        self.sensor_caption_var.set(f'CELL ({row},{col})  ·  TRUE [N,E,W,S] = {bits_string(real)}')
        for iid in self.sensor_table.get_children():
            self.sensor_table.delete(iid)
        for e, bits in enumerate(ALL_OBSERVATIONS):
            d = int(np.count_nonzero(bits != real))
            formula = f'(1−ε)^{4-d} ε^{d}'
            self.sensor_table.insert('', 'end', values=(bits_string(bits), d, formula,
                                                        f'{O[e, idx]:.8f}'),
                                     tags=('exact' if d == 0 else 'other',))
        self.sensor_ax.clear()
        self.sensor_cax.clear()
        image = self._render_grid(self.sensor_ax, O[code],
                                  title=f'SENSOR LIKELIHOOD  P(e={code_str} | X)',
                                  vmin=0, vmax=max(float(O[code].max()), 0.05), cmap='YlOrBr')
        cb = self.sensor_fig.colorbar(image, cax=self.sensor_cax)
        cb.set_label('P(e | X)', color=MUTED)
        cb.ax.tick_params(colors=MUTED, labelsize=8)
        cb.outline.set_edgecolor('#40566c')
        self.sensor_ax.add_patch(Rectangle((col - .46, row - .46), .92, .92,
                                           fill=False, edgecolor='#f0f8ff', linewidth=2.8))
        self.sensor_ax.scatter(col, row, marker='*', s=170, color='#fff9f0',
                               edgecolors='#d34b29', linewidth=0.7, zorder=10)
        self.sensor_ax.text(0.02, -0.32, 'Click any white/non-wall cell to inspect all 16 observations.',
                            transform=self.sensor_ax.transAxes, color=TEXT, fontsize=9)
        self.sensor_canvas.draw_idle()

    def _close(self):
        self._stop_play()
        if self.cancel_event:
            self.cancel_event.set()
        self.destroy()
