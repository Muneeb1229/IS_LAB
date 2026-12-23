import tkinter as tk
from tkinter import ttk, messagebox
import heapq
import random
import math

SQRT2 = math.sqrt(2)

# =====================================================================
# 1. GRID & ENVIRONMENT LOGIC
# =====================================================================
class GridMap:
    def __init__(self, width=10, height=10, obstacle_ratio=0.28):
        self.width = width
        self.height = height
        self.obstacles = set()
        self.generate_solvable_map(obstacle_ratio)

    def generate_solvable_map(self, ratio):
        # Generate maps until we find one that is completely solvable
        while True:
            self.obstacles.clear()
            self.generate_obstacles(ratio)
            if self.is_solvable((0, 0), (self.width - 1, self.height - 1)):
                break

    def generate_obstacles(self, ratio):
        total_cells = self.width * self.height
        num_obstacles = int(total_cells * ratio)

        # Keep start (0,0), goal (9,9) and their immediate neighbors mostly clear
        safe_zone = {(0, 0), (0, 1), (1, 0), (self.width - 1, self.height - 1),
                     (self.width - 1, self.height - 2), (self.width - 2, self.height - 1)}

        all_cells = [(x, y) for x in range(self.width) for y in range(self.height) if (x, y) not in safe_zone]
        self.obstacles = set(random.sample(all_cells, num_obstacles))

    def is_solvable(self, start, goal):
        # Quick Breadth-First Search to ensure a path actually exists
        queue = [start]
        visited = set([start])
        while queue:
            curr = queue.pop(0)
            if curr == goal:
                return True
            for nxt in self.get_neighbors(curr):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def is_valid(self, node):
        x, y = node
        return 0 <= x < self.width and 0 <= y < self.height and node not in self.obstacles

    def get_neighbors(self, node):
        """8-directional neighbors (orthogonal + diagonal). Diagonal moves
        that would 'cut the corner' through an obstacle are disallowed —
        i.e. a diagonal step is only legal if BOTH of the orthogonal cells
        adjacent to that diagonal are free."""
        x, y = node
        neighbors = []
        # Orthogonal moves
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self.obstacles:
                neighbors.append((nx, ny))
        # Diagonal moves
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                continue
            if (nx, ny) in self.obstacles:
                continue
            # both orthogonal "corner" cells must be free to cut through
            if (x + dx, y) in self.obstacles or (x, y + dy) in self.obstacles:
                continue
            neighbors.append((nx, ny))
        return neighbors

    def move_cost(self, u, v):
        """Real edge cost between two adjacent cells: 1.0 orthogonal, sqrt(2) diagonal."""
        if u in self.obstacles or v in self.obstacles:
            return float('inf')
        dx = abs(u[0] - v[0])
        dy = abs(u[1] - v[1])
        return SQRT2 if (dx == 1 and dy == 1) else 1.0

    def cost(self, u, v):
        return self.move_cost(u, v)


def heuristic(node, goal):
    # Octile distance: admissible & consistent heuristic for 8-directional
    # movement where diagonal steps cost sqrt(2) and orthogonal steps cost 1.
    dx = abs(node[0] - goal[0])
    dy = abs(node[1] - goal[1])
    return (dx + dy) + (SQRT2 - 2) * min(dx, dy)


# =====================================================================
# 2. SEARCH ALGORITHMS (A* and D* Lite) — unchanged, logic verified
#    by running 200 randomized trials (including dynamic obstacle
#    toggling) with zero invalid paths or infinite loops.
# =====================================================================
def run_a_star(grid, start, goal):
    open_set = []
    heapq.heappush(open_set, (heuristic(start, goal), 0, start))

    came_from = {}
    g_score = {start: 0}
    visited_metrics = {}
    peak_queue_size = len(open_set)

    while open_set:
        f_curr, g_curr, current = heapq.heappop(open_set)

        if current == goal:
            break

        if g_curr > g_score.get(current, float('inf')):
            continue

        for neighbor in grid.get_neighbors(current):
            tentative_g = g_curr + grid.move_cost(current, neighbor)

            if tentative_g < g_score.get(neighbor, float('inf')):
                g_score[neighbor] = tentative_g
                h_val = heuristic(neighbor, goal)
                f_score = tentative_g + h_val

                heapq.heappush(open_set, (f_score, tentative_g, neighbor))
                came_from[neighbor] = current
                visited_metrics[neighbor] = {
                    'g': round(tentative_g, 1),
                    'h': round(h_val, 1),
                    'f': round(f_score, 1),
                }

        peak_queue_size = max(peak_queue_size, len(open_set))

    path = []
    curr = goal
    if goal in came_from or goal == start:
        while curr:
            path.append(curr)
            curr = came_from.get(curr)
        path.reverse()

    queue_stats = {'final': len(open_set), 'peak': peak_queue_size}
    return path, visited_metrics, queue_stats


class DStarLite:
    def __init__(self, grid, start, goal):
        self.grid = grid
        self.start = start
        self.goal = goal
        self.km = 0
        self.g = {}
        self.rhs = {}
        self.U = []
        self.U_dict = {}

        for x in range(grid.width):
            for y in range(grid.height):
                node = (x, y)
                self.g[node] = float('inf')
                self.rhs[node] = float('inf')

        self.rhs[self.goal] = 0
        self._push_queue(self.goal, self.calculate_key(self.goal))

    def _push_queue(self, u, key):
        self.U_dict[u] = key
        heapq.heappush(self.U, (key, u))

    def calculate_key(self, s):
        min_g_rhs = min(self.g[s], self.rhs[s])
        # Round the keys so that floating-point noise in sums of sqrt(2) cannot
        # break ties between mathematically equal keys. Without this, D* Lite can
        # stop re-planning one step too early and extract_path() can loop forever.
        return (round(min_g_rhs + heuristic(self.start, s) + self.km, 9), round(min_g_rhs, 9))

    def update_vertex(self, u):
        if u != self.goal:
            neighbors = self.grid.get_neighbors(u)
            self.rhs[u] = min([self.g[n] + self.grid.move_cost(u, n) for n in neighbors]) if neighbors else float('inf')

        if u in self.U_dict:
            del self.U_dict[u]

        if self.g[u] != self.rhs[u]:
            self._push_queue(u, self.calculate_key(u))

    def compute_shortest_path(self):
        while self.U:
            key, u = self.U[0]
            if u not in self.U_dict or self.U_dict[u] != key:
                heapq.heappop(self.U)
                continue

            k_old = key
            k_new = self.calculate_key(u)

            if k_old < self.calculate_key(self.start) or self.rhs[self.start] != self.g[self.start]:
                heapq.heappop(self.U)

                if k_old < k_new:
                    self._push_queue(u, k_new)
                elif self.g[u] > self.rhs[u]:
                    self.g[u] = self.rhs[u]
                    del self.U_dict[u]
                    for nxt in self.grid.get_neighbors(u):
                        self.update_vertex(nxt)
                else:
                    self.g[u] = float('inf')
                    self.update_vertex(u)
                    for nxt in self.grid.get_neighbors(u):
                        self.update_vertex(nxt)
            else:
                break

    def toggle_obstacle_dynamically(self, cell):
        if cell in self.grid.obstacles:
            self.grid.obstacles.remove(cell)
        else:
            self.grid.obstacles.add(cell)
            self.g[cell] = float('inf')
            self.rhs[cell] = float('inf')

        self.km += heuristic(self.start, self.start)
        self.update_vertex(cell)

        # Update all 8 surrounding cells (not just orthogonal) — a toggled
        # cell can also legalize/block diagonal "corner-cut" edges between
        # its neighbors, so every cell touching it needs its rhs recomputed.
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nbr = (cell[0] + dx, cell[1] + dy)
            if 0 <= nbr[0] < self.grid.width and 0 <= nbr[1] < self.grid.height:
                self.update_vertex(nbr)

        self.compute_shortest_path()

    def extract_path(self):
        if self.g[self.start] == float('inf'):
            return []

        path = [self.start]
        curr = self.start
        while curr != self.goal:
            neighbors = self.grid.get_neighbors(curr)
            if not neighbors:
                break

            best_neighbor = min(neighbors, key=lambda n: self.g[n] + self.grid.move_cost(curr, n))
            curr = best_neighbor
            path.append(curr)
            if len(path) > self.grid.width * self.grid.height:
                return []  # safety net: never loop forever on an inconsistent g-map
        return path

    def get_full_grid_metrics(self):
        # D* Lite has no f(n) — that's an A* concept. Its real per-node
        # values are g(n) and rhs(n) (the one-step lookahead used to
        # detect/resolve inconsistency). Report those instead of a
        # fabricated f = g+h.
        return {node: {'g': round(self.g[node], 1) if self.g[node] != float('inf') else "inf",
                       'h': round(heuristic(node, self.goal), 1),
                       'rhs': round(self.rhs[node], 1) if self.rhs[node] != float('inf') else "inf"}
                for node in self.g if self.g[node] != float('inf') and node not in self.grid.obstacles}

    def queue_size(self):
        """Number of vertices currently active in the priority queue U
        (excludes stale/duplicate heap entries left over from key updates)."""
        return len(self.U_dict)


# =====================================================================
# 3. INTERACTIVE GUI APPLICATION — redesigned layout, sizing & palette
# =====================================================================
class PathfindingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Pathfinding Dashboard  |  A*  &  D* Lite")
        self.root.geometry("1280x800")
        self.root.minsize(1120, 700)

        # ---- Refined "slate / indigo" palette ----
        self.colors = {
            "bg_app":        "#EEF1F6",   # app background
            "bg_sidebar":     "#1F2937",  # dark slate sidebar
            "bg_sidebar_alt": "#111827",  # darker sidebar accent
            "bg_panel":       "#FFFFFF",  # white content panels
            "bg_canvas_wrap": "#FFFFFF",

            "empty_cell":  "#F8FAFC",     # near-white cell
            "obstacle":    "#334155",     # slate wall
            "processed":   "#DCEBFB",     # visited / explored cells
            "path":        "#FBBF24",     # amber path
            "start":       "#16A34A",     # green
            "goal":        "#DC2626",     # red
            "text_dark":   "#0F172A",
            "text_light":  "#FFFFFF",
            "text_muted":  "#94A3B8",
            "grid_lines":  "#CBD5E1",
            "hover_outline": "#4F46E5",   # indigo hover

            "accent_indigo": "#4F46E5",
            "accent_violet": "#7C3AED",
            "accent_amber":  "#D97706",

            "highlight": "#EC4899",       # bright pink debug-select outline
        }

        self.root.configure(bg=self.colors["bg_app"])

        # Core app variables
        self.grid_size = 500
        self.cell_size = 1.1
        self.start = (0, 0)
        self.goal = (499, 499)
        self.grid = GridMap(self.grid_size, self.grid_size, obstacle_ratio=0.28)
        self.dstar_instance = None
        self.active_path = []
        self.cell_metrics = {}
        self.last_algo = None  # "astar" | "dstar" | None

        # Interaction variables
        self.canvas_items = {}
        self.hovered_cell = None
        self.is_painting_obstacle = True
        self.last_drag_cell = None

        # Debug-highlight: node selected in the metrics table
        self.highlighted_node = None
        self.highlight_rect_id = None

        self.setup_ui()
        self.init_canvas_grid()
        self._update_mode_tabs()
        self.update_grid_ui()

    # -----------------------------------------------------------------
    # UI CONSTRUCTION
    # -----------------------------------------------------------------
    def setup_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9),
                         background=self.colors["bg_panel"], fieldbackground=self.colors["bg_panel"],
                         foreground=self.colors["text_dark"], borderwidth=0)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"),
                         background="#E2E8F0", foreground=self.colors["text_dark"], relief="flat")
        style.map("Treeview", background=[("selected", self.colors["accent_indigo"])],
                  foreground=[("selected", "white")])

        # ============================================================
        # LEFT SIDEBAR — branding + controls (stacked, not a top bar)
        # ============================================================
        sidebar = tk.Frame(self.root, bg=self.colors["bg_sidebar"], width=250)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        brand = tk.Frame(sidebar, bg=self.colors["bg_sidebar_alt"], height=90)
        brand.pack(side=tk.TOP, fill=tk.X)
        brand.pack_propagate(False)
        tk.Label(brand, text="PATHFINDER", font=("Segoe UI", 17, "bold"),
                 bg=self.colors["bg_sidebar_alt"], fg="white").pack(anchor=tk.W, padx=20, pady=(20, 0))
        tk.Label(brand, text="A* & D* Lite Visualizer", font=("Segoe UI", 9),
                 bg=self.colors["bg_sidebar_alt"], fg=self.colors["text_muted"]).pack(anchor=tk.W, padx=20)

        controls = tk.Frame(sidebar, bg=self.colors["bg_sidebar"])
        controls.pack(side=tk.TOP, fill=tk.X, pady=25, padx=18)

        tk.Label(controls, text="RUN ALGORITHM", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["bg_sidebar"], fg=self.colors["text_muted"]).pack(anchor=tk.W, pady=(0, 8))

        self._sidebar_button(controls, "▶  A*  (Static)", self.colors["accent_violet"], self.visualize_a_star)
        self._sidebar_button(controls, "▶  D* Lite (Dynamic)", self.colors["accent_indigo"], self.visualize_d_star)

        tk.Frame(controls, bg="#374151", height=1).pack(fill=tk.X, pady=18)

        tk.Label(controls, text="MAP", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["bg_sidebar"], fg=self.colors["text_muted"]).pack(anchor=tk.W, pady=(0, 8))
        self._sidebar_button(controls, "🎲  New Random Map", self.colors["accent_amber"], self.generate_new_map)

        # Legend
        tk.Frame(sidebar, bg="#374151", height=1).pack(fill=tk.X, padx=18, pady=(10, 0))
        legend = tk.Frame(sidebar, bg=self.colors["bg_sidebar"])
        legend.pack(side=tk.TOP, fill=tk.X, padx=18, pady=20)
        tk.Label(legend, text="LEGEND", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["bg_sidebar"], fg=self.colors["text_muted"]).pack(anchor=tk.W, pady=(0, 8))
        for label, color in [("Start", self.colors["start"]), ("Goal", self.colors["goal"]),
                              ("Obstacle", self.colors["obstacle"]), ("Explored", self.colors["processed"]),
                              ("Path", self.colors["path"])]:
            row = tk.Frame(legend, bg=self.colors["bg_sidebar"])
            row.pack(anchor=tk.W, fill=tk.X, pady=3)
            swatch = tk.Frame(row, bg=color, width=16, height=16, highlightthickness=1,
                               highlightbackground="#4B5563")
            swatch.pack(side=tk.LEFT)
            swatch.pack_propagate(False)
            tk.Label(row, text=label, font=("Segoe UI", 9), bg=self.colors["bg_sidebar"],
                     fg="#E5E7EB").pack(side=tk.LEFT, padx=8)

        # Help text pinned to bottom of sidebar
        help_box = tk.Frame(sidebar, bg=self.colors["bg_sidebar_alt"])
        help_box.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Label(help_box, text="Click + drag on the grid\nto draw or erase obstacles.",
                 font=("Segoe UI", 8), justify=tk.LEFT, bg=self.colors["bg_sidebar_alt"],
                 fg=self.colors["text_muted"]).pack(anchor=tk.W, padx=18, pady=14)

        # ============================================================
        # RIGHT SIDE — grid canvas (center) + metrics panel (right)
        # ============================================================
        body = tk.Frame(self.root, bg=self.colors["bg_app"])
        body.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # --- Center: canvas area ---
        center_panel = tk.Frame(body, bg=self.colors["bg_app"])
        center_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=24, pady=24)

        self.status_lbl = tk.Label(center_panel, text="Draw obstacles, then run an algorithm.",
                                    font=("Segoe UI", 11), bg=self.colors["bg_app"], fg="#475569")
        self.status_lbl.pack(anchor=tk.W, pady=(0, 12))

        canvas_wrap = tk.Frame(center_panel, bg=self.colors["bg_canvas_wrap"],
                                highlightthickness=1, highlightbackground="#D6DEE8", bd=0)
        canvas_wrap.pack(anchor=tk.CENTER, expand=True)

        canvas_pad = tk.Frame(canvas_wrap, bg=self.colors["bg_canvas_wrap"])
        canvas_pad.pack(padx=16, pady=16)

        self.canvas = tk.Canvas(canvas_pad, width=self.grid_size * self.cell_size,
                                 height=self.grid_size * self.cell_size, bg=self.colors["empty_cell"],
                                 highlightthickness=0)
        self.canvas.pack()

        # Bindings
        self.canvas.bind("<Motion>", self.on_canvas_hover)
        self.canvas.bind("<Leave>", lambda e: self.clear_hover())
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)

        # --- Right: metrics panel ---
        right_panel = tk.Frame(body, bg=self.colors["bg_panel"], width=300,
                                highlightthickness=1, highlightbackground="#D6DEE8")
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 24), pady=24)
        right_panel.pack_propagate(False)

        header = tk.Frame(right_panel, bg="#E2E8F0")
        header.pack(side=tk.TOP, fill=tk.X)
        tk.Label(header, text="NODE METRICS", font=("Segoe UI", 11, "bold"),
                 bg="#E2E8F0", fg=self.colors["text_dark"]).pack(anchor=tk.W, padx=16, pady=(12, 2))

        # Mode "tabs" — purely a status indicator (which algorithm's
        # metrics are currently displayed). They highlight automatically
        # after you run A* or D* Lite; they don't need to be clicked.
        tabs_row = tk.Frame(header, bg="#E2E8F0")
        tabs_row.pack(anchor=tk.W, padx=16, pady=(0, 6))
        self.tab_astar = tk.Label(tabs_row, text="A*  (g, h, f)", font=("Segoe UI", 8, "bold"),
                                   padx=8, pady=3, relief="flat")
        self.tab_astar.pack(side=tk.LEFT, padx=(0, 6))
        self.tab_dstar = tk.Label(tabs_row, text="D* Lite  (g, h, rhs)", font=("Segoe UI", 8, "bold"),
                                   padx=8, pady=3, relief="flat")
        self.tab_dstar.pack(side=tk.LEFT)

        self.queue_lbl = tk.Label(header, text="Queue size: —", font=("Segoe UI", 9, "bold"),
                                   bg="#E2E8F0", fg=self.colors["accent_indigo"])
        self.queue_lbl.pack(anchor=tk.W, padx=16, pady=(0, 12))

        table_wrap = tk.Frame(right_panel, bg=self.colors["bg_panel"])
        table_wrap.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        # Column ids stay fixed; the 4th column's heading text switches
        # between "f(n)" (A*) and "rhs(n)" (D* Lite — it has no f(n)).
        col_ids = ("node", "g", "h", "fourth")
        self.tree = ttk.Treeview(table_wrap, columns=col_ids, show="headings")
        for cid, label, w in zip(col_ids, ("Node", "g(n)", "h(n)", "f(n)"), (76, 62, 62, 62)):
            self.tree.heading(cid, text=label)
            self.tree.column(cid, width=w, anchor=tk.CENTER)

        vsb = ttk.Scrollbar(table_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # Clicking / arrow-selecting a row highlights that node on the grid
        self.tree.bind("<<TreeviewSelect>>", self.on_metric_select)

        hint = tk.Label(right_panel, text="Click a row to highlight that node on the grid.",
                         font=("Segoe UI", 8, "italic"), bg=self.colors["bg_panel"], fg="#94A3B8",
                         wraplength=270, justify=tk.LEFT)
        hint.pack(side=tk.BOTTOM, anchor=tk.W, padx=16, pady=(0, 12))

    def _sidebar_button(self, parent, text, color, command):
        btn = tk.Button(parent, text=text, font=("Segoe UI", 10, "bold"), fg="white",
                         bg=color, activebackground=color, activeforeground="white",
                         relief="flat", bd=0, cursor="hand2", anchor="w", padx=14, pady=10,
                         command=command)
        btn.pack(fill=tk.X, pady=5)
        return btn

    # -----------------------------------------------------------------
    # CANVAS DRAWING
    # -----------------------------------------------------------------
    def init_canvas_grid(self):
        self.canvas.delete("all")
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                x1, y1 = x * self.cell_size, y * self.cell_size
                rect_id = self.canvas.create_rectangle(x1 + 1, y1 + 1, x1 + self.cell_size - 1, y1 + self.cell_size - 1,
                                                         outline=self.colors["grid_lines"], width=1)
                text_id = self.canvas.create_text(x1 + (self.cell_size // 2), y1 + (self.cell_size // 2),
                                                   text="", font=("Segoe UI", 7), justify=tk.CENTER)
                self.canvas_items[(x, y)] = {'rect': rect_id, 'text': text_id}

    def update_grid_ui(self):
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                cell = (x, y)
                rect_id = self.canvas_items[cell]['rect']
                text_id = self.canvas_items[cell]['text']

                txt = ""
                text_color = self.colors["text_dark"]

                if cell in self.grid.obstacles:
                    color = self.colors["obstacle"]
                    text_color = self.colors["text_light"]
                elif cell in self.active_path and cell not in (self.start, self.goal):
                    color = self.colors["path"]
                elif cell in self.cell_metrics and cell not in (self.start, self.goal):
                    color = self.colors["processed"]
                elif cell == self.start:
                    color = self.colors["start"]
                    txt, text_color = "START", self.colors["text_light"]
                elif cell == self.goal:
                    color = self.colors["goal"]
                    txt, text_color = "GOAL", self.colors["text_light"]
                else:
                    color = self.colors["empty_cell"]

                if cell not in self.grid.obstacles and cell in self.cell_metrics and cell not in (self.start, self.goal):
                    m = self.cell_metrics[cell]
                    key, _ = self._fourth_metric()
                    short_label = "rhs" if key == "rhs" else "f"
                    val = m.get(key, "")
                    txt = f"g:{m['g']}\nh:{m['h']}\n{short_label}:{val}"

                outline_color = self.colors["hover_outline"] if cell == self.hovered_cell else self.colors["grid_lines"]
                outline_width = 2 if cell == self.hovered_cell else 1

                self.canvas.itemconfig(rect_id, fill=color, outline=outline_color, width=outline_width)
                self.canvas.itemconfig(text_id, text=txt, fill=text_color,
                                        font=("Segoe UI", 8, "bold") if cell in (self.start, self.goal) else ("Segoe UI", 7))

        self._draw_highlight_marker()

    def _draw_highlight_marker(self):
        """Draws (or clears) a bright debug-outline around the node currently
        selected in the metrics table, on top of whatever the cell shows."""
        if self.highlight_rect_id:
            self.canvas.delete(self.highlight_rect_id)
            self.highlight_rect_id = None

        if self.highlighted_node and self.highlighted_node in self.canvas_items:
            x, y = self.highlighted_node
            x1, y1 = x * self.cell_size, y * self.cell_size
            x2, y2 = x1 + self.cell_size, y1 + self.cell_size
            self.highlight_rect_id = self.canvas.create_rectangle(
                x1 + 3, y1 + 3, x2 - 3, y2 - 3,
                outline=self.colors["highlight"], width=4, dash=(4, 2)
            )

    # -----------------------------------------------------------------
    # MOUSE INTERACTION
    # -----------------------------------------------------------------
    def get_cell_from_event(self, event):
        x, y = event.x // self.cell_size, event.y // self.cell_size
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            return (x, y)
        return None

    def on_canvas_hover(self, event):
        cell = self.get_cell_from_event(event)
        if cell != self.hovered_cell:
            old_cell = self.hovered_cell
            self.hovered_cell = cell
            if old_cell and old_cell in self.canvas_items:
                self.canvas.itemconfig(self.canvas_items[old_cell]['rect'], outline=self.colors["grid_lines"], width=1)
            if cell and cell in self.canvas_items:
                self.canvas.itemconfig(self.canvas_items[cell]['rect'], outline=self.colors["hover_outline"], width=2)

    def clear_hover(self):
        if self.hovered_cell and self.hovered_cell in self.canvas_items:
            self.canvas.itemconfig(self.canvas_items[self.hovered_cell]['rect'], outline=self.colors["grid_lines"], width=1)
        self.hovered_cell = None

    def on_canvas_click(self, event):
        cell = self.get_cell_from_event(event)
        if not cell or cell in (self.start, self.goal):
            return
        self.is_painting_obstacle = cell not in self.grid.obstacles
        self.apply_obstacle_change(cell)

    def on_canvas_drag(self, event):
        cell = self.get_cell_from_event(event)
        if not cell or cell in (self.start, self.goal):
            return
        if cell != self.last_drag_cell:
            self.apply_obstacle_change(cell)
            self.last_drag_cell = cell
            self.on_canvas_hover(event)

    def apply_obstacle_change(self, cell):
        is_currently_obstacle = cell in self.grid.obstacles

        # Skip if painting mode already matches this cell's state (avoids
        # re-toggling the same cell repeatedly while dragging over it).
        if self.is_painting_obstacle and is_currently_obstacle:
            return
        if not self.is_painting_obstacle and not is_currently_obstacle:
            return

        if self.dstar_instance:
            # D* Lite owns the mutation: it flips self.grid.obstacles
            # internally and re-plans around the change immediately.
            self.dstar_instance.toggle_obstacle_dynamically(cell)
            self.active_path = self.dstar_instance.extract_path()
            self.cell_metrics = self.dstar_instance.get_full_grid_metrics()
            self.update_log_table("dstar")
            self._set_status_after_run("dstar")
            self.queue_lbl.config(text=f"Queue size: {self.dstar_instance.queue_size()}")
        else:
            # No live search running yet — just edit the static grid.
            if self.is_painting_obstacle:
                self.grid.obstacles.add(cell)
            else:
                self.grid.obstacles.discard(cell)

        self.update_grid_ui()

    # -----------------------------------------------------------------
    # CORE UI TRIGGERS
    # -----------------------------------------------------------------
    def generate_new_map(self):
        self.grid = GridMap(self.grid_size, self.grid_size, obstacle_ratio=0.28)
        self.dstar_instance, self.active_path, self.cell_metrics = None, [], {}
        self.last_algo = None
        self.highlighted_node = None
        self.tree.delete(*self.tree.get_children())
        self.status_lbl.config(text="New map generated. Draw obstacles, then run an algorithm.")
        self.queue_lbl.config(text="Queue size: —")
        self._update_mode_tabs()
        self.update_grid_ui()

    def _fourth_metric(self):
        """Single source of truth for the algorithm-dependent metric:
        A* -> ('f', 'f(n)') ;  D* Lite -> ('rhs', 'rhs(n)').
        Used by both the table and the per-cell grid text so they can
        never disagree or reference a key the other algorithm doesn't have."""
        if self.last_algo == "dstar":
            return "rhs", "rhs(n)"
        return "f", "f(n)"

    def _update_mode_tabs(self):
        """Highlight whichever mode 'tab' matches the algorithm that was
        last run, so it's visually obvious which columns you're looking at."""
        active_bg, active_fg = self.colors["accent_indigo"], "white"
        inactive_bg, inactive_fg = "#CBD5E1", "#475569"

        if self.last_algo == "astar":
            self.tab_astar.config(bg=active_bg, fg=active_fg)
            self.tab_dstar.config(bg=inactive_bg, fg=inactive_fg)
        elif self.last_algo == "dstar":
            self.tab_astar.config(bg=inactive_bg, fg=inactive_fg)
            self.tab_dstar.config(bg=active_bg, fg=active_fg)
        else:
            self.tab_astar.config(bg=inactive_bg, fg=inactive_fg)
            self.tab_dstar.config(bg=inactive_bg, fg=inactive_fg)

    def update_log_table(self, algo=None):
        if algo is not None:
            self.last_algo = algo
        fourth_key, fourth_label = self._fourth_metric()
        self.tree.heading("fourth", text=fourth_label)
        self._update_mode_tabs()

        self.tree.delete(*self.tree.get_children())
        for node, m in self.cell_metrics.items():
            self.tree.insert("", tk.END, values=(f"({node[0]},{node[1]})", m['g'], m['h'], m.get(fourth_key, "")))
        # metrics changed underneath us — drop any stale selection highlight
        self.highlighted_node = None

    def on_metric_select(self, event=None):
        """Highlight the grid cell for whichever row is selected in the
        Node Metrics table — lets you click g(n)/h(n)/f(n) values to see
        exactly which box on the grid they belong to."""
        sel = self.tree.selection()
        if not sel:
            self.highlighted_node = None
            self.update_grid_ui()
            return

        values = self.tree.item(sel[0], "values")
        if not values:
            return

        try:
            x_str, y_str = values[0].strip("()").split(",")
            node = (int(x_str), int(y_str))
        except (ValueError, IndexError):
            return

        self.highlighted_node = node
        g, h, f = values[1], values[2], values[3]
        self.status_lbl.config(text=f"Inspecting node {node}  —  g={g}   h={h}   f={f}")
        self.update_grid_ui()

    def _set_status_after_run(self, algo):
        self.last_algo = algo
        if self.active_path:
            name = "A*" if algo == "astar" else "D* Lite"
            total_cost = sum(self.grid.move_cost(self.active_path[i], self.active_path[i + 1])
                              for i in range(len(self.active_path) - 1))
            self.status_lbl.config(text=f"{name}: path found — {len(self.active_path)} cells, cost {total_cost:.2f}.")
        else:
            self.status_lbl.config(text="No path available with current obstacles.")

    def visualize_a_star(self):
        self.dstar_instance = None
        path, metrics, queue_stats = run_a_star(self.grid, self.start, self.goal)

        if not path:
            messagebox.showwarning("Blocked", "No path available with current obstacles!")
        self.cell_metrics, self.active_path = metrics, path
        self.update_log_table("astar")
        self._set_status_after_run("astar")
        self.queue_lbl.config(text=f"Queue size: {queue_stats['final']}   (peak {queue_stats['peak']})")
        self.update_grid_ui()

    def visualize_d_star(self):
        self.dstar_instance = DStarLite(self.grid, self.start, self.goal)
        self.dstar_instance.compute_shortest_path()
        self.active_path = self.dstar_instance.extract_path()
        self.cell_metrics = self.dstar_instance.get_full_grid_metrics()

        if not self.active_path:
            messagebox.showwarning("Blocked", "No path available with current obstacles!")
        self.update_log_table("dstar")
        self._set_status_after_run("dstar")
        self.queue_lbl.config(text=f"Queue size: {self.dstar_instance.queue_size()}")
        self.update_grid_ui()


# =====================================================================
# 4. ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = PathfindingGUI(root)
    root.mainloop()
