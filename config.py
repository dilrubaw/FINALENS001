# ============================================================
#  CONFIGURATION — TDTL Algorithms
#  Tüm parametreler merkezi olarak burada tanimlanir.
#  DOCX güncellenince buradaki değerler değiştirilir.
# ============================================================

# --- Ortak (her iki algoritma için) ---
NUM_RESTARTS = 1
Q_MULTIPLIER = 2.0

# --- Dizinler ---
DATA_DIR_NAME = "singlecenter"
BASELINE_DIR_NAME = "baseline"
OUTPUT_DIR_NAME = "results"

# --- Hybrid IG-SA (tdtl_solver.py) ---
MAX_ITERATIONS = 300
INITIAL_TEMPERATURE = 10.0
COOLING_RATE = 0.995
ADAPTIVE_WEIGHT_INTERVAL = 50
RESTART_NO_IMPROVE = 20
RESTART_T_FACTOR = 2.0
ADAPTIVE_COOLING_TRIGGER = 30
ADAPTIVE_COOLING_BOOST = 0.004
ADAPTIVE_COOLING_MAX_BETA = 0.9995
MIN_OP_WEIGHT = 0.05

# --- Paper IG-SA (paper_singlecenter.py) ---
PAPER_MAX_NO_IMPROVE = 50
PAPER_TIME_LIMIT = 30
PAPER_SA_ALPHA = 0.995
PAPER_SA_THETA = 1.0
