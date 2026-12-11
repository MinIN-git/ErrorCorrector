# Scripts run headless: a GUI backend (TkAgg) breaks when figures are garbage-collected
# outside the main thread ("main thread is not in main loop"). Runs before any pyplot import.
import matplotlib

matplotlib.use("Agg")
