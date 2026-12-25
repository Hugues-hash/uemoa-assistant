# Runs the inflation backtest once and saves the results the app shows (so the app opens instantly)
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.data import load_cpi, DATA
from core.forecast import prepare, backtest, final_forecast

t0 = time.time()
head, food = prepare(load_cpi())
bt = backtest(head, food)
bt.to_csv(DATA / "backtest.csv", index=False)
fc = final_forecast(head, food, bt)
fc.to_csv(DATA / "previsions.csv", index=False)
print(len(bt), "backtest rows,", len(fc), "forecast rows in", round(time.time() - t0), "s")
