"""Regenerate every EDA figure and the interpreted statistics file."""
from src.train_all import prepare
from src import eda

if __name__ == "__main__":
    ctx = prepare()
    res = eda.run(ctx)
    print(f"wrote {len(res.figures)} figures to reports/figures")
    for f in res.figures:
        print(" -", f.filename, "|", f.title)
