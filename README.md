# README

1. Place the WiDS 2025 files under `data/`, preserving the `TRAIN_NEW/` and `TEST/` folders; the notebook searches these folders automatically.
2. Install the pinned dependencies with `pip install -r requirements.txt`.
3. Open `run_all.ipynb` (rename the supplied `newfile.ipynb` if needed) and run every cell from a fresh kernel.
4. The notebook uses seed `42`; generated files are saved in `src/outputs/`, including `submission.csv`, `table1.csv`, `table2.csv`, figures, and `run_log.txt`.
5. For reproducibility, restart the kernel and run all cells three times; verify that the logged hold-out project scores match to three decimal places.
