# Comparison with other libraries

Programs and measurements behind the page
[Comparison with other libraries](https://fchavelli.github.io/tsseg/library_comparison.html).

```bash
python -m venv env
env/bin/pip install -r requirements.txt
env/bin/pip install "tsseg @ git+https://github.com/fchavelli/tsseg@d9f9f12" --no-deps
cp -r results rerun && rm rerun/*.jsonl
mkdir cache
env/bin/python run.py env/bin/python rerun/timings.jsonl cache 2   # about 45 minutes, on core 2
env/bin/python online.py rerun/online.jsonl 2 3                    # about 5 minutes
env/bin/python parity.py rerun/parity.json 40                      # about 3 minutes
env/bin/python summarize.py rerun
```

`run.py` and `online.py` pin the work to one core with `taskset` (Linux). The published
results used commit `d9f9f12`.

| File | Content |
|---|---|
| `tasks.py` | the matched tasks: data, settings and calls of each library |
| `worker.py`, `run.py` | one measurement in one process; all the measurements |
| `parity.py` | same change points on random problems |
| `online.py` | points per second of the online detectors |
| `summarize.py` | the tables of the page |
| `results/timings.jsonl` | every measurement, with the change points found |
| `results/summary.csv` | first use, first call, next calls and memory, per library |
