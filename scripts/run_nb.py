"""Поячеечный исполнитель Jupyter-ноутбуков с сохранением прогресса.

Зачем свой исполнитель вместо `jupyter nbconvert --execute`:

* `nbconvert` пишет файл только в самом конце. Если обучение длинное и
  процесс прерывается, вся работа теряется.
* Здесь ноутбук сохраняется **после каждой ячейки**, а в
  `labs/results/exec_log.jsonl` пишется время выполнения каждой ячейки.
  Это позволяет видеть, какая ячейка тормозит, и продолжать с места
  обрыва.

Использование:
    python scripts/run_nb.py labs/notebooks/05_boosting.ipynb [--timeout 1200]
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_output
from jupyter_client.manager import KernelManager


def run(path: Path, timeout: float, only_missing: bool) -> int:
    nb = nbformat.read(path, as_version=4)
    nb.metadata.setdefault("kernelspec", {"name": "python3", "display_name": "Python 3",
                                          "language": "python"})

    km = KernelManager(kernel_name="python3")
    km.start_kernel()
    kc = km.client()
    kc.start_channels()
    try:
        kc.wait_for_ready(timeout=60)
    except RuntimeError:
        print("ядро не поднялось", file=sys.stderr)
        return 1

    log_path = Path(__file__).resolve().parents[1] / "labs" / "results" / "exec_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    print(f"ячеек с кодом: {len(code_cells)}", flush=True)

    total_start = time.time()
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        if only_missing and cell.get("execution_count"):
            continue

        src = cell.source
        if not src.strip():
            continue

        print(f"\n=== ячейка {idx} ({len(src)} симв.) ===", flush=True)
        t0 = time.time()
        msg_id = kc.execute(src)

        outputs = []
        failed = False
        deadline = t0 + timeout
        while True:
            if time.time() > deadline:
                print(f"ТАЙМАУТ на ячейке {idx}", file=sys.stderr)
                km.interrupt_kernel()
                failed = True
                break
            try:
                msg = kc.get_iopub_msg(timeout=1)
            except queue.Empty:
                continue
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            mtype = msg["msg_type"]
            content = msg["content"]
            if mtype == "status" and content.get("execution_state") == "idle":
                break
            if mtype == "stream":
                outputs.append(new_output("stream", name=content["name"],
                                          text=content["text"]))
                if content["name"] == "stdout":
                    sys.stdout.write(content["text"])
                    sys.stdout.flush()
            elif mtype in ("display_data", "execute_result"):
                data = content.get("data", {})
                if mtype == "execute_result":
                    outputs.append(new_output("execute_result",
                                              data=data,
                                              metadata=content.get("metadata", {}),
                                              execution_count=content.get("execution_count")))
                else:
                    outputs.append(new_output("display_data", data=data,
                                              metadata=content.get("metadata", {})))
            elif mtype == "error":
                failed = True
                outputs.append(new_output("error", ename=content.get("ename"),
                                          evalue=content.get("evalue"),
                                          traceback=content.get("traceback", [])))
                print("\n".join(content.get("traceback", [])), file=sys.stderr)

        elapsed = time.time() - t0
        cell.outputs = outputs
        cell.execution_count = idx + 1
        nbformat.write(nb, path)

        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"notebook": path.name, "cell": idx,
                                 "seconds": round(elapsed, 2),
                                 "failed": failed}) + "\n")

        print(f"--- {elapsed:.1f}s{'  ОШИБКА' if failed else ''}", flush=True)
        if failed:
            kc.stop_channels()
            km.shutdown_kernel(now=True)
            return 1

    kc.stop_channels()
    km.shutdown_kernel(now=True)
    print(f"\nвсего: {(time.time() - total_start) / 60:.1f} мин", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="+")
    ap.add_argument("--timeout", type=float, default=1800, help="таймаут одной ячейки, с")
    ap.add_argument("--only-missing", action="store_true",
                    help="не перезапускать уже выполненные ячейки")
    args = ap.parse_args()
    rc = 0
    for nb_path in args.notebooks:
        p = Path(nb_path).resolve()
        print(f"\n########## {p.name} ##########", flush=True)
        rc = run(p, args.timeout, args.only_missing)
        if rc:
            break
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
