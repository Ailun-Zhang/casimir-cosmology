"""Copy the input tables of Figs. 1 and 2 from results/ into ./data (with SHA-256 in data/SOURCES_fig1.json), so
that the figure scripts read only files in this folder, as the figure scripts of the code release do.
Usage: python -I -B prepare_data_fig1.py
"""
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
DST = HERE / "data"
FILES = {  # source under results/ -> name read by fig_prl_fig1_story.py
    "C170/S2/C170_S2_potential_lam-0.012.csv": "C170_potential_kappa_lam-0.012.csv",
    "C170/S2/C170_S2_summary.json": "C170_S2_summary.json",
    "E4/E4_Nstar_boxes.csv": "E4_Nstar_boxes.csv",
    "E4/E4_race_panel.csv": "E4_race_panel.csv",
    "E4/E4_later_start.csv": "E4_later_start.csv",
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    DST.mkdir(exist_ok=True)
    src_map = {}
    for rel, name in FILES.items():
        src = RES / rel
        shutil.copy2(src, DST / name)
        src_map[name] = {"source": f"results/{rel}", "sha256": sha(src)}
        print("copied", rel, "->", name)
    (DST / "SOURCES_fig1.json").write_text(json.dumps(src_map, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
