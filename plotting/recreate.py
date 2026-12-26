"""Recreate both vector figures using the original Matplotlib programs."""
import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="A new output directory")
    output=parser.parse_args().output.resolve()
    root=Path(__file__).resolve().parent
    output.mkdir(parents=True,exist_ok=False)
    renderer=output/"make_displays.py"
    shutil.copy2(root/"original_code/make_displays.py",renderer)
    subprocess.run([sys.executable,"-B",str(renderer),str(root/"r2")],check=True)
    spec=importlib.util.spec_from_file_location("plot_boundaries",root/"original_code/plot_boundaries.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.plot(root/"r3",output/"matched_boundaries.pdf")

if __name__=="__main__":
    main()
