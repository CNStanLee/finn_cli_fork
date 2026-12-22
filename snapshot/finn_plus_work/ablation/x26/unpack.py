"""unpack.py FOLDER: FOLDER.tar.zst -> FOLDER; unpack.py -d FOLDER: remove the unpacked copy again, only if the archive equals it."""
import os, shutil, subprocess, sys
d = os.path.realpath(sys.argv[-1]); a = d + ".tar.zst"; p, b = os.path.split(d)
assert d.startswith("/mnt/data6/finn_plus_work/ladder/x24/") and b == "tmp" and os.path.exists(a)
if sys.argv[1] == "-d":
    c = subprocess.run(["tar", "-I", "zstd", "--compare", "-f", a, "-C", p], capture_output=True, text=True)
    if c.returncode or c.stdout.strip(): sys.exit("differs, kept: " + c.stdout[:200])
    shutil.rmtree(d)
else:
    assert not os.path.exists(d); subprocess.run(["tar", "-I", "zstd", "-xf", a, "-C", p], check=True)
