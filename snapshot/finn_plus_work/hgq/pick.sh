#!/bin/bash
# usage: pick.sh RUN OUT.keras [PATTERN]  : copy a complete checkpoint of a running training (they come and go)
cd /mnt/data6/finn_plus_work/hgq
for try in $(seq 1 30); do
  f=$(ls -t runs/$1/${3:-*}.keras 2>/dev/null | sed -n 2p)
  [ -z "$f" ] && { sleep 1; continue; }
  cp "$f" "$2.tmp" 2>/dev/null || continue
  if python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); sys.exit(0 if z.testzip() is None and 'model.weights.h5' in z.namelist() else 1)" "$2.tmp" 2>/dev/null; then
    mv "$2.tmp" "$2"; echo "picked $(basename $f)"; exit 0
  fi
done
echo "no complete checkpoint"; exit 1
