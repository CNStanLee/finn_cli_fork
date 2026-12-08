# FINN+ docker-less environment. Usage:  source /mnt/data6/finn_plus_work/env.sh
# Xilinx tools first, the project virtualenv last so its python/cmake win on PATH.
source /tools/Xilinx/Vivado/2022.2/settings64.sh
source /tools/Xilinx/Vitis_HLS/2022.2/settings64.sh
source /tools/Xilinx/Vitis/2022.2/settings64.sh
source /mnt/data6/prj/finn_cli_fork/.venv/bin/activate
# Keep temporary files off the (small) root partition.
export TMPDIR=/mnt/data6/finn_plus_work/tmp
# Keep the pre-commit hook environments on the data disk as well.
export PRE_COMMIT_HOME=/mnt/data6/finn_plus_work/pre-commit-cache
