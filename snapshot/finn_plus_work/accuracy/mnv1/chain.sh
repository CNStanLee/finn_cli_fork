#!/bin/bash
# After the ImageNet validation split is verified (wait_and_fetch.sh): check the GPU interpreter against qonnx on
# real images, evaluate the dense and 1:4 FINN graphs of MobileNet-V1 on all 50k images, then fetch 30 training
# shards (only if a shard holds many classes, i.e. the shards are shuffled) for fine-tuning.
A=/mnt/data6/finn_plus_work/accuracy/mnv1
I=/mnt/data6/datasets/imagenet
D=/mnt/data6/prj/finn_cli_fork/models/mobilenetv1/mobilenetv1-w4a4_pre_post_tidy_opset-11.onnx
S=/mnt/data6/finn_plus_work/pareto/check/mobilenetv1_1of4.onnx
until grep -q VERIFIED $I/fetch.log 2>/dev/null; do grep -q -E "failed|exit" $I/fetch.log 2>/dev/null && exit 3; sleep 60; done
cd $A/runs
# 1. interpreter vs qonnx on 4 real images (CPU, FINN venv: qonnx + pyarrow from the separate directory)
PYTHONPATH=/mnt/data6/finn_plus_work/envs/fxt_extra_np2 nice -n 19 /mnt/data6/prj/finn_cli_fork/.venv/bin/python \
    $A/mnv1_eval.py $D $S --val $I/validation --n 0 --check 4 > check.log 2>&1 || { echo "check failed"; exit 4; }
# 2. all 50k images on the GPU
nice -n 19 /mnt/data6/finn_plus_work/envs/fxt/bin/python $A/mnv1_eval.py $D $S --val $I/validation --check 0 > eval.log 2>&1
# 3. training shards
mkdir -p $I/train
tok=$(cat $HOME/.cache/huggingface/token)
get() { curl -sfL -C - --retry 5 --speed-limit 100000 --speed-time 120 -H "Authorization: Bearer $tok" -o $I/train/$1 \
        https://huggingface.co/datasets/ILSVRC/imagenet-1k/resolve/main/data/$1; }
first=train-00000-of-00294.parquet
get $first
classes=$(/mnt/data6/finn_plus_work/envs/fxt/bin/python -c "import pyarrow.parquet as pq; print(len(set(pq.read_table('$I/train/$first', columns=['label']).column('label').to_pylist())))")
echo "classes in the first training shard: $classes" > train.log
[ "$classes" -gt 500 ] || { echo "shards look ordered by class, stop" >> train.log; exit 5; }
for k in $(seq 1 29); do get $(printf "train-%05d-of-00294.parquet" $k) || echo "failed $k" >> train.log; done
echo "TRAIN READY $(ls $I/train | wc -l) shards" >> train.log
