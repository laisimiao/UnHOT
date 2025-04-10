#python tracking/train.py --script unhot --config base224_3datasets --save_dir ./output --mode single
python tracking/train.py --script unhot --config base224_3datasets --save_dir ./output --mode multiple --nproc_per_node 2

python tracking/train.py --script unhot --config base224_hot24 --save_dir ./output --mode multiple --nproc_per_node 2

python tracking/train.py --script unhot --config small224_3datasets --save_dir ./output --mode multiple --nproc_per_node 2

python tracking/train.py --script unhot --config small224_hot24 --save_dir ./output --mode multiple --nproc_per_node 2

python tracking/train.py --script unhot --config tiny224_3datasets --save_dir ./output --mode multiple --nproc_per_node 2

python tracking/train.py --script unhot --config tiny224_hot24 --save_dir ./output --mode multiple --nproc_per_node 2


