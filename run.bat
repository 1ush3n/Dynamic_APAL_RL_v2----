@echo off
call conda activate rag_env
python utils\generate_random_dataset.py --num_samples 10 --min_length 200 --max_length 500 > gen_log.txt 2>&1
echo Done.
