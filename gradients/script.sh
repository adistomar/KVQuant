model_path="/p/vast1/tomar1/.cache/huggingface/checkpoints/meta-llama/Llama-3.2-3B"
output_path="/p/vast1/tomar1/gradients/fisher_info/meta-llama/Llama-3.2-3B"

CUDA_VISIBLE_DEVICES=0,1,2,3 python run-fisher.py \
    --model_name_or_path $model_path \
    --output_dir $output_path \
    --dataset wikitext2 \
    --seqlen 2048 \
    --maxseqlen 4096 \
    --num_examples 16

model_path="/p/vast1/tomar1/.cache/huggingface/checkpoints/Qwen/Qwen2.5-7B"
output_path="/p/vast1/tomar1/gradients/fisher_info/Qwen/Qwen2.5-7B"

CUDA_VISIBLE_DEVICES=0,1,2,3 python run-fisher.py \
    --model_name_or_path $model_path \
    --output_dir $output_path \
    --dataset wikitext2 \
    --seqlen 2048 \
    --maxseqlen 4096 \
    --num_examples 16

model_path="/p/vast1/tomar1/.cache/huggingface/checkpoints/Qwen/Qwen2.5-32B"
output_path="/p/vast1/tomar1/gradients/fisher_info/Qwen/Qwen2.5-32B"

CUDA_VISIBLE_DEVICES=0,1,2,3 python run-fisher.py \
    --model_name_or_path $model_path \
    --output_dir $output_path \
    --dataset wikitext2 \
    --seqlen 2048 \
    --maxseqlen 4096 \
    --num_examples 16