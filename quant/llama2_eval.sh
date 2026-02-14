model_path="/pscratch/sd/a/adityat/.cache/huggingface/checkpoints/meta-llama/Llama-2-7b-hf"
fisher_path="/pscratch/sd/a/adityat/gradients/fisher_info/meta-llama/Llama-2-7b-hf"
# CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
#     $model_path \
#     --abits 4 \
#     --nsamples 16 \
#     --seqlen 2048 \
#     --nuq \
#     --fisher $fisher_path \
#     --quantize \
#     --include_sparse \
#     --sparsity-threshold 0.99 \
#     --quantizer-path llama2_7b_quantizers.pickle ;

CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
    $model_path \
    --abits 4 \
    --nsamples 16 \
    --seqlen 2048 \
    --nuq \
    --include_sparse \
    --sparsity-threshold 0.99 \
    --quantizer-path llama2_7b_quantizers.pickle ;