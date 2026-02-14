model_path="/p/vast1/tomar1/.cache/huggingface/checkpoints/meta-llama/Llama-3.2-3B"
fisher_path="/p/vast1/tomar1/gradients/fisher_info/meta-llama/Llama-3.2-3B"
model_name="Llama-3.2-3B"

# Create directories for quantizers and logs
quantizer_dir="quantizers/${model_name}"
log_dir="logs/${model_name}"
mkdir -p $quantizer_dir
mkdir -p $log_dir

# =====================
# QUANTIZATION PHASE
# =====================
# Generate quantizers for 4, 3, and 2 bits

echo "Starting quantization for ${model_name}..."

# 4-bit quantization
# echo "Running 4-bit quantization..."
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
#     --quantizer-path ${quantizer_dir}/4bit.pickle

# # 3-bit quantization
# echo "Running 3-bit quantization..."
# CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
#     $model_path \
#     --abits 3 \
#     --nsamples 16 \
#     --seqlen 2048 \
#     --nuq \
#     --fisher $fisher_path \
#     --quantize \
#     --include_sparse \
#     --sparsity-threshold 0.99 \
#     --quantizer-path ${quantizer_dir}/3bit.pickle

# # 2-bit quantization
# echo "Running 2-bit quantization..."
# CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
#     $model_path \
#     --abits 2 \
#     --nsamples 16 \
#     --seqlen 2048 \
#     --nuq \
#     --fisher $fisher_path \
#     --quantize \
#     --include_sparse \
#     --sparsity-threshold 0.99 \
#     --quantizer-path ${quantizer_dir}/2bit.pickle

# echo "Quantization complete for ${model_name}."

# =====================
# INFERENCE PHASE - WikiText2 (default)
# =====================
# Run inference with each quantizer on WikiText2

# echo "Starting WikiText2 inference for ${model_name}..."

# # 4-bit inference (WikiText2)
# echo "Running 4-bit inference (WikiText2)..."
# CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
#     $model_path \
#     --abits 4 \
#     --nsamples 16 \
#     --seqlen 2048 \
#     --nuq \
#     --include_sparse \
#     --sparsity-threshold 0.99 \
#     --quantizer-path ${quantizer_dir}/4bit.pickle > ${log_dir}/4bit_wikitext2.log 2>&1

# # 3-bit inference (WikiText2)
# echo "Running 3-bit inference (WikiText2)..."
# CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
#     $model_path \
#     --abits 3 \
#     --nsamples 16 \
#     --seqlen 2048 \
#     --nuq \
#     --include_sparse \
#     --sparsity-threshold 0.99 \
#     --quantizer-path ${quantizer_dir}/3bit.pickle > ${log_dir}/3bit_wikitext2.log 2>&1

# # 2-bit inference (WikiText2)
# echo "Running 2-bit inference (WikiText2)..."
# CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
#     $model_path \
#     --abits 2 \
#     --nsamples 16 \
#     --seqlen 2048 \
#     --nuq \
#     --include_sparse \
#     --sparsity-threshold 0.99 \
#     --quantizer-path ${quantizer_dir}/2bit.pickle > ${log_dir}/2bit_wikitext2.log 2>&1

# echo "WikiText2 inference complete for ${model_name}."

# =====================
# INFERENCE PHASE - C4
# =====================
# Run inference with each quantizer on C4

echo "Starting C4 inference for ${model_name}..."

# 4-bit inference (C4)
echo "Running 4-bit inference (C4)..."
CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
    $model_path \
    --abits 4 \
    --nsamples 16 \
    --seqlen 2048 \
    --nuq \
    --include_sparse \
    --sparsity-threshold 0.99 \
    --dataset c4 \
    --quantizer-path ${quantizer_dir}/4bit.pickle > ${log_dir}/4bit_c4.log 2>&1

# 3-bit inference (C4)
echo "Running 3-bit inference (C4)..."
CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
    $model_path \
    --abits 3 \
    --nsamples 16 \
    --seqlen 2048 \
    --nuq \
    --include_sparse \
    --sparsity-threshold 0.99 \
    --dataset c4 \
    --quantizer-path ${quantizer_dir}/3bit.pickle > ${log_dir}/3bit_c4.log 2>&1

# 2-bit inference (C4)
echo "Running 2-bit inference (C4)..."
CUDA_VISIBLE_DEVICES=0 python llama_simquant.py \
    $model_path \
    --abits 2 \
    --nsamples 16 \
    --seqlen 2048 \
    --nuq \
    --include_sparse \
    --sparsity-threshold 0.99 \
    --dataset c4 \
    --quantizer-path ${quantizer_dir}/2bit.pickle > ${log_dir}/2bit_c4.log 2>&1

echo "C4 inference complete for ${model_name}."
echo "Logs saved to ${log_dir}/"
