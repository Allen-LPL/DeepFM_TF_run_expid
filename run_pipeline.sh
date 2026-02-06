#!/bin/bash
# =========================================================================
# 跨境电商搜索 CTR 预估 DeepFM 全流程脚本
#
# 步骤:
#   1. 生成模拟数据 (TFRecord + feature_map.json)
#   2. 训练 DeepFM 模型
#   3. 导出 TF SavedModel
#
# 前置条件:
#   pip install fuxictr tensorflow
#
# Usage:
#   bash run_pipeline.sh [test|full]
#   - test: 快速测试 (少量数据, 少 epoch)
#   - full: 完整训练 (默认)
# =========================================================================

set -e

MODE=${1:-test}

echo "=========================================="
echo " Cross-border E-commerce Search CTR Pipeline"
echo " Mode: ${MODE}"
echo "=========================================="

# Step 1: 生成训练数据
echo ""
echo "[Step 1/3] Generating e-commerce search data..."
if [ "$MODE" = "test" ]; then
    python generate_ecom_data.py \
        --num_train 1000 \
        --num_valid 200 \
        --num_test 200 \
        --output_dir ./data/ecom_search \
        --dataset_id ecom_search \
        --seed 2024
else
    python generate_ecom_data.py \
        --num_train 100000 \
        --num_valid 20000 \
        --num_test 20000 \
        --output_dir ./data/ecom_search \
        --dataset_id ecom_search \
        --seed 2024
fi

# Step 2: 训练 DeepFM 模型
echo ""
echo "[Step 2/3] Training DeepFM model..."
if [ "$MODE" = "test" ]; then
    EXPID="DeepFM_test"
else
    EXPID="DeepFM_ecom_search"
fi

python run_expid.py \
    --config ./config/ \
    --expid ${EXPID} \
    --gpu -1

# Step 3: 导出 SavedModel
echo ""
echo "[Step 3/3] Exporting to TF SavedModel..."
python export_savedmodel.py \
    --config ./config/ \
    --expid ${EXPID} \
    --export_dir ./exported_model/ecom_deepfm/1 \
    --gpu -1

echo ""
echo "=========================================="
echo " Pipeline complete!"
echo " Exported model: ./exported_model/ecom_deepfm/1"
echo "=========================================="
