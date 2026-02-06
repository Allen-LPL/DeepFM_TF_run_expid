# =========================================================================
# Cross-border E-commerce Search CTR Data Generator
# Generates simulated training/validation/test data in TFRecord format
# for DeepFM model training with FuxiCTR.
#
# Usage: python generate_ecom_data.py [--num_samples 10000] [--output_dir ./data/ecom_search]
# =========================================================================

import os
import json
import random
import argparse
import logging
import numpy as np
import tensorflow as tf
from collections import OrderedDict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# 跨境电商搜索场景特征定义
# ---------------------------------------------------------------------------
# 用户侧特征
USER_IDS = [f"u_{i}" for i in range(500)]
USER_GENDERS = ["male", "female", "unknown"]
USER_AGE_LEVELS = ["<18", "18-24", "25-34", "35-44", "45-54", "55+"]
USER_COUNTRIES = [
    "US",
    "UK",
    "DE",
    "FR",
    "ES",
    "JP",
    "KR",
    "AU",
    "CA",
    "BR",
    "MX",
    "RU",
]
USER_LANGUAGES = ["en", "zh", "de", "fr", "es", "ja", "ko", "pt", "ru"]
USER_MEMBERSHIP_LEVELS = ["normal", "silver", "gold", "platinum"]

# 商品侧特征
ITEM_IDS = [f"item_{i}" for i in range(2000)]
ITEM_CATEGORIES = [
    "electronics",
    "clothing",
    "home_garden",
    "beauty",
    "toys",
    "sports",
    "automotive",
    "food",
    "jewelry",
    "pet_supplies",
    "office",
    "health",
    "baby",
    "shoes",
    "bags",
]
ITEM_BRANDS = [f"brand_{i}" for i in range(200)]
ITEM_SELLER_COUNTRIES = ["CN", "US", "UK", "DE", "JP", "KR", "TR", "IN", "VN", "TH"]
PRICE_BUCKETS = ["0-5", "5-10", "10-20", "20-50", "50-100", "100-200", "200+"]
SHIPPING_METHODS = ["standard", "express", "economy", "free_shipping"]

# 搜索上下文特征
QUERY_CATEGORIES = [
    "exact_match",
    "broad_match",
    "category_browse",
    "brand_search",
    "price_filter",
]
PLATFORMS = ["app_ios", "app_android", "web_desktop", "web_mobile"]
HOUR_BUCKETS = [str(i) for i in range(24)]
DAY_OF_WEEK = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

# 交叉特征 / 统计特征 (离散化桶)
ITEM_CTR_BUCKETS = ["very_low", "low", "medium", "high", "very_high"]
ITEM_SALES_BUCKETS = ["0", "1-10", "11-50", "51-200", "200+"]
ITEM_RATING_BUCKETS = ["<3.0", "3.0-3.5", "3.5-4.0", "4.0-4.5", "4.5-5.0", "no_rating"]

# ---------------------------------------------------------------------------
# 特征配置：name -> (vocab_list, feature_type)
# ---------------------------------------------------------------------------
FEATURE_CONFIGS = OrderedDict(
    [
        # 用户特征
        ("user_id", (USER_IDS, "categorical")),
        ("user_gender", (USER_GENDERS, "categorical")),
        ("user_age_level", (USER_AGE_LEVELS, "categorical")),
        ("user_country", (USER_COUNTRIES, "categorical")),
        ("user_language", (USER_LANGUAGES, "categorical")),
        ("user_membership", (USER_MEMBERSHIP_LEVELS, "categorical")),
        # 商品特征
        ("item_id", (ITEM_IDS, "categorical")),
        ("item_category", (ITEM_CATEGORIES, "categorical")),
        ("item_brand", (ITEM_BRANDS, "categorical")),
        ("seller_country", (ITEM_SELLER_COUNTRIES, "categorical")),
        ("price_bucket", (PRICE_BUCKETS, "categorical")),
        ("shipping_method", (SHIPPING_METHODS, "categorical")),
        # 搜索上下文特征
        ("query_type", (QUERY_CATEGORIES, "categorical")),
        ("platform", (PLATFORMS, "categorical")),
        ("hour", (HOUR_BUCKETS, "categorical")),
        ("day_of_week", (DAY_OF_WEEK, "categorical")),
        # 统计特征(离散桶)
        ("item_ctr_bucket", (ITEM_CTR_BUCKETS, "categorical")),
        ("item_sales_bucket", (ITEM_SALES_BUCKETS, "categorical")),
        ("item_rating_bucket", (ITEM_RATING_BUCKETS, "categorical")),
    ]
)

LABEL_NAME = "click"


def build_vocab(feature_configs):
    """为每个特征构建 value -> int 的映射，0 为 padding，最后一个为 OOV。"""
    vocabs = OrderedDict()
    for feat_name, (values, _) in feature_configs.items():
        vocab = {"__PAD__": 0}
        for i, v in enumerate(values, start=1):
            vocab[v] = i
        vocab["__OOV__"] = len(vocab)
        vocabs[feat_name] = vocab
    return vocabs


def generate_sample(vocabs, feature_configs):
    """生成一条跨境电商搜索样本，返回 {feat_name: encoded_int, ...} + label。"""
    sample = {}
    for feat_name, (values, _) in feature_configs.items():
        raw_value = random.choice(values)
        sample[feat_name] = vocabs[feat_name].get(
            raw_value, vocabs[feat_name]["__OOV__"]
        )

    # 简单的 CTR 生成逻辑：不同特征组合影响点击概率
    base_prob = 0.1
    # 免费配送加成
    if sample["shipping_method"] == vocabs["shipping_method"].get("free_shipping", 0):
        base_prob += 0.05
    # 高评分加成
    if sample["item_rating_bucket"] in [
        vocabs["item_rating_bucket"].get("4.0-4.5", 0),
        vocabs["item_rating_bucket"].get("4.5-5.0", 0),
    ]:
        base_prob += 0.08
    # 高销量加成
    if sample["item_sales_bucket"] == vocabs["item_sales_bucket"].get("200+", 0):
        base_prob += 0.06
    # 低价加成
    if sample["price_bucket"] in [
        vocabs["price_bucket"].get("0-5", 0),
        vocabs["price_bucket"].get("5-10", 0),
    ]:
        base_prob += 0.04
    # 精确匹配加成
    if sample["query_type"] == vocabs["query_type"].get("exact_match", 0):
        base_prob += 0.10
    # 高 CTR 桶加成
    if sample["item_ctr_bucket"] in [
        vocabs["item_ctr_bucket"].get("high", 0),
        vocabs["item_ctr_bucket"].get("very_high", 0),
    ]:
        base_prob += 0.12

    prob = min(base_prob, 0.95)
    label = 1.0 if random.random() < prob else 0.0
    sample[LABEL_NAME] = label
    return sample


def write_tfrecord(samples, output_path):
    """将样本列表写入 TFRecord 文件。"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = tf.io.TFRecordWriter(output_path)
    for sample in samples:
        feature_dict = {}
        for key, value in sample.items():
            if key == LABEL_NAME:
                feature_dict[key] = tf.train.Feature(
                    float_list=tf.train.FloatList(value=[value])
                )
            else:
                feature_dict[key] = tf.train.Feature(
                    int64_list=tf.train.Int64List(value=[value])
                )
        example = tf.train.Example(features=tf.train.Features(feature=feature_dict))
        writer.write(example.SerializeToString())
    writer.close()
    logging.info(f"Written {len(samples)} samples to {output_path}")


def build_feature_map(vocabs, feature_configs, dataset_id, output_dir):
    """生成 FuxiCTR 格式的 feature_map.json 文件。"""
    feature_list = []
    for feat_name, vocab in vocabs.items():
        _, feat_type = feature_configs[feat_name]
        spec = {
            feat_name: {
                "source": "",
                "type": feat_type,
                "padding_idx": 0,
                "oov_idx": vocab["__OOV__"],
                "vocab_size": len(vocab),
            }
        }
        feature_list.append(spec)

    feature_map = OrderedDict()
    feature_map["dataset_id"] = dataset_id
    feature_map["num_fields"] = len(feature_configs)
    feature_map["total_features"] = sum(len(v) for v in vocabs.values())
    feature_map["input_length"] = len(feature_configs)
    feature_map["labels"] = [LABEL_NAME]
    feature_map["features"] = feature_list

    output_path = os.path.join(output_dir, "feature_map.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(feature_map, f, indent=4, ensure_ascii=False)
    logging.info(f"Written feature_map.json to {output_path}")
    return feature_map


def main():
    parser = argparse.ArgumentParser(
        description="Generate cross-border e-commerce search CTR data"
    )
    parser.add_argument(
        "--num_train", type=int, default=10000, help="Number of training samples"
    )
    parser.add_argument(
        "--num_valid", type=int, default=2000, help="Number of validation samples"
    )
    parser.add_argument(
        "--num_test", type=int, default=2000, help="Number of test samples"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/ecom_search",
        help="Output directory for data files",
    )
    parser.add_argument(
        "--dataset_id",
        type=str,
        default="ecom_search",
        help="Dataset ID used in FuxiCTR config",
    )
    parser.add_argument("--seed", type=int, default=2024, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    vocabs = build_vocab(FEATURE_CONFIGS)

    # 生成训练 / 验证 / 测试数据
    logging.info(f"Generating {args.num_train} training samples...")
    train_samples = [
        generate_sample(vocabs, FEATURE_CONFIGS) for _ in range(args.num_train)
    ]
    logging.info(f"Generating {args.num_valid} validation samples...")
    valid_samples = [
        generate_sample(vocabs, FEATURE_CONFIGS) for _ in range(args.num_valid)
    ]
    logging.info(f"Generating {args.num_test} test samples...")
    test_samples = [
        generate_sample(vocabs, FEATURE_CONFIGS) for _ in range(args.num_test)
    ]

    # 打印正样本比例
    train_pos = sum(1 for s in train_samples if s[LABEL_NAME] == 1.0)
    logging.info(f"Train positive ratio: {train_pos / len(train_samples):.4f}")

    # 写入 TFRecord
    write_tfrecord(train_samples, os.path.join(args.output_dir, "train.tfrecord"))
    write_tfrecord(valid_samples, os.path.join(args.output_dir, "valid.tfrecord"))
    write_tfrecord(test_samples, os.path.join(args.output_dir, "test.tfrecord"))

    # 生成 feature_map.json
    build_feature_map(vocabs, FEATURE_CONFIGS, args.dataset_id, args.output_dir)

    logging.info("Data generation complete!")
    logging.info(f"Files are in: {os.path.abspath(args.output_dir)}")
    logging.info("Feature summary:")
    for feat_name, vocab in vocabs.items():
        logging.info(f"  {feat_name}: vocab_size={len(vocab)}")


if __name__ == "__main__":
    main()
