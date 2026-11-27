# -*- coding: utf-8 -*-
"""Fine-tune ZY-BERT on the 6-class TCM-SD guideline labels.

Uses the same stratified 5-fold split as the structured-feature experiment
(random_state=42) and the same raw text (chief_complaint + description +
detection) as the TF-IDF baselines, so all three tracks are comparable.

Pretrained ZY-BERT files should be placed under experiment/data/zybert/pretrained/.
The script also accepts a zip archive there and extracts it automatically.
"""

import argparse
import glob
import os
import random
import time
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import font_manager
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
)
from transformers.optimization import get_linear_schedule_with_warmup


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "experiment", "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
PRETRAINED_DIR = os.path.join(ROOT, "experiment", "data", "zybert", "pretrained")

CLASS_ORDER = [
    "气阴两虚",
    "痰热互结",
    "肝肾阴虚",
    "热盛伤津",
    "肝胃郁热",
    "阴阳两虚",
]

RANDOM_STATE = 42
N_FOLDS = 5
MODEL_NAME = "ZY-BERT"


def setup_cjk_font():
    font_dirs = [os.path.join(ROOT, "fonts")]
    for font_dir in font_dirs:
        if not os.path.isdir(font_dir):
            continue
        for path in glob.glob(os.path.join(font_dir, "**", "*"), recursive=True):
            if os.path.splitext(path)[1].lower() in {".ttf", ".otf", ".ttc"}:
                try:
                    font_manager.fontManager.addfont(path)
                except Exception:
                    pass

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def find_file(base, filenames, recursive=True):
    pattern = os.path.join(base, "**", "*") if recursive else os.path.join(base, "*")
    for path in glob.glob(pattern, recursive=recursive):
        if os.path.basename(path).lower() in {f.lower() for f in filenames}:
            return path
    return None


def prepare_pretrained_dir(base):
    if not os.path.isdir(base):
        raise FileNotFoundError(
            f"pretrained dir not found: {base}\n"
            "请先下载 ZY-BERT 预训练权重并解压到 experiment/data/zybert/pretrained/"
        )

    model_file = find_file(
        base,
        [
            "pytorch_model.bin",
            "model.bin",
            "bert_model.bin",
            "pytorch_model.pt",
            "model.pt",
        ],
    )
    config_file = find_file(base, ["config.json", "bert_config.json"])
    tokenizer_file = find_file(base, ["vocab.txt", "tokenizer.json"])

    if model_file is None:
        zips = [
            p
            for p in glob.glob(os.path.join(base, "**", "*.zip"), recursive=True)
            if os.path.isfile(p)
        ]
        if zips:
            target = sorted(zips, key=os.path.getsize, reverse=True)[0]
            print("extracting:", target)
            with zipfile.ZipFile(target, "r") as zf:
                zf.extractall(base)
            model_file = find_file(
                base,
                [
                    "pytorch_model.bin",
                    "model.bin",
                    "bert_model.bin",
                    "pytorch_model.pt",
                    "model.pt",
                ],
            )
            config_file = find_file(base, ["config.json", "bert_config.json"])
            tokenizer_file = find_file(base, ["vocab.txt", "tokenizer.json"])

    if model_file is None or tokenizer_file is None:
        missing = []
        if model_file is None:
            missing.append("pytorch_model.bin / model.bin")
        if tokenizer_file is None:
            missing.append("vocab.txt / tokenizer.json")
        raise FileNotFoundError(
            "ZY-BERT 权重不完整，缺少: " + ", ".join(missing) + "\n"
            "官方下载地址: "
            "https://drive.google.com/file/d/1fC9geqeLk5YK9y_O-UjfIKtLeu0Iie8j/view?usp=sharing\n"
            "请下载后放入 experiment/data/zybert/pretrained/"
        )

    model_dir = os.path.dirname(model_file)
    print("ZY-BERT files:")
    print("  model:   ", model_file)
    print("  tokenizer:", tokenizer_file)
    print("  config:  ", config_file or "未提供，使用默认 BERT-base 配置")
    return model_dir, config_file


def load_tokenizer_and_model(model_dir, config_file):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if config_file:
        config = BertConfig.from_pretrained(
            config_file,
            num_labels=len(CLASS_ORDER),
            id2label={i: c for i, c in enumerate(CLASS_ORDER)},
            label2id={c: i for i, c in enumerate(CLASS_ORDER)},
        )
    else:
        config = BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            num_labels=len(CLASS_ORDER),
            id2label={i: c for i, c in enumerate(CLASS_ORDER)},
            label2id={c: i for i, c in enumerate(CLASS_ORDER)},
        )
    model = BertForSequenceClassification.from_pretrained(model_dir, config=config)
    return tokenizer, model


def encode_texts(tokenizer, texts, max_len):
    input_ids = []
    attention_masks = []
    token_type_ids = []
    for text in texts:
        enc = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids.append(enc["input_ids"])
        attention_masks.append(enc["attention_mask"])
        if "token_type_ids" in enc:
            token_type_ids.append(enc["token_type_ids"])
        else:
            token_type_ids.append(
                torch.zeros_like(enc["input_ids"])
            )
    return (
        torch.cat(input_ids, dim=0),
        torch.cat(attention_masks, dim=0),
        torch.cat(token_type_ids, dim=0),
    )


def token_stats(tokenizer, texts, max_len):
    lengths = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
        lengths.append(len(ids))
    arr = np.asarray(lengths, dtype=int)
    stats = pd.DataFrame(
        [
            {
                "n": int(len(arr)),
                "mean_len": round(float(arr.mean()), 2),
                "median_len": int(np.median(arr)),
                "p90_len": int(np.percentile(arr, 90)),
                "max_len": int(arr.max()),
                "n_over_max": int((arr > max_len).sum()),
                "max_seq_length": int(max_len),
            }
        ]
    )
    return stats


def fold_metrics(model_name, fold, y_true, y_pred, proba, n_test):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        labels=list(range(len(CLASS_ORDER))),
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_auc = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")

    metric = {
        "model": model_name,
        "fold": fold,
        "n_test": n_test,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "macro_auc": round(float(macro_auc), 4),
    }
    for i, cls in enumerate(CLASS_ORDER):
        metric[f"recall_{cls}"] = round(float(recall[i]), 4)
        metric[f"f1_{cls}"] = round(float(f1[i]), 4)
    return metric


def train_fold(args, device, model_dir, config_file, fold, train_idx, test_idx, encodings, y):
    tokenizer, model = load_tokenizer_and_model(model_dir, config_file)
    model.to(device)
    model.gradient_checkpointing_enable()

    counts = np.bincount(y[train_idx], minlength=len(CLASS_ORDER))
    sample_weight = len(train_idx) / (len(CLASS_ORDER) * counts[y[train_idx]])

    train_data = TensorDataset(
        encodings[0][train_idx],
        encodings[1][train_idx],
        encodings[2][train_idx],
        torch.from_numpy(y[train_idx]),
        torch.from_numpy(sample_weight),
    )
    test_data = TensorDataset(
        encodings[0][test_idx],
        encodings[1][test_idx],
        encodings[2][test_idx],
        torch.from_numpy(y[test_idx]),
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    use_fp16 = args.autocast == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    num_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(num_steps * 0.1),
        num_training_steps=num_steps,
    )

    torch.manual_seed(RANDOM_STATE + fold)
    random.seed(RANDOM_STATE + fold)
    np.random.seed(RANDOM_STATE + fold)
    log_rows = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            token_type_ids = batch[2].to(device)
            labels = batch[3].to(device)
            per_sample_weight = batch[4].to(device)

            optimizer.zero_grad()
            if args.autocast == "bf16" and device.type == "cpu":
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                    ).logits
            elif args.autocast == "fp16" and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                    ).logits
            else:
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                ).logits
            loss = torch.nn.functional.cross_entropy(
                logits, labels, reduction="none"
            )
            loss = (loss * per_sample_weight).mean()
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if use_fp16:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())
            global_step += 1
        log_rows.append(
            {
                "fold": fold,
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": round(epoch_loss / max(1, len(train_loader)), 4),
            }
        )
        print(
            f"  fold={fold} epoch={epoch}/{args.epochs} "
            f"loss={log_rows[-1]['train_loss']:.4f}"
        )

    model.eval()
    all_logits = []
    with torch.inference_mode():
        for batch in test_loader:
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            token_type_ids = batch[2].to(device)
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).logits
            all_logits.append(logits.detach().cpu())
    logits = torch.cat(all_logits, dim=0)
    proba = torch.softmax(logits, dim=1).numpy()
    y_pred = np.argmax(proba, axis=1)
    return y_pred, proba, log_rows


def plot_text_vs_structured(text_summary, structured_summary):
    text_models = text_summary.sort_values("macro_f1_mean")["model"].tolist()
    best_structured = structured_summary.sort_values(
        "macro_f1_mean", ascending=False
    ).iloc[0]
    order = text_models + [best_structured["model"]]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    x = np.arange(len(order))
    width = 0.26
    acc = []
    f1 = []
    auc = []
    for m in order:
        if m in text_summary["model"].tolist():
            row = text_summary[text_summary["model"] == m].iloc[0]
        else:
            row = best_structured
        acc.append(row["accuracy_mean"])
        f1.append(row["macro_f1_mean"])
        auc.append(row["macro_auc_mean"])

    ax.barh(x - width, acc, height=width, label="Accuracy", color="#4E79A7")
    ax.barh(x, f1, height=width, label="Macro F1", color="#E15759")
    ax.barh(x + width, auc, height=width, label="Macro AUC", color="#59A14F")
    ax.set_yticks(x)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("得分")
    ax.set_title("文本基线（TF-IDF / ZY-BERT）vs 结构化最佳模型（5 折平均）", fontsize=14)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "figure_text_baseline_all_vs_structured.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument(
        "--autocast",
        choices=["none", "bf16", "fp16"],
        default="bf16",
        help="CPU 用 bf16 降低内存/加速；GPU 可改用 fp16 或 none。",
    )
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    setup_cjk_font()

    data = pd.read_csv(
        os.path.join(OUT_DIR, "dataset_text_6class.csv"),
        encoding="utf-8-sig",
    )
    texts = data["text"].tolist()
    class_to_idx = {cls: i for i, cls in enumerate(CLASS_ORDER)}
    y = data["syndrome_guideline"].map(class_to_idx).to_numpy()
    user_ids = data["user_id"].astype(str).to_numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model_dir, config_file = prepare_pretrained_dir(PRETRAINED_DIR)
    tokenizer, _ = load_tokenizer_and_model(model_dir, config_file)
    stats = token_stats(tokenizer, texts, args.max_len)
    stats.to_csv(
        os.path.join(OUT_DIR, "zybert_token_stats.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print(stats.to_string(index=False))

    encodings = encode_texts(tokenizer, texts, args.max_len)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    all_metrics = []
    pred_records = []
    log_records = []
    start = time.time()

    for fold, (train_idx, test_idx) in enumerate(skf.split(texts, y), start=1):
        print(f"fold={fold}/{N_FOLDS} start")
        y_pred, proba, log_rows = train_fold(
            args,
            device,
            model_dir,
            config_file,
            fold,
            train_idx,
            test_idx,
            encodings,
            y,
        )
        metric = fold_metrics(
            MODEL_NAME,
            fold,
            y[test_idx],
            y_pred,
            proba,
            len(test_idx),
        )
        all_metrics.append(metric)
        log_records.extend(log_rows)

        for i, user_id in enumerate(user_ids[test_idx]):
            rec = {
                "model": MODEL_NAME,
                "fold": fold,
                "user_id": user_id,
                "y_true_label": CLASS_ORDER[y[test_idx][i]],
                "y_pred_label": CLASS_ORDER[y_pred[i]],
            }
            for ci, cls in enumerate(CLASS_ORDER):
                rec[f"prob_{cls}"] = round(float(proba[i, ci]), 6)
            pred_records.append(rec)
        print(f"fold={fold} done time={time.time() - start:.1f}s")

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(
        os.path.join(OUT_DIR, "zybert_cv_metrics.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    pred_df = pd.DataFrame(pred_records)
    pred_df.to_csv(
        os.path.join(OUT_DIR, "zybert_predictions.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    log_df = pd.DataFrame(log_records)
    log_df.to_csv(
        os.path.join(OUT_DIR, "zybert_training_log.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    metric_cols = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_auc",
    ]
    summary = metrics_df.groupby("model")[metric_cols].agg(["mean", "std"]).round(4)
    summary.columns = ["_".join(col).strip() for col in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(
        os.path.join(OUT_DIR, "zybert_model_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    text_summary = pd.concat(
        [
            summary,
            pd.read_csv(
                os.path.join(OUT_DIR, "text_baseline_model_summary.csv"),
                encoding="utf-8-sig",
            ),
        ],
        ignore_index=True,
    )
    structured = pd.read_csv(
        os.path.join(OUT_DIR, "model_performance_summary.csv"),
        encoding="utf-8-sig",
    )
    plot_text_vs_structured(text_summary, structured)

    print()
    print(summary.to_string(index=False))
    print(f"total time={time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
