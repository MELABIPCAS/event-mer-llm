import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.fusion import FormalFusionModel
from datasets.fusion_dataset import FusionDataset
from datasets.event_dataset import EventTensorCache, load_event_samples
from utils.metrics import IDX_TO_LABEL, metrics
from utils.seed import set_seed, seed_worker


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        model.mmnet.eval()
    total_loss, gts, preds, ids = 0.0, [], [], []
    with torch.set_grad_enabled(training):
        for rgb, event, rgb_ids, rgb_mask, event_ids, event_mask, labels, sample_ids in loader:
            rgb = rgb.to(device, non_blocking=True)
            event = event.to(device, non_blocking=True)
            rgb_ids = rgb_ids.to(device); rgb_mask = rgb_mask.to(device)
            event_ids = event_ids.to(device); event_mask = event_mask.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(rgb, event, rgb_ids, rgb_mask, event_ids, event_mask)
            loss = criterion(logits, labels)
            if training:
                loss.backward(); optimizer.step()
            total_loss += float(loss.item()) * labels.size(0)
            preds.extend(logits.argmax(dim=1).detach().cpu().tolist())
            gts.extend(labels.detach().cpu().tolist())
            ids.extend(str(x) for x in sample_ids)
    acc, uf1, uar = metrics(gts, preds)
    return total_loss / max(len(loader.dataset), 1), acc, uf1, uar, preds, gts, ids


def load_pairs(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Formal raw-voxel multimodal LOSO")
    parser.add_argument("--mode", choices=["simple_fusion", "token_graph_fusion"], required=True)
    parser.add_argument("--au_mode", choices=["none", "numeric", "chinese", "hybrid"], default="none")
    parser.add_argument("--pairs_json", required=True)
    parser.add_argument("--au_vocab_json", required=True)
    parser.add_argument("--au_vocab_chinese_json", default="")
    parser.add_argument("--label_file", required=True)
    parser.add_argument("--rgb_root", required=True)
    parser.add_argument("--event_root", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--mmnet_ckpt_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--result_name", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--graph_layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_subjects", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "simple_fusion" and args.au_mode != "none":
        raise ValueError("simple_fusion is the no-AU formal baseline")
    if args.mode == "token_graph_fusion" and args.au_mode == "none":
        pass
    set_seed(args.seed)
    pairs = load_pairs(args.pairs_json)
    event_samples = load_event_samples(args.pairs_json, args.event_root)
    subjects = sorted({str(x["id"]).split("_", 1)[0] for x in pairs})
    if len(pairs) != 830 or len(event_samples) != 830 or len(subjects) != 38:
        raise RuntimeError(f"formal coverage mismatch pairs/events/subjects={len(pairs)}/{len(event_samples)}/{len(subjects)}")
    if args.max_subjects > 0:
        subjects = subjects[:args.max_subjects]
    numeric_vocab = json.loads(Path(args.au_vocab_json).read_text(encoding="utf-8"))
    vocab_size = len(numeric_vocab.get("tokens", []))
    chinese_offset = 0
    if args.au_mode == "hybrid":
        if not args.au_vocab_chinese_json:
            raise ValueError("hybrid requires --au_vocab_chinese_json")
        chinese_vocab = json.loads(Path(args.au_vocab_chinese_json).read_text(encoding="utf-8"))
        chinese_offset = vocab_size
        vocab_size += len(chinese_vocab.get("tokens", []))
    vocab_size = max(vocab_size, 1)
    cache = EventTensorCache(args.cache_dir, time_bins=8, height=64, width=64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_preds, all_gts, all_ids, folds = [], [], [], []
    for fold_index, subject in enumerate(subjects):
        fold_seed = args.seed + fold_index
        set_seed(fold_seed)
        train_pairs = [x for x in pairs if str(x["id"]).split("_", 1)[0] != subject]
        test_pairs = [x for x in pairs if str(x["id"]).split("_", 1)[0] == subject]
        train_ds = FusionDataset(train_pairs, event_samples, cache, args.rgb_root, args.au_mode, 24, chinese_offset)
        test_ds = FusionDataset(test_pairs, event_samples, cache, args.rgb_root, args.au_mode, 24, chinese_offset)
        train_gen = torch.Generator().manual_seed(fold_seed)
        test_gen = torch.Generator().manual_seed(fold_seed + 100000)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker, generator=train_gen,
        )
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker, generator=test_gen,
        )
        model = FormalFusionModel(args.mode, vocab_size, args.dropout, args.graph_layers).to(device)
        model.load_fold_mmnet(
            str(Path(args.mmnet_ckpt_dir) / f"mmnet_subject_{subject}_seed{args.seed}.pt")
        )
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss()
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc, train_uf1, train_uar, *_ = run_epoch(
                model, train_loader, device, criterion, optimizer
            )
            if epoch == args.epochs:
                print(
                    f"[{args.mode}/{args.au_mode}] subject={subject} epoch={epoch}/{args.epochs} "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.2f} "
                    f"train_uf1={train_uf1:.4f} train_uar={train_uar:.4f}", flush=True
                )
        test_loss, test_acc, test_uf1, test_uar, preds, gts, ids = run_epoch(
            model, test_loader, device, criterion
        )
        print(
            f"[{args.mode}/{args.au_mode}] subject={subject} FINAL fixed_epoch={args.epochs} "
            f"n={len(test_ds)} acc={test_acc:.2f} uf1={test_uf1:.4f} uar={test_uar:.4f}", flush=True
        )
        folds.append({
            "subject": subject, "test_samples": len(test_ds), "test_loss": test_loss,
            "test_acc": test_acc, "test_uf1": test_uf1, "test_uar": test_uar,
        })
        all_preds.extend(preds); all_gts.extend(gts); all_ids.extend(ids)
    acc, uf1, uar = metrics(all_gts, all_preds)
    result = {
        "mode": args.mode, "au_mode": args.au_mode, "seed": args.seed,
        "protocol": "strict_LOSO", "fixed_epoch_no_validation": True,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "dropout": args.dropout,
        "graph_layers": args.graph_layers, "d_model": 256,
        "event_input": "raw_voxel", "event_shape": [8, 4, 64, 64],
        "rgb_feature_shape": [512, 14, 14], "rgb_tokens": 16, "event_tokens": 16,
        "loss": "CrossEntropyLoss", "covariance": False,
        "pairs_json": args.pairs_json, "event_root": args.event_root,
        "rgb_root": args.rgb_root, "mmnet_ckpt_dir": args.mmnet_ckpt_dir,
        "sample_level_total_test_samples": len(all_gts),
        "sample_level_test_acc": acc, "sample_level_test_uf1": uf1,
        "sample_level_test_uar": uar, "subjects": len(folds), "results": folds,
        "all_test_sample_details": [
            {"sample_id": sid, "gt": int(gt), "pred": int(pred),
             "gt_label": IDX_TO_LABEL[int(gt)], "pred_label": IDX_TO_LABEL[int(pred)]}
            for sid, gt, pred in zip(all_ids, all_gts, all_preds)
        ],
    }
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / args.result_name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / args.result_name.replace(".json", "_sample_details.csv")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "gt", "pred", "gt_label", "pred_label"])
        writer.writeheader(); writer.writerows(result["all_test_sample_details"])
    print(f"[{args.mode}/{args.au_mode}] FINAL n={len(all_gts)} ACC={acc:.4f} UF1={uf1:.6f} UAR={uar:.6f}", flush=True)


if __name__ == "__main__":
    main()
