"""Run archived dgmmwave training and validation on the original splits."""
import argparse
import json
from pathlib import Path
import sys

import yaml
from ablations import MIRROR_PROBABILITY, PSEUDO_WEIGHT, TEMPORAL_STUDENT, apply_training_ablation

RUN_DIR = Path(__file__).resolve().parent
EMDUL = RUN_DIR.parents[1]
DGMMWAVE = EMDUL.parent / "dgmmwave"
ARCHIVES = {
    "mmfi": ("809e4b30f795f058e3b2366f58d2bd95e5f8cee0", "hmpear_mmfi_cvpr/20251027_215452"),
    "mmbody": ("6de91b5d215f404a3b0af34c5da87637c1aff5e8", "hmpear_mmbody_cvpr/20251020_130449"),
}
TESTS = {"mmfi": ("test_rdn_p3", 108, 24895), "mmbody": ("test", 14, 28109)}


def verify_splits(dm, source, commit, hp):
    dm.setup("fit")
    paired = dm.train_dataset
    unsupervised = dm.unsup_dataset
    original = paired.ref_all_data
    split_names = hp["train_dataset"]["params"]["ref_split"]
    pool = [int(i) for name in split_names for i in original["splits"][name]]
    labeled = list(map(int, paired.ref_split))
    expected_count = 97 if source == "mmfi" else 2
    assert labeled == pool[:expected_count] and len(labeled) == expected_count
    assert labeled == [2, 5] if source == "mmbody" else len(pool) == 972
    assert list(map(int, unsupervised.split)) == pool
    train_windows, val_windows = len(paired), len(dm.val_dataset)
    assert train_windows == 30738 and val_windows == 11649
    report = {
        "dgmmwave_commit": commit, "archive_hparams": str(hp["archive_hparams"]),
        "training_seed": hp["seed"], "reference_split_names": split_names,
        "labeled_ids": labeled, "labeled_frames": int(paired.ref_len),
        "unlabeled_loader_ids": pool, "unlabeled_loader_frames": int(len(unsupervised)),
        "hmpear_train_windows": int(train_windows), "hmpear_validation_windows": int(val_windows),
        "checkpoint_selection": "minimum HmPEAR val_mpjpe",
        "planned_epochs": hp["epochs"], "global_batch": 2 * hp["batch_size"],
    }
    path = RUN_DIR / f"{source}_protocol.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "unlabeled_loader_ids"}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=ARCHIVES)
    parser.add_argument("--seed", type=int, default=3407)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--test", choices=TESTS)
    action.add_argument("--verify-batches", choices=("a", "b"))
    parser.add_argument("--windowed", action="store_true")
    parser.add_argument("--seeded-runtime", action="store_true")
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--ablation", choices=(*MIRROR_PROBABILITY, *PSEUDO_WEIGHT, TEMPORAL_STUDENT))
    opts = parser.parse_args()
    if opts.windowed and opts.source != "mmbody":
        parser.error("--windowed is for the archived mmBody protocol")
    if opts.eval_seed is not None and not opts.test:
        parser.error("--eval-seed requires --test")
    if opts.ablation in MIRROR_PROBABILITY and (opts.source != "mmbody" or not opts.windowed):
        parser.error("the mirror experiment requires the windowed mmBody protocol")
    if opts.ablation in PSEUDO_WEIGHT and opts.source != "mmfi":
        parser.error("the pseudo-weight experiment requires the MM-Fi protocol")
    if opts.ablation == TEMPORAL_STUDENT and opts.source != "mmfi":
        parser.error("the temporal gradient experiment uses the MM-Fi protocol")
    if opts.ablation and opts.preflight:
        parser.error("preflight records the baseline data protocol")
    if opts.seeded_runtime and (opts.source != "mmfi" or opts.ablation or opts.preflight):
        parser.error("the seeded runtime replays the archived MM-Fi baseline")
    if opts.verify_batches and not opts.seeded_runtime:
        parser.error("--verify-batches requires --seeded-runtime")
    commit, archive = ARCHIVES[opts.source]
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != EMDUL]
    sys.path.insert(0, str(RUN_DIR / f"source_{opts.source}"))

    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
    from pytorch_lightning.strategies import DDPStrategy
    from dataset.data_ours_api import OurDataModule

    hp_file = DGMMWAVE / "logs" / archive / "hparams.yaml"
    snapshot = RUN_DIR / f"{opts.source}_archived_hparams.yaml"
    hp = yaml.safe_load((snapshot if snapshot.is_file() else hp_file).read_text())
    assert hp["checkpoint_path"] is None and hp.get("teacher_checkpoint_path") is None
    assert not hp["pretrained"] and hp["has_teacher"]
    assert hp["train_dataset"]["params"]["ref_ratio"] == 0.1
    assert hp["epochs"] == 100 and hp["batch_size"] == 64
    assert hp["val_dataset"]["params"]["split"] == "test"
    for name in ("train_dataset", "unsup_dataset", "val_dataset", "test_dataset"):
        params = hp[name]["params"]
        for key in ("data_path", "ref_data_path"):
            if key in params:
                params[key] = str((DGMMWAVE / params[key]).resolve())
    version = f"{opts.source}_seed{opts.seed}"
    if opts.windowed:
        if not opts.test:
            from windowed_mmbody import install
            install(hp)
        version += "_windowed"
    if opts.ablation:
        version += f"_{opts.ablation}"
        hp["experiment_ablation"] = opts.ablation
        if not opts.test:
            apply_training_ablation(hp, opts.ablation, smoke=opts.smoke)
    if opts.seeded_runtime:
        version += "_seeded_cu121"
        if not opts.test:
            from seeded_runtime import install_augmentation, install_runtime
            install_augmentation()
            hp["training_runtime"] = install_runtime(DGMMWAVE)
            hp["augmentation_rng"] = "restore_worker_state_after_group"
    if opts.verify_batches:
        version += f"_verify_{opts.verify_batches}"
    hp.update(archive_hparams=str(hp_file), archive_commit=commit,
              seed=opts.seed, exp_name=RUN_DIR.name, version=version, gpus=2)
    if opts.preflight:
        verify_splits(OurDataModule(argparse.Namespace(**hp)), opts.source, commit, hp)
        return
    if opts.smoke:
        hp.update(gpus=1, batch_size=2, batch_size_eva=2, num_workers=0, version=f"{version}_smoke")
    checkpoint_path = None
    if opts.test:
        checkpoint_path, = (RUN_DIR / version).glob("P4Transformer-epoch=*.ckpt")
        split, _, _ = TESTS[opts.test]
        hp["test_dataset"]["params"] = {"data_path": str(DGMMWAVE / "data" / f"{opts.test}.pkl"), "split": split}
        evaluation_seed = opts.seed if opts.eval_seed is None else opts.eval_seed
        hp.update(gpus=1, version=f"{version}_test_{opts.test}", evaluation_seed=evaluation_seed)
    from model.model_api import LitModel

    pl.seed_everything(hp.get("evaluation_seed", opts.seed), workers=True)
    args = argparse.Namespace(**hp)
    dm = OurDataModule(args)
    model = LitModel(args)
    loggers = [cls(save_dir=str(RUN_DIR.parent), name=RUN_DIR.name, version=hp["version"])
               for cls in (TensorBoardLogger, CSVLogger)]
    for logger in loggers:
        logger.log_hyperparams(hp)
    callbacks = [ModelCheckpoint(
        dirpath=str(RUN_DIR / hp["version"]), monitor="val_mpjpe", mode="min",
        filename="P4Transformer-{epoch}-{val_mpjpe:.4f}", save_top_k=1, save_last=True,
    )]
    if opts.verify_batches:
        from seeded_runtime import BatchFingerprint
        callbacks.append(BatchFingerprint(RUN_DIR / version, expected_batches=4))
    trainer = pl.Trainer(
        logger=loggers, callbacks=callbacks, devices=hp["gpus"], accelerator="gpu",
        strategy=DDPStrategy(find_unused_parameters=True) if hp["gpus"] == 2 else "auto",
        max_epochs=hp["epochs"], fast_dev_run=4 if opts.verify_batches else int(opts.smoke),
        benchmark=hp["benchmark"],
        sync_batchnorm=hp["sync_batchnorm"], num_nodes=hp["num_nodes"],
        precision=hp["precision"], gradient_clip_val=hp["clip_grad"], enable_progress_bar=False,
    )
    if opts.test:
        dm.setup("test")
        _, sequences, frames = TESTS[opts.test]
        assert len(dm.test_dataset.split) == sequences and len(dm.test_dataset) == frames
        trainer.test(model, datamodule=dm, ckpt_path=str(checkpoint_path))
    else:
        trainer.fit(model, datamodule=dm)


if __name__ == "__main__":
    main()
