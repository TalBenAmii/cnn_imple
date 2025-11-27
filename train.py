import os
import sys

# Monkey patch for Hydra compatibility with Python 3.13+
if sys.version_info >= (3, 13):
    import argparse

    original_check_help = argparse.ArgumentParser._check_help

    def patched_check_help(self, action):
        try:
            return original_check_help(self, action)
        except (TypeError, ValueError):
            # Skip help string validation for problematic actions
            pass

    argparse.ArgumentParser._check_help = patched_check_help


import torch, torchvision
from torchvision import transforms
import dataset, engine, utils, sched
from torchinfo import summary
from model import ImagenetModel
import hydra


@hydra.main(version_base=None, config_path="conf", config_name="imagenet")
def run_training(cfg):
    utils.set_seeds()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # transforms
    transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
    # data prep
    train_dataloader, valid_dataloader, _ = dataset.create_dataloaders(
        input_dir=cfg.INPUT_DIR,
        transform=transform,
        batch_size=cfg.TRAIN_PARAMS.BATCH_SIZE,
        use_augmentation=cfg.TRAIN_PARAMS.get('USE_AUGMENTATION', True),
    )
    # model
    model = ImagenetModel(
        input_shape=cfg.MODEL.CHANNELS,
        hidden_units=cfg.MODEL.HIDDEN_UNITS,
        output_shape=cfg.MODEL.NUM_CLASSES,
    ).to(device)
    if cfg.PRE_TRAIN:
        weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT
        model = torchvision.models.efficientnet_b0(weights=weights).to(device)

        for param in model.features.parameters():
            param.requires_grad = False

        model.classifier = torch.nn.Sequential(
            torch.nn.Dropout(p=0.2, inplace=True),
            torch.nn.Linear(
                in_features=model.classifier[1].in_features,
                out_features=cfg.MODEL.NUM_CLASSES,
                bias=True,
            ),
        ).to(device)
    # create or load model
    if cfg.LOAD_MODEL and cfg.MODEL_PATH and os.path.exists(cfg.MODEL_PATH):
        model.load_state_dict(torch.load(cfg.MODEL_PATH))
        model = model.to(device)
        print(f"Loaded pretrained model from {cfg.MODEL_PATH}")

    # loss & optimizer
    loss_fn = torch.nn.CrossEntropyLoss(
        label_smoothing=cfg.TRAIN_PARAMS.LABEL_SMOOTHING
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=cfg.OPTIMIZER.LR,
        weight_decay=cfg.OPTIMIZER.WEIGHT_DECAY
    )
    
    # Use OneCycleLR for better convergence
    steps_per_epoch = len(train_dataloader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.OPTIMIZER.LR,
        epochs=cfg.TRAIN_PARAMS.NUM_EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.3,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1e4
    )
    # train
    engine.train(
        cfg,
        model=model,
        train_dataloader=train_dataloader,
        valid_dataloader=valid_dataloader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=cfg.TRAIN_PARAMS.NUM_EPOCHS,
        device=device,
    )
    # save model


if __name__ == "__main__":
    run_training()
