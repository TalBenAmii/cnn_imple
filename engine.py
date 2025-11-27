from typing import Dict, List, Tuple
import torch,torch.utils.data,torch.optim
from tqdm.auto import tqdm
import hydra 
import wandb
import utils

def train_step(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer,
               scheduler:torch.optim.lr_scheduler.LRScheduler,
               device: torch.device,
               scaler: torch.cuda.amp.GradScaler = None,
               max_grad_norm: float = 1.0) -> Tuple[float, float]:

    model.train()

    train_loss, train_acc = 0, 0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()

        # Mixed precision training
        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            y_pred = model(X)
            loss = loss_fn(y_pred, y)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        scheduler.step()

        train_loss += loss.item() 

        y_pred_class = y_pred.argmax(dim=1)
        train_acc += (y_pred_class == y).sum().item()/len(y_pred)

    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc

def eval_step(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module,
              device: torch.device,
              scaler: torch.cuda.amp.GradScaler = None) -> Tuple[float, float]:

    model.eval() 

    test_loss, test_acc = 0, 0

    with torch.inference_mode():
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                test_pred_logits = model(X)
                loss = loss_fn(test_pred_logits, y)

            test_loss += loss.item()

            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))

    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)
    return test_loss, test_acc


def train(cfg,
          model: torch.nn.Module, 
          train_dataloader: torch.utils.data.DataLoader, 
          valid_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          scheduler:torch.optim.lr_scheduler.LRScheduler,
          loss_fn: torch.nn.Module,
          epochs: int,
          device: torch.device):
   
    results = {"train_loss": [],
               "train_acc": [],
               "test_loss": [],
               "test_acc": []
    }
    best_loss=1e9
    curr_patience = 0
    
    # Initialize mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None
    
    run = wandb.init(

    # Set the wandb project where this run will be logged.
    project=cfg.WANDB.PROJECT,
    name=cfg.WANDB.RUN_NAME,
    # Track hyperparameters and run metadata.
    config={
        'BATCH_SIZE': cfg.TRAIN_PARAMS.BATCH_SIZE,
        'NUM_EPOCHS': cfg.TRAIN_PARAMS.NUM_EPOCHS,
        'EVAL_FREQUENCY': cfg.TRAIN_PARAMS.EVAL_FREQUENCY,
        'MIXED_PRECISION': scaler is not None,
        'MAX_GRAD_NORM': cfg.TRAIN_PARAMS.get('MAX_GRAD_NORM', 1.0),
    },
)
    run.watch(model)

    for epoch in tqdm(range(epochs)):
      train_loss, train_acc = train_step(
        model=model,
        dataloader=train_dataloader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        scaler=scaler,
        max_grad_norm=cfg.TRAIN_PARAMS.get('MAX_GRAD_NORM', 1.0))
        
      test_loss, test_acc = eval_step(
        model=model,
        dataloader=valid_dataloader,
        loss_fn=loss_fn,
        device=device,
        scaler=scaler)
      
      lr = optimizer.param_groups[0]["lr"]
      
      run.log({"train_loss": train_loss, "train_acc": train_acc,"test_loss": test_loss,"test_acc": test_acc,'lr':lr})
      print(
          f"Epoch: {epoch+1} | "
          f"train_loss: {train_loss:.4f} | "
          f"train_acc: {train_acc:.4f} | "
          f"test_loss: {test_loss:.4f} | "
          f"test_acc: {test_acc:.4f} | "
          f"learning_rate: {lr:.4f}"
        )
      
      
      if test_loss<best_loss:
        best_loss=test_loss
        curr_patience=0
        if cfg.SAVE_MODEL:
          utils.save_model(model=model,
                           target_dir="",
                           model_name=cfg.MODEL_PATH)
      else:
        curr_patience+=1
      if curr_patience>=cfg.TRAIN_PARAMS.PATIENCE:
        break
      
      torch.cuda.empty_cache()

    run.finish()
