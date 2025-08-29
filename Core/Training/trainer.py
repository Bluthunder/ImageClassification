import torch
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
from Core.utils.device import get_device
import time

def train(model, optimizer, loss_fn, train_loader, val_loader, epochs=20, device=None):
    # device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = get_device()
    model.to(device)

    # Unique log dir per run
    log_dir = f"runs/exp_{time.strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir=log_dir)

    global_step = 0  # counts batches across all epochs

    for epoch in range(epochs):
        # ---- TRAINING PHASE ----
        model.train()
        training_loss = 0.0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            output = model(inputs)
            loss = loss_fn(output, targets)
            loss.backward()
            optimizer.step()

            training_loss += loss.item() * inputs.size(0)

            # log per-batch training loss
            writer.add_scalar("Loss/Train_batch", loss.item(), global_step)
            global_step += 1

        training_loss /= len(train_loader.dataset)

        # ---- VALIDATION PHASE ----
        model.eval()
        valid_loss = 0.0
        num_correct, num_examples = 0, 0
        sample_logged = False

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                output = model(inputs)
                loss = loss_fn(output, targets)

                valid_loss += loss.item() * inputs.size(0)
                preds = output.argmax(dim=1)
                num_correct += (preds == targets).sum().item()
                num_examples += targets.size(0)

                # log validation images + predictions once per epoch
                if not sample_logged:
                    img_grid = make_grid(inputs.cpu())
                    writer.add_image("Validation/Sample_Image", img_grid, epoch)
                    for i in range(min(4, inputs.size(0))):
                        writer.add_text(
                            "Validation/Predictions",
                            f"Image {i}: Pred = {preds[i].item()}, Target = {targets[i].item()}",
                            epoch
                        )
                    sample_logged = True

        valid_loss /= len(val_loader.dataset)
        accuracy = num_correct / num_examples

        # log per-epoch metrics
        writer.add_scalar("Loss/Train_epoch", training_loss, epoch)
        writer.add_scalar("Loss/Validation", valid_loss, epoch)
        writer.add_scalar("Accuracy/Validation", accuracy, epoch)

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {training_loss:.4f} | "
              f"Val Loss: {valid_loss:.4f} | "
              f"Val Acc: {accuracy:.4f}")

    writer.close()
    return {
        "final_train_loss": training_loss,
        "final_val_loss": valid_loss,
        "final_accuracy": accuracy,
        "log_dir": log_dir
    }
