import torch
# from Core.Training.trainer import train
from Core.Training.trainer_new import train
from Core.Training.optimizer import get_optimizer
from Core.NeuralNetwork.SimpleNN import SimpleNN
from Core.DataProcessing.dataloader import get_dataloaders
from Core.utils.device import get_device 
from Core.utils.config_loader import load_config
from Core.ConfigSchemas.ml_config import MLConfig

def main():
    device = get_device()

    print(f" Using device: {device}")

    config = load_config("Config/config_ml.yaml", MLConfig)

    # model
    model = SimpleNN().to(device)

    # optimizer & loss
    optimizer = get_optimizer(model, lr=1e-3, opt_type="adam")
    loss_fn = torch.nn.CrossEntropyLoss()

    # data loaders
    # train_loader, val_loader, _ = get_dataloaders("data/train", "data/val")
    train_loader, val_loader, test_loader = get_dataloaders(config.data)

    # training
    results = train(model, optimizer, loss_fn, train_loader, val_loader, epochs=20, device=device)
    print(results)

    

if __name__ == "__main__":
    main()
