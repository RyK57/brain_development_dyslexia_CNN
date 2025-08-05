import torch
from torch.utils.data import DataLoader
from utils.metrics import calculate_metrics
import numpy as np
import matplotlib.pyplot as plt

def safe_calculate_metrics(y_true, y_pred, y_pred_proba):
    unique_classes = np.unique(y_true)
    if unique_classes.shape[0] == 1:
        metrics = calculate_metrics(y_true, y_pred, y_pred_proba)
        metrics['roc_auc'] = np.nan
        return metrics
    return calculate_metrics(y_true, y_pred, y_pred_proba)

def train_model(model, dataloader, loss_fn, optimizer, device, epochs: int = 10):
    class_counts = [123, 134]
    total = sum(class_counts)
    class_weights = [total / (2 * c) for c in class_counts]

    model.train()
    epoch_losses = []
    epoch_metrics = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1_score': [],
        'roc_auc': []
    }

    for epoch in range(epochs):
        total_loss = 0
        all_labels = []
        all_predictions = []
        all_pred_probs = []
        batch_losses = []
        batch_metrics = []

        for batch_idx, (data, labels) in enumerate(dataloader):
            data, labels = data.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(data).squeeze()

            pos_weight = torch.tensor([class_weights[1] / class_weights[0]], device=device)
            bce_loss = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

            loss = bce_loss(outputs, labels.float())
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batch_losses.append(loss.item())

            predicted = (torch.sigmoid(outputs) > 0.5).float()
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.detach().cpu().numpy())
            all_pred_probs.extend(torch.sigmoid(outputs).detach().cpu().numpy())

            labels_np = labels.cpu().numpy()
            outputs_sigmoid_np = torch.sigmoid(outputs).detach().cpu().numpy()
            predicted_np = (outputs_sigmoid_np > 0.5).astype(float)

            unique_classes = np.unique(labels_np)
            if unique_classes.shape[0] == 1:
                batch_metric = calculate_metrics(
                    labels_np,
                    predicted_np,
                    outputs_sigmoid_np
                )
                batch_metric['roc_auc'] = np.nan
            else:
                batch_metric = calculate_metrics(
                    labels_np,
                    predicted_np,
                    outputs_sigmoid_np
                )
            batch_metrics.append(batch_metric)

            print(f"Epoch [{epoch+1}/{epochs}] Batch [{batch_idx+1}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f} | "
                  f"Acc: {batch_metric['accuracy']:.4f} | "
                  f"F1: {batch_metric['f1_score']:.4f}")

        avg_loss = total_loss / len(dataloader)
        epoch_losses.append(avg_loss)

        all_labels_np = np.array(all_labels)
        all_pred_probs_np = np.array(all_pred_probs)
        all_sigmoids = all_pred_probs_np
        all_predicted = (all_sigmoids > 0.5).astype(int)

        unique_classes_epoch = np.unique(all_labels_np)
        if unique_classes_epoch.shape[0] == 1:
            metrics = calculate_metrics(
                all_labels_np,
                all_predicted,
                all_sigmoids
            )
            metrics['roc_auc'] = np.nan
        else:
            metrics = calculate_metrics(
                all_labels_np,
                all_predicted,
                all_sigmoids
            )

        for k in epoch_metrics:
            epoch_metrics[k].append(metrics[k])

        print(f'Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}')
        print(f'Metrics: {metrics}')

        plt.figure(figsize=(8, 3))
        plt.plot(batch_losses, label='Batch Loss')
        plt.title(f'Epoch {epoch+1} Batch Loss Progress')
        plt.xlabel('Batch')
        plt.ylabel('Loss')
        plt.legend()
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(8, 3))
        plt.plot([bm['accuracy'] for bm in batch_metrics], label='Batch Accuracy')
        plt.title(f'Epoch {epoch+1} Batch Accuracy Progress')
        plt.xlabel('Batch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(epoch_losses, marker='o', label='Epoch Loss')
    plt.title('Epoch Loss Progress')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    for k in epoch_metrics:
        plt.plot(epoch_metrics[k], marker='o', label=k)
    plt.title('Epoch Metrics Progress')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.show()