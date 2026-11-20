# Experiment settings

Decide these in the first meeting and fill in the last column. Don't change after without telling everyone.

| Setting | Suggestion | Final |
|---|---|---|
| Train / val split | 45000 / 5000 from train set | |
| Split seed | 42 | |
| Test set | 10000 - only for final results | |
| Normalise | CIFAR-10 mean and std | |
| Batch size | 128 | |
| Optimiser | Adam | |
| Learning rate | 0.001 | |
| Epochs | 30 | |
| Loss | CrossEntropyLoss | |
| Seeds | 0, 1, 2 | |
| Where we train | Colab / Mac | |

## Columns for the results csv

exercise, experiment, variant, seed, epochs, train_loss, val_loss, train_acc, val_acc, test_acc, params, train_time_s, notes

## Asked sir

- [ ] deadline (brief says 7/12/2027)
- [ ] can we take a validation set from train
- [ ] does batchnorm count as a trainable layer
