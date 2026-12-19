import torch
import numpy as np


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, accelerator=None, patience=7, verbose=False, delta=0):
        """
        Initialize the EarlyStopping object.
        
        Args:
            accelerator: Accelerator object for multi-GPU training (e.g., Hugging Face Accelerate)
            patience (int): Number of epochs to wait before early stopping once no improvement is observed
            verbose (bool): Whether to print messages about early stopping
            delta (float): Minimum change in validation loss to be considered as improvement
        """
        self.accelerator = accelerator  # Accelerator for distributed training
        self.patience = patience        # Number of epochs to wait before stopping
        self.verbose = verbose          # Whether to print status updates
        self.counter = 0                # Counter for epochs without improvement
        self.best_score = None          # Best validation score seen so far
        self.early_stop = False         # Flag to indicate if training should stop
        self.val_loss_min = np.inf      # Minimum validation loss seen so far
        self.delta = delta              # Minimum change to qualify as improvement

    def __call__(self, val_loss, model, path):
        """
        Update early-stopping statistics with the latest validation loss.

        IMPORTANT (multi-GPU):
            We deliberately do NOT call ``self.save_checkpoint`` from inside
            this method. ``save_checkpoint`` invokes ``accelerator.save``
            which is a *collective* operation under the hood. If different
            ranks ended up on different branches here (even just because of
            tiny floating-point differences in ``val_loss``), some ranks
            would call the collective and others would not, leading to a
            permanent NCCL deadlock such as
                rank0 ALLREDUCE(1)  vs  rank1/2/3 BROADCAST(5056)
            Instead we just update the bookkeeping fields and return a
            boolean ``should_save`` flag. The caller is then responsible
            for invoking ``save_checkpoint`` *unconditionally* on every
            rank, after a ``wait_for_everyone()`` synchronisation.

        Returns:
            bool: ``True`` if the model achieved a new best validation loss
                  and the caller should persist it; ``False`` otherwise.
        """
        # Convert loss to score (higher is better, so we use negative loss)
        score = -val_loss
        should_save = False

        # First call: initialise the best score and ask the caller to save.
        if self.best_score is None:
            self.best_score = score
            should_save = True
        # No improvement (within delta tolerance) -> bump the counter.
        elif score < self.best_score - self.delta * self.best_score:
            self.counter += 1  # Increment the counter for epochs without improvement

            # Print status update
            if self.accelerator is None:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            else:
                self.accelerator.print(f'EarlyStopping counter: {self.counter} out of {self.patience}')

            # If patience is exceeded, set early stop flag
            if self.counter >= self.patience:
                self.early_stop = True
        # Improvement -> update best score, reset patience counter, ask save.
        else:
            self.best_score = score
            self.counter = 0  # Reset the counter
            should_save = True

        return should_save

    def save_checkpoint(self, val_loss, model, path):
        """
        Save the model checkpoint when validation loss decreases.
        
        Args:
            val_loss: Current validation loss
            model: Model to save
            path: Path to save the checkpoint
        """
        # Print message if verbose is enabled
        if self.verbose:
            if self.accelerator is not None:
                self.accelerator.print(
                    f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
            else:
                print(
                    f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')

        # Update the minimum validation loss
        self.val_loss_min = val_loss

        # Store trainable parameters with the same names on one or multiple GPUs.
        if self.accelerator is not None:
            model = self.accelerator.unwrap_model(model)
        trainable_state_dict = {name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}
        
        # Use accelerator to save the model if available
        if self.accelerator is not None:
            self.accelerator.save(trainable_state_dict, path + '/' + 'checkpoint.pt')
        else:
            # Fallback to torch.save if no accelerator is provided
            torch.save(trainable_state_dict, path + '/' + 'checkpoint.pt')