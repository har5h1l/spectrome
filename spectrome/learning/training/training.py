"""Fit one fresh set of learned filters on supplied subjects."""

import torch

from spectrome.filters import build_filters

from ..spectra import subject_correlation
from .settings import validate_training_inputs, validate_loss, validate_gradients


def train_filter(training_subjects, omega, model_config, training_config, *, on_epoch=None):
    """Fit one ``FilterSet`` and return it plus the pre-update loss history.

    ``model_config`` declares the graph and local filters for ``build_filters``.
    ``training_subjects`` must already contain only the subjects used for the
    fit. This function does not make splits, inspect held-out subjects, choose
    settings, write files, or create plots.
    """
    validate_training_inputs(training_subjects, model_config, training_config)
    epochs = training_config["epochs"]
    learning_rate = training_config["learning_rate"]
    seed = training_config["seed"]

    # Keep the fixed-configuration initialization contract. Reset immediately before every
    # new model so split construction and candidate order cannot consume it.
    torch.manual_seed(seed)
    model = build_filters(model_config, omega)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        # Score the shared filters, called once per subject only when a filter
        # reads that subject's frozen values (such as tau_e).
        optimizer.zero_grad()
        if model.needs_context:
            train_scores = torch.stack([
                subject_correlation(subject, model(omega, subject["parameters"]))
                for subject in training_subjects
            ])
        else:
            filters = model(omega)
            train_scores = torch.stack([
                subject_correlation(subject, filters) for subject in training_subjects
            ])
        loss = 1 - train_scores.mean()
        validate_loss(loss, epoch)

        # Differentiate the mean subject loss and update only the filter weights.
        loss.backward()
        validate_gradients(model, epoch)
        optimizer.step()

        # Record the loss measured before this epoch's optimizer update.
        entry = {"epoch": epoch, "train_loss_before_step": loss.item()}
        history.append(entry)
        if on_epoch is not None:
            on_epoch(entry)
    model.eval()
    return model, history
