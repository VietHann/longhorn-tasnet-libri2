"""Helpers for interpreting logged negative SI-SNR training losses."""


def positive_si_snr_from_loss(loss_value):
    """SpeechBrain PIT SI-SNR loss is negative SI-SNR; expose dB metric."""
    return -float(loss_value)


def improves_best_si_snr(candidate, previous):
    return float(candidate) > float(previous)
