from utils.validation_metrics import improves_best_si_snr, positive_si_snr_from_loss


def test_best_validation_selection_uses_positive_si_snr():
    assert positive_si_snr_from_loss(-10.5) == 10.5
    assert improves_best_si_snr(10.5, float("-inf"))
    assert improves_best_si_snr(11.0, 10.5)
    assert not improves_best_si_snr(9.0, 10.5)
