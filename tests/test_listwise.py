import torch

from esci.listwise import losses


def test_zero_gain_stays_in_denominator_and_graded_targets_are_normalized():
    logits = torch.tensor([.5, -1., .2, .3], requires_grad=True)
    gains = torch.tensor([1., .1, .01, 0.])
    hard, _ = losses(logits, gains, torch.zeros(4), 2.)
    hard.backward()
    weights = gains.exp2() - 1
    assert torch.allclose(logits.grad, logits.detach().softmax(0) - weights / weights.sum())
    assert logits.grad[-1] > 0


def test_soft_distribution_is_query_shift_invariant_and_zero_gain_list_is_finite():
    x = torch.tensor([-1., 2., .4])
    hard, soft = losses(x, torch.zeros_like(x), x + 10, 2.)
    assert hard.item() == 0
    assert abs(soft.item()) < 1e-6
