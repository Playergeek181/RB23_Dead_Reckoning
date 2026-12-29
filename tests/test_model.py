import torch

from deadreckon.model import ResidualCNN, gaussian_nll


def test_output_shapes():
    m = ResidualCNN()
    mean, log_var = m(torch.randn(4, 6, 20))
    assert mean.shape == (4, 3) and log_var.shape == (4, 3)


def test_nll_lower_for_correct_mean():
    t = torch.randn(8, 3)
    lv = torch.zeros(8, 3)
    assert gaussian_nll(t, lv, t) < gaussian_nll(t + 1.0, lv, t)


def test_nll_penalizes_overconfidence():
    t = torch.zeros(8, 3)
    assert gaussian_nll(t + 1, torch.full((8, 3), -4.0), t) > gaussian_nll(t + 1, torch.zeros(8, 3), t)


def test_model_overfits_tiny_batch():
    torch.manual_seed(0)
    m = ResidualCNN(dropout=0.0)
    x, y = torch.randn(8, 6, 20), torch.randn(8, 3) * 0.1
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    first = None
    for _ in range(300):
        opt.zero_grad()
        loss = gaussian_nll(*m(x), y)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < first - 1.0


def test_set_norm_changes_output_scale():
    m = ResidualCNN()
    x = torch.randn(2, 6, 20)
    m.eval()
    a = m(x)[0]
    m.set_norm(torch.ones(6) * 5, torch.ones(6) * 2)
    assert not torch.allclose(a, m(x)[0])
