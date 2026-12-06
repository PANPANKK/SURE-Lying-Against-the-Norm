import torch

from sure.model import SparseEvidenceExpert


def test_expert_shapes_and_sparse_selection() -> None:
    model = SparseEvidenceExpert(16, 8, 0.0, sparse_ratio=0.25)
    features = torch.randn(2, 8, 16)
    mask = torch.tensor(
        [[True] * 8, [True] * 5 + [False] * 3],
        dtype=torch.bool,
    )
    output = model(features, mask)
    assert output["video_logits"].shape == (2,)
    assert output["selected_mask"][0].sum().item() == 2
    assert output["selected_mask"][1].sum().item() == 2

