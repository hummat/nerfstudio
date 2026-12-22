import torch

from nerfstudio.model_components.lib_ppisp import PPISP


def test_recovers_exposures_around_the_average_photo():
    """Photos of one scene at known exposures and one warm photo: training finds the exposures and leaves the plain
    scene at the average exposure, which is what gets exported."""
    generator = torch.Generator().manual_seed(0)
    scene = 0.05 + 0.5 * torch.rand(12, 16, 3, generator=generator)
    stops = torch.tensor([-0.5, 0.1, 0.6, 0.1])  # mean 0.075, so the average photo is not one of them
    warmth = torch.tensor([1.1, 1.0, 0.9])
    photos = [scene * 2.0**s for s in stops]
    photos[3] = photos[3] * warmth

    ppisp = PPISP(len(photos))
    assert torch.allclose(ppisp(scene, 2), scene, atol=1e-4)

    ppisp.exposure.data += 0.5  # half a stop off for all photos alike, which only the regularisation can undo
    learned = torch.nn.Parameter(torch.full_like(scene, 0.5))
    optimizer = torch.optim.Adam([{"params": [learned], "lr": 0.01}, {"params": ppisp.parameters()}], lr=0.002)
    for step in range(1200):
        i = step % len(photos)
        optimizer.zero_grad()
        (torch.abs(ppisp(learned, i) - photos[i]).mean() + ppisp.regularization_loss()).backward()
        optimizer.step()

    for i, photo in enumerate(photos):
        assert torch.abs(ppisp(learned, i) - photo).mean() < 0.01
    average = scene * 2.0 ** stops.mean()
    gain = (learned / average).log2().mean()
    assert abs(gain) < 0.1
    # The response curve is learned too, so the stops are compared by what they do to a grey.
    grey = torch.full((12, 16, 3), 0.3)
    found = torch.stack([(ppisp(grey, i) / grey).mean().log2() for i in range(3)])
    assert torch.allclose(found, stops[:3] - stops.mean(), atol=0.1)
