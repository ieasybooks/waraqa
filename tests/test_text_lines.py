import numpy as np


def test_detector_coordinates_do_not_wrap_on_large_images():
    from waraqa.book.text_lines import boxes_from_map

    probability = np.zeros((64, 512), np.float32)
    probability[20:30, 430:500] = 1
    (box,) = boxes_from_map(probability, 40001, 5000)
    assert 32000 < box[:, 0].min() < box[:, 0].max() <= 40001
