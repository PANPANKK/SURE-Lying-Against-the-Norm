from sure.extract import dense_windows


def test_dense_windows_include_last_window() -> None:
    assert dense_windows(10, clip_length=8, window_stride=4) == [
        list(range(0, 8)),
        list(range(2, 10)),
    ]


def test_dense_windows_pad_short_video_by_repetition() -> None:
    windows = dense_windows(3, clip_length=8, window_stride=4)
    assert len(windows) == 1
    assert len(windows[0]) == 8
    assert windows[0][0] == 0
    assert windows[0][-1] == 2
