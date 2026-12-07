import numpy as np

from transcribe_fast import SR, AudioWindows


def chunks(total_s, step_s=0.5):
    n = int(total_s / step_s)
    for i in range(n):
        yield np.full(int(step_s * SR), i, dtype=np.float32)


def test_windows_cover_stream_and_detect_end():
    w = AudioWindows(chunks(25), t0=0.0)
    a, last = w.get(0.0, 10)
    assert len(a) == 10 * SR and not last
    a, last = w.get(7.5, 10)  # 末段被丢弃，从 7.5s 重取
    assert a[0] == 15 and len(a) == 10 * SR and not last
    a, last = w.get(17.5, 10)
    assert len(a) == int(7.5 * SR) and last


def test_windows_buffer_stays_bounded():
    w = AudioWindows(chunks(3600), t0=100.0)
    pos = 100.0
    peak = 0
    while True:
        a, last = w.get(pos, 60)
        peak = max(peak, len(w.buf))
        pos += len(a) / SR
        if last:
            break
    assert peak <= 61 * SR
    assert abs(pos - 3700) < 1


def test_window_that_ends_exactly_on_stream_end_is_last():
    w = AudioWindows(chunks(20), t0=0.0)
    a, last = w.get(0.0, 10)
    assert not last
    a, last = w.get(10.0, 10)
    assert len(a) == 10 * SR and last
