from voicepipe.recording.vad_recorder import VadEndpointStateMachine, VadParams


def test_state_machine_requires_speech_start():
    sm = VadEndpointStateMachine(VadParams(silence_to_stop_ms=300, extra_wait_ms=0, dont_interrupt=False))
    # 20 frames silence should not stop because speech not started
    for _ in range(20):
        should_stop, started_now = sm.step(False)
        assert should_stop is False
        assert started_now is False


def test_state_machine_stops_after_silence():
    sm = VadEndpointStateMachine(VadParams(silence_to_stop_ms=300, extra_wait_ms=0, dont_interrupt=False))
    # speech start: 6 voiced frames
    for i in range(6):
        should_stop, started_now = sm.step(True)
        assert should_stop is False
        if i == 5:
            assert started_now is True
    # then 10 silent frames; threshold=ceil(300/30)=10
    for i in range(10):
        should_stop, _ = sm.step(False)
        if i < 9:
            assert should_stop is False
        else:
            assert should_stop is True


def test_state_machine_dont_interrupt_grace_cancels_on_voice():
    sm = VadEndpointStateMachine(VadParams(silence_to_stop_ms=300, extra_wait_ms=300, dont_interrupt=True))
    for _ in range(6):
        sm.step(True)
    # reach stop candidate: 10 silent frames
    for _ in range(10):
        should_stop, _ = sm.step(False)
        assert should_stop is False
    # grace period 10 frames; voice appears, cancels
    should_stop, _ = sm.step(True)
    assert should_stop is False
    # now another long silence should stop (after grace period completes)
    for _ in range(10):
        should_stop, _ = sm.step(False)
        assert should_stop is False
    # grace frames (10) with no voice -> stop
    for i in range(10):
        should_stop, _ = sm.step(False)
        if i < 9:
            assert should_stop is False
        else:
            assert should_stop is True
