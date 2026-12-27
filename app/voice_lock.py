"""Learns the caller's voice during a call and tells it apart from other people. Kept in memory only."""
import numpy as np


class VoiceLock:
    """Thresholds were chosen on 40 Bengali speakers in noise and checked on 40 others (tests/voice_lock.py).

    Losing the caller is worse than letting a stranger through. So a voice is only rejected when it is
    clearly different, and one that keeps talking to a silent assistant is accepted beside the first:
    the first voice heard may have been somebody else's.
    """

    ENROLL_SECS = 8.0
    INSIST = 2  # rejected sentences in a row, in one voice, before it is accepted too
    MAX_VOICES = 2

    def __init__(self):
        self._voices: list[tuple[np.ndarray, float]] = []  # sum of descriptions weighted by seconds, seconds
        self._rejected: list[np.ndarray] = []

    @property
    def locked(self) -> bool:
        return bool(self._voices)

    def _scores(self, voice) -> list[float]:
        v = np.asarray(voice, np.float32)
        return [float(p @ v / np.linalg.norm(p)) for p, _ in self._voices]

    def score(self, voice: list[float]) -> float:
        return max(self._scores(voice))

    @staticmethod
    def _limit(secs: float) -> float:
        if secs < 1.0:
            return -1.0  # too short to tell voices apart, and it may be "stop"
        return 0.20 if secs < 1.5 else 0.25

    def matches(self, voice: list[float] | None, secs: float) -> bool:
        """Whether this could be the caller. True until a voice has been learnt."""
        return voice is None or not self.locked or self.score(voice) >= self._limit(secs)

    def sure(self, voice: list[float] | None) -> bool:
        """Stricter check for speech that is still going on, where waiting for more of it costs little."""
        return not self.locked or (voice is not None and self.score(voice) >= 0.25)

    def hear(self, voice: list[float] | None, secs: float, assistant_silent: bool) -> bool:
        """Checks a finished sound and learns from it. Returns whether to listen to it."""
        if voice is None:
            return True
        v = np.asarray(voice, np.float32)
        # Learn only from longer sounds, and never while the assistant's own voice may leak in.
        learn = assistant_silent and secs >= 1.0
        if not self.locked:
            if learn:
                self._voices.append((v * secs, secs))
            return True
        if self.matches(voice, secs):
            scores = self._scores(voice)
            i = int(np.argmax(scores))
            total, heard = self._voices[i]
            if learn and heard < self.ENROLL_SECS and scores[i] >= 0.35:
                self._voices[i] = (total + v * secs, heard + secs)
            if secs >= 1.0:
                self._rejected.clear()
            return True
        if assistant_silent:
            self._rejected = [r for r in self._rejected if float(r @ v) >= 0.3] + [v]
            if len(self._rejected) >= self.INSIST:
                self._voices = self._voices[-(self.MAX_VOICES - 1):] + [(sum(self._rejected), secs)]
                self._rejected = []
                return True
        return False
