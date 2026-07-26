"""ConversationHistory — sliding window of turns for multi-turn LLM context."""

from collections import deque

from echo.config import MAX_HISTORY_TURNS


class ConversationHistory:
    def __init__(self, max_turns=MAX_HISTORY_TURNS):
        self.max_turns = max_turns
        self._history = deque(maxlen=max_turns)

    def add_turn(self, user_msg, assistant_msg):
        self._history.append({"user": user_msg, "assistant": assistant_msg})

    def get_messages(self):
        messages = []
        for turn in self._history:
            messages.append({"role": "user", "content": turn["user"]})
            messages.append({"role": "assistant", "content": turn["assistant"]})
        return messages

    def clear(self):
        self._history.clear()

    def __len__(self):
        return len(self._history)
