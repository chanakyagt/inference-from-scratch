from enum import Enum


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"


ALLOWED_TRANSITIONS = {
    Status.WAITING: {Status.RUNNING},
    Status.RUNNING: {Status.PREEMPTED, Status.FINISHED},
    Status.PREEMPTED: {Status.RUNNING},
    Status.FINISHED: set(),
}


class Sequence:
    def __init__(self, seq_id, prompt, max_new_tokens, stop_tokens=()):
        self.seq_id = seq_id
        self.prompt = list(prompt)
        self.output = []
        self.max_new_tokens = max_new_tokens
        self.stop_tokens = set(stop_tokens)
        self.status = Status.WAITING

    @property
    def tokens(self):
        return self.prompt + self.output

    def transition(self, status):
        if status not in ALLOWED_TRANSITIONS[self.status]:
            raise ValueError(f"cannot move from {self.status.value} to {status.value}")
        self.status = status

    def append_token(self, token):
        self.output.append(token)
        if token in self.stop_tokens or len(self.output) >= self.max_new_tokens:
            self.transition(Status.FINISHED)
