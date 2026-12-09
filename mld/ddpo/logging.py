import os
import sys
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def default_log_path(save_dir, phase="train"):
    time_str = time.strftime("%Y-%m-%d-%H-%M-%S")
    return os.path.join(save_dir, f"log_{time_str}_{phase}.log")


@contextmanager
def tee_stdout_stderr(log_path):
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a", buffering=1) as log_file:
        tee_out = Tee(sys.stdout, log_file)
        tee_err = Tee(sys.stderr, log_file)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            print(f"Logging stdout/stderr to {log_path}")
            yield log_path
