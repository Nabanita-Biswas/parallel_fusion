class _DummyRun:
    def finish(self):
        return None


class _DummyWandb:
    def init(self, *args, **kwargs):
        return _DummyRun()

    def log(self, *args, **kwargs):
        return None


try:
    import wandb as _wandb
except ImportError:  # pragma: no cover
    wandb = _DummyWandb()
else:
    wandb = _wandb
