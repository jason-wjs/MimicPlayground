"""Research-only variant of nabla_train.py for measuring first-set device retention."""

import subprocess


class ProbeBinding:
    """Let the one-shot reset probe view the active tables without pinning them during training."""

    _probe_pending = True

    def bind(self, tables):
        if (
            self._probe_pending
            and len(tables) == len(self.TABLES)
            and all(tables[k] is getattr(self, k) for k in self.TABLES)
        ):
            self._probe_pending = False
            return self
        return super().bind(tables)


def main():
    # This depends on the lifetime of e_b in the pinned train.main. At that
    # revision it is read only during initialization, before any exchange.
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if commit != "bfbb2a6773b4776c17402a34a93ec7589d9c7c18":
        raise ValueError("Use the pinned NablaMimic checkout from tools/upstreams.sh")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)

    from nabla_train import main as run
    from nablamimic import train

    class ProbeEnv(ProbeBinding, train.TrackingEnv):
        pass

    original = train.TrackingEnv
    try:
        train.TrackingEnv = ProbeEnv
        run()
    finally:
        train.TrackingEnv = original


if __name__ == "__main__":
    main()
