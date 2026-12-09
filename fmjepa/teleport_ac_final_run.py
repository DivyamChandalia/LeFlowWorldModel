"""Entry point for fmjepa/teleport_ac_final.py. Nothing is imported at module level: the real-environment workers
(fmjepa/teleport_env.py) are started with the spawn method, which re-imports the main module in every worker, so this
file keeps them free of torch.
usage: teleport_ac_final_run.py RUN_DIR UPD [OUTDIR]"""
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import teleport_ac_final

    teleport_ac_final.main()
