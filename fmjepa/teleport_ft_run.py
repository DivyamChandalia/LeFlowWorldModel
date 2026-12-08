"""Entry point for fmjepa/teleport_ft.py. Nothing is imported at module level: the collection workers and the start
renderer (fmjepa/teleport_env.py) are spawned processes, which re-import the main module, so this file keeps them free
of torch / CUDA.
usage: teleport_ft_run.py collect OUT | finetune OUT A|B | gate OUT | report OUT RUN_DIR"""
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import teleport_ft

    teleport_ft.main()
