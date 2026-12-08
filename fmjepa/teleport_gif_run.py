"""Entry point for fmjepa/teleport_gif.py. Nothing is imported at module level: the start-frame renderer
(teleport_env.render_starts) is a spawned process, which re-imports the main module, so this file keeps it free of
torch / CUDA.
usage: teleport_gif_run.py OUT"""
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import teleport_gif

    teleport_gif.main()
