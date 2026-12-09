"""Entry point for fmjepa/teleport_view.py. Nothing is imported at module level: the episode renderer
(teleport_env.render_episode) is a spawned process, which re-imports the main module, so this file keeps it free of
torch / CUDA.
usage: teleport_view_run.py OUT"""
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import teleport_view

    teleport_view.main()
