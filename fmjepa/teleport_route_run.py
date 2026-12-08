"""Entry point for fmjepa/teleport_route.py. Nothing is imported at module level: the start renderer
(teleport_env.render_starts) is a spawned process, which re-imports the main module, so this file keeps it free of torch.
usage: teleport_route_run.py OUT [--figs-only]"""
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import teleport_route

    teleport_route.main()
