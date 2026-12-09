"""The revisions page served at paper/main.pdf (the link to the paper is fixed in other places, so it now opens this page,
which links every revision). Revision 1 links to the original PDF at the commit that published it, so the link never
changes. Run from the repository root: python paper/revisions/make_revisions.py [PREVIEW.png]"""
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = "https://github.com/DivyamChandalia/LeFlowWorldModel"
REV1_URL = f"{REPO}/blob/8a418ef3416762de4951982067dd34b96440bf98/paper/main.pdf"
REV2_URL = f"{REPO}/blob/main/paper/revision2.pdf"  # main's latest build
TITLE = ["Training Self-Supervised Flow-Matching", "World Models with SIGReg"]
INK, MUTED, LINK, RULE = "#1F1E1C", "#5F5D58", "#1F5FBF", "#D9D6CF"

REVISIONS = [
    {"name": "Revision 1", "date": "30 November 2026", "url": REV1_URL, "link": "Open Revision 1 (PDF)",
     "path": "paper/revision1.pdf",
     "subtitle": "Collapse Modes, a Recipe, Branching, and Endpoint Optimism in Planning",
     "text": ["Initial ideation and small-scale testing. The idea: replace LeWorldModel's deterministic predictor with "
              "a conditional flow-matching predictor, trained jointly with the encoder under SIGReg. Tested at small "
              "scale (112 px, one 4 GB GPU): the failure modes of this combination and a training recipe that avoids "
              "them, first evidence of branching predictions on a stochastic teleport maze, and planning on Push-T."]},
    {"name": "Revision 2", "date": "December 2026", "url": REV2_URL, "link": "Open Revision 2 (PDF)",
     "path": "paper/revision2.pdf",
     "subtitle": "Failure Modes and Gains in a Stochastic Environment",
     "text": ["Scaling up: the same idea at LeWorldModel's scale, with its own data, training code and official "
              "checkpoint (one training seed per model).",
              "- Failure modes: global collapse, content-free latents and dimensional collapse; how to detect each, and "
              "how the SIGReg weight trades them off.",
              "- Deterministic task (Push-T): the flow models plan as well as LeWorldModel (82.8-83.4% against 83.4% "
              "success over 500 starts; no significant difference).",
              "- Stochastic task (teleport maze): the flow models predict the random outcome (96% of samples on a real "
              "exit, at near-true shares); LeWorldModel's prediction lands on none. Only the flow models foresee the "
              "sealed trap (53-56% of runs, true 51%) and choose the safer route.",
              "- Policies trained in imagination, after one round of fine-tuning on real experience: the flow models' "
              "policies succeed on 76-83% of 500 random start-goal pairs, against 62% for LeWorldModel's."]},
]


def main():
    W, Hh = 8.5, 11.0  # US letter, inches
    fig = plt.figure(figsize=(W, Hh))
    L, R = 0.9 / W, 1 - 0.9 / W  # margins (figure fraction)
    wrap = 92
    y = 1 - 0.95 / Hh

    def line(txt, dy, **kw):
        nonlocal y
        t = fig.text(L, y, txt, ha="left", va="top", **kw)
        y -= dy / Hh
        return t

    line("Preprint revisions", 0.42, fontsize=10, color=MUTED)
    for t in TITLE:
        line(t, 0.30, fontsize=15, color=INK, weight="bold")
    y -= 0.10 / Hh
    line("Divyam Chandalia", 0.30, fontsize=10.5, color=MUTED)
    # GitHub's PDF viewer does not follow links inside a PDF: say how to reach the revisions from there
    line("Viewing this on GitHub? Links inside a PDF do not open there: click \u201cpaper\u201d in the file path at the top of", 0.19,
         fontsize=9.2, color=INK)
    line("the GitHub page to open the folder, which lists both revisions with working links.", 0.30, fontsize=9.2, color=INK)
    fig.add_artist(plt.Line2D([L, R], [y, y], transform=fig.transFigure, color=RULE, lw=1.0))
    y -= 0.30 / Hh
    for rev in REVISIONS:
        line(f"{rev['name']}  ·  {rev['date']}", 0.30, fontsize=12.5, color=INK, weight="bold", url=rev["url"])
        line(rev["subtitle"], 0.28, fontsize=10.5, color=INK, style="italic")
        line(f"{rev['link']}  →   (in this repository: {rev['path']})", 0.32, fontsize=10.5, color=LINK, url=rev["url"])
        for para in rev["text"]:
            bullet = para.startswith("- ")
            body = para[2:] if bullet else para
            lines = textwrap.wrap(body, wrap - (3 if bullet else 0))
            for k, ln in enumerate(lines):
                prefix = ("•  " if k == 0 else "    ") if bullet else ""
                line(prefix + ln, 0.205, fontsize=9.6, color=INK)
            y -= 0.07 / Hh
        y -= 0.22 / Hh
        fig.add_artist(plt.Line2D([L, R], [y + 0.1 / Hh, y + 0.1 / Hh], transform=fig.transFigure, color=RULE, lw=0.8))
        y -= 0.12 / Hh
    line(f"Repository: {REPO}", 0.25, fontsize=9, color=LINK, url=REPO)
    out = Path("paper/main.pdf")
    fig.savefig(out)
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], dpi=110)
    print(f"wrote {out}" + (f" and {sys.argv[1]}" if len(sys.argv) > 1 else ""), flush=True)


if __name__ == "__main__":
    main()
