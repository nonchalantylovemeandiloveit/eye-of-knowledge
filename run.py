"""
Eye of Knowledge - entry point.

    python run.py                 # intro, then a smooth fade into the desktop application
    python run.py --skip-intro    # application only
    python run.py --intro-only    # intro only
    python run.py --cli           # no GUI: run the whole analysis in the console
"""
import argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-intro", action="store_true", help="do not play the intro")
    ap.add_argument("--intro-only", action="store_true", help="play only the intro")
    ap.add_argument("--cli", action="store_true", help="console mode without the GUI")
    ap.add_argument("--data", default=None, help="path to student-mat.csv (console mode)")
    ap.add_argument("--out", default=None, help="output folder (console mode)")
    args = ap.parse_args()

    if args.intro_only:
        import intro
        intro.play_intro()
    elif args.cli:
        import analysis
        kwargs = {}
        if args.data:
            kwargs["data_path"] = args.data
        if args.out:
            kwargs["out_dir"] = args.out
        try:
            analysis.main(**kwargs)
        except RuntimeError as exc:
            raise SystemExit(str(exc))
    else:
        import gui
        gui.main(show_intro=not args.skip_intro)
