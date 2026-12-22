"""Command line: fn-curation [FOLDER]"""

import argparse


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="fn-curation",
        description="Tag in-vivo ROIs with their ex-vivo cells.",
    )
    p.add_argument(
        "folder",
        nargs="?",
        default=".",
        help="session folder, or its parent if the session is in curation/",
    )
    p.add_argument(
        "--out", help="folder for the tags and drawn ROIs (default: session)"
    )
    p.add_argument(
        "--originals",
        help="folder with the original OME-TIFFs, if they were moved",
    )
    a = p.parse_args(argv)

    import napari

    from .session import Session
    from .window import Curator

    Curator(Session.find(a.folder), a.out, a.originals)
    napari.run()


if __name__ == "__main__":
    main()
