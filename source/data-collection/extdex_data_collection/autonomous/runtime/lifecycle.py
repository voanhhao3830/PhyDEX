"""Keep exit status and diagnostics intact with Kit's fast shutdown."""
def requested_exit_code(exit_code):
    """A PID-scoped request lets a drained worker restart inside its allocation."""
    import json
    import os
    from pathlib import Path
    runtime = os.environ.get('EXTDEX_KIT_RUNTIME')
    if runtime:
        request = Path(runtime)/'restart.json'
        if request.exists() and json.loads(request.read_text()).get('pid') == os.getpid():
            request.unlink()
            return 75
    return exit_code


def close_application(app, exit_code):
    import sys
    import omni.kit.app
    sys.stdout.flush()
    sys.stderr.flush()
    omni.kit.app.get_app().post_quit(requested_exit_code(exit_code))
    app.close()
