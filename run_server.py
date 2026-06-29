"""Server launcher.

On Windows, uvicorn's default asyncio loop is a SelectorEventLoop, which does
NOT support asyncio subprocesses (yt-dlp / ffmpeg / ffprobe / TTS all run via
asyncio.create_subprocess_exec). That raises NotImplementedError at runtime.

We force the ProactorEventLoop policy at module top level (NOT inside the
__main__ guard) so that it also executes when uvicorn's --reload worker is
re-spawned via multiprocessing 'spawn' on Windows, which re-imports this module
before the event loop is created.
"""
import sys
import asyncio

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import uvicorn

if __name__ == "__main__":
    # IMPORTANT: reload=False. With --reload, uvicorn runs the app in a spawned
    # worker subprocess that creates its own SelectorEventLoop, so the Proactor
    # policy set above does NOT reach it and asyncio subprocesses crash with
    # NotImplementedError. Running in-process keeps the Proactor loop.
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8080,
        reload=False,
    )
