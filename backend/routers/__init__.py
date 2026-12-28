"""HTTP routes.

Handlers are plain functions rather than coroutines, so FastAPI runs their heavy audio
work in threads and the server keeps responding.
"""
