from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app.agent.stream import recover_viewing_tasks, stop_approval_verification
from app.api import (
    agent,
    documents,
    listings,
    memories,
    skills,
    system,
    viewings,
    workspaces,
)
from app.db import get_database_settings, sqlite_database_path
from app.init_db import initialize_database


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_database_settings()
    if settings.backend == "sqlite":
        if settings.auto_init:
            await run_in_threadpool(initialize_database)
        if sqlite_database_path(settings).is_file():
            await run_in_threadpool(recover_viewing_tasks)
    else:
        await run_in_threadpool(recover_viewing_tasks)
    try:
        yield
    finally:
        stop_approval_verification()


app = FastAPI(title="租房 Agent", lifespan=lifespan)
app.add_middleware(system.SystemNoStoreMiddleware)
app.include_router(listings.router)
app.include_router(viewings.router)
app.include_router(agent.router)
app.include_router(workspaces.router)
app.include_router(documents.router)
app.include_router(memories.router)
app.include_router(skills.router)
app.include_router(system.router)
