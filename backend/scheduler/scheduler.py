"""
scheduler.py
Runs the ingestion pipeline automatically on a nightly schedule.
Start this alongside your FastAPI server.
"""

import os
from dotenv import load_dotenv
load_dotenv()

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from backend.ingestion.pipeline import run_ingestion


def start_scheduler():
    hour = int(os.getenv("REINDEX_HOUR", 2))
    minute = int(os.getenv("REINDEX_MINUTE", 0))

    scheduler = BackgroundScheduler()
    scheduler.add_job(
        func=run_ingestion,
        trigger=CronTrigger(hour=hour, minute=minute),
        id="nightly_reindex",
        name="Nightly RAG re-index",
        replace_existing=True,
    )
    scheduler.start()
    print(f"[Scheduler] Nightly re-index scheduled at {hour:02d}:{minute:02d} daily.")
    return scheduler
