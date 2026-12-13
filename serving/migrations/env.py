"""Alembic environment: uses DATABASE_URL via serving.app.config."""
from alembic import context
from sqlalchemy import create_engine

from serving.app.config import settings
from serving.app.db import Base

with create_engine(settings.database_url).connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
