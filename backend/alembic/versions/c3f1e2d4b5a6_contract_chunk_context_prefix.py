"""Add context_prefix to contract_embeddings (contextual retrieval).

Revision ID: c3f1e2d4b5a6
Revises: a7d94eba88dc
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c3f1e2d4b5a6"
down_revision: str | None = "a7d94eba88dc"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "contract_embeddings",
        sa.Column("context_prefix", sa.Text(), nullable=True),
        schema="supply_chain",
    )


def downgrade() -> None:
    op.drop_column("contract_embeddings", "context_prefix", schema="supply_chain")
