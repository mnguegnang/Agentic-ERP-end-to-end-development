"""Contract numbers, types, amendments and passage sections.

Revision ID: e5b8c1a2d3f4
Revises: c3f1e2d4b5a6
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e5b8c1a2d3f4"
down_revision: str | None = "c3f1e2d4b5a6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_SCHEMA = "supply_chain"
_CONTRACT_TEXT = ("contract_number", "contract_type", "subject")
_PASSAGE_TEXT = ("section", "section_title", "embedded_sha256")


def upgrade() -> None:
    for name in _CONTRACT_TEXT:
        op.add_column("contracts", sa.Column(name, sa.Text(), nullable=True), schema=_SCHEMA)
    op.add_column("contracts", sa.Column("terminated_on", sa.Date()), schema=_SCHEMA)
    op.add_column(
        "contracts",
        sa.Column(
            "parent_contract_id",
            sa.Integer(),
            sa.ForeignKey(f"{_SCHEMA}.contracts.contract_id", name="fk_contracts_parent"),
        ),
        schema=_SCHEMA,
    )
    op.create_index(
        "uq_contracts_number", "contracts", ["contract_number"], unique=True, schema=_SCHEMA
    )
    for name in _PASSAGE_TEXT:
        op.add_column(
            "contract_embeddings", sa.Column(name, sa.Text(), nullable=True), schema=_SCHEMA
        )


def downgrade() -> None:
    for name in reversed(_PASSAGE_TEXT):
        op.drop_column("contract_embeddings", name, schema=_SCHEMA)
    op.drop_index("uq_contracts_number", table_name="contracts", schema=_SCHEMA)
    op.drop_column("contracts", "parent_contract_id", schema=_SCHEMA)
    op.drop_column("contracts", "terminated_on", schema=_SCHEMA)
    for name in reversed(_CONTRACT_TEXT):
        op.drop_column("contracts", name, schema=_SCHEMA)
