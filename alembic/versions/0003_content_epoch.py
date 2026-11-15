"""缓存失效依据：``knowledge_bases.content_epoch``。

为什么不是「按索引版本号做缓存键」：增量导入（同模型、同维度）**不会**产生新的索引版本，
只是一次局部 upsert。只按版本号做键，第二次导入之后旧答案仍会命中——「原件可回查」
于是退化成「回查到一份已经不存在的事实」。每次块写入自增一个代数最省事，
也不需要给 `documents` 加触发器。

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-15
"""

from __future__ import annotations

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE knowledge_bases "
        "ADD COLUMN IF NOT EXISTS content_epoch bigint NOT NULL DEFAULT 0"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE knowledge_bases DROP COLUMN IF EXISTS content_epoch")
