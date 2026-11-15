"""文档生命周期：``pending`` → ``ready`` → ``superseded`` / ``failed``。

字段本身在 0001 就有了（``documents.status`` 默认 ``ready``），这里补的是
**按状态检索**的索引与一条数据修正：

* 摄取改成「先准备、再发布」之后，``list_documents`` 只取 ``ready``；
  没有索引时这个过滤会退化成全表扫描。
* 历史遗留的重复同名文档（旧实现按内容哈希去重、同名不同内容会并存）
  在新语义下属于脏数据：保留最新的一份为 ``ready``，其余降级为 ``superseded``。
  它们已经出过的答案仍可凭 ``document_id`` 回取原件，所以只改状态、不删行。

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-15
"""

from __future__ import annotations

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS documents_kb_status_idx ON documents (kb_id, status)"
    )
    op.execute(
        """
        UPDATE documents AS d
        SET status = 'superseded'
        WHERE d.status = 'ready'
          AND EXISTS (
              SELECT 1 FROM documents AS newer
              WHERE newer.kb_id = d.kb_id
                AND newer.filename = d.filename
                AND newer.status = 'ready'
                AND (newer.created_at, newer.id) > (d.created_at, d.id)
          )
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS documents_kb_status_idx")
