#!/bin/sh
# 创建/更新「运行时受限角色」，密码与 Compose 里 app 使用的 DSN 同源（YOUJU_APP_PASSWORD）。
#
# 为什么不用 POSTGRES_USER（owner）跑应用：PostgreSQL 的 superuser 会**绕过**
# ROW LEVEL SECURITY，即使表上写了 FORCE 也没用（FORCE 只约束 owner）。所以：
#   * 迁移 / 建表：owner 角色（POSTGRES_USER）
#   * 应用读写：youju_app（非 superuser、NOBYPASSRLS），RLS 才真正生效
#
# 这个脚本是**幂等**的，也用于「已有数据卷」的角色升级：
#   docker compose exec -e YOUJU_APP_PASSWORD=*** postgres \
#     sh /docker-entrypoint-initdb.d/10-app-role.sh
# 官方 entrypoint 只在数据目录为空时自动执行它，已有卷必须手动跑一次。

set -eu

owner="${POSTGRES_USER:-youju}"
database="${POSTGRES_DB:-youju}"
app_password="${YOUJU_APP_PASSWORD:-${POSTGRES_PASSWORD:-youju}}"
# 单引号转义，避免密码里的 ' 破坏 SQL
escaped_password=$(printf '%s' "$app_password" | sed "s/'/''/g")

psql -v ON_ERROR_STOP=1 --username "$owner" --dbname "$database" <<EOSQL
DO \$\$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'youju_app') THEN
        CREATE ROLE youju_app LOGIN PASSWORD '${escaped_password}'
            NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
    ELSE
        ALTER ROLE youju_app WITH LOGIN PASSWORD '${escaped_password}'
            NOSUPERUSER NOBYPASSRLS;
    END IF;
END
\$\$;

-- 运行时要在 public 下建 chunks_<hash> 动态分表
GRANT USAGE, CREATE ON SCHEMA public TO youju_app;

-- 迁移新建的表/序列自动授权
ALTER DEFAULT PRIVILEGES FOR ROLE ${owner} IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON TABLES TO youju_app;
ALTER DEFAULT PRIVILEGES FOR ROLE ${owner} IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO youju_app;

-- 已存在的表也要补授权（升级场景）
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON ALL TABLES IN SCHEMA public TO youju_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO youju_app;
EOSQL

echo "app role ready: youju_app (RLS enforced, password from YOUJU_APP_PASSWORD)"
