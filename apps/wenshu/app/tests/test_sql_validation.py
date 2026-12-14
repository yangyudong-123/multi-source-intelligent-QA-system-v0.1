"""Schema Linking / SQL 校验单元测试（不依赖数据库）。"""
import sys
from pathlib import Path

WENSHU_ROOT = Path(__file__).resolve().parents[1]
if str(WENSHU_ROOT) not in sys.path:
    sys.path.insert(0, str(WENSHU_ROOT))

from app.services.sql_validation import extract_tables_from_sql, validate_sql_ast, validate_sql_semantic


TABLE_INFOS = [
    {
        "name": "fact_order",
        "role": "fact",
        "description": "订单事实表",
        "columns": [
            {"name": "order_amount", "type": "decimal", "role": "measure", "examples": [], "description": "", "alias": []},
            {"name": "region_id", "type": "varchar", "role": "foreign_key", "examples": [], "description": "", "alias": []},
        ],
    },
    {
        "name": "dim_region",
        "role": "dim",
        "description": "地区维度",
        "columns": [
            {"name": "province", "type": "varchar", "role": "dimension", "examples": [], "description": "", "alias": []},
        ],
    },
]


def test_extract_tables():
    sql = "SELECT province, SUM(order_amount) FROM fact_order o JOIN dim_region r ON o.region_id = r.region_id GROUP BY province"
    tables = extract_tables_from_sql(sql)
    assert "fact_order" in tables
    assert "dim_region" in tables


def test_ast_rejects_unauthorized_table():
    sql = "SELECT * FROM dim_customer"
    err = validate_sql_ast(sql, ["fact_order", "dim_region"])
    assert err is not None
    assert "[ast]" in err


def test_ast_rejects_write():
    sql = "DELETE FROM fact_order"
    err = validate_sql_ast(sql, ["fact_order"])
    assert err is not None


def test_semantic_rejects_wrong_table_for_metric():
    sql = "SELECT SUM(province) FROM dim_region"
    schema_linking = {
        "selected_tables": ["fact_order", "dim_region"],
        "excluded_tables": [{"table": "dim_region", "reason": "不能单独作为 GMV 数据源"}],
        "required_columns": ["fact_order.order_amount"],
    }
    metric_infos = [
        {"name": "GMV", "description": "", "relevant_columns": ["fact_order.order_amount"], "alias": ["销售额"]},
    ]
    err = validate_sql_semantic(
        sql=sql,
        query="各省份销售额是多少",
        table_infos=TABLE_INFOS,
        metric_infos=metric_infos,
        schema_linking=schema_linking,
    )
    assert err is not None
    assert "[semantic]" in err


def test_semantic_pass_with_correct_tables():
    sql = "SELECT province, SUM(order_amount) FROM fact_order o JOIN dim_region r ON o.region_id = r.region_id GROUP BY province"
    schema_linking = {"selected_tables": ["fact_order", "dim_region"], "excluded_tables": [], "required_columns": []}
    err = validate_sql_semantic(
        sql=sql,
        query="各省份销售额",
        table_infos=TABLE_INFOS,
        metric_infos=[{"name": "GMV", "description": "", "relevant_columns": ["fact_order.order_amount"], "alias": []}],
        schema_linking=schema_linking,
    )
    assert err is None


if __name__ == "__main__":
    test_extract_tables()
    test_ast_rejects_unauthorized_table()
    test_ast_rejects_write()
    test_semantic_rejects_wrong_table_for_metric()
    test_semantic_pass_with_correct_tables()
    print("All tests passed")