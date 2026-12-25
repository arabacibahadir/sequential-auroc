import duckdb
duckdb.sql("""copy (
with d as (select item_id, date_diff('day',start[:10]::date,DATE '2013-01-01')*48 as n,target from 'london.parquet'),
w as (select item_id,target[n+1:n+17520] as a from d where n>=0 and len(target)>=n+17520)
select item_id,a from w where list_count(a)=17520 and list_bool_and(list_transform(a,lambda x: isfinite(x))) order by item_id[2:]::int limit 300
) to 'london.tsv' (format csv, delimiter '\t', header false)""")
