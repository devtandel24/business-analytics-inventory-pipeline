-- Analysis queries for the synthetic inventory rebuild.

-- 1. Daily total demand, the forecasting target
SELECT record_date, SUM(units_sold) AS daily_units, ROUND(SUM(revenue), 2) AS daily_revenue
FROM inventory_records
GROUP BY record_date
ORDER BY record_date;

-- 2. Demand and revenue by category
SELECT category,
       SUM(units_sold) AS units_sold,
       ROUND(SUM(revenue), 2) AS revenue,
       ROUND(AVG(inventory_on_hand), 1) AS avg_inventory_on_hand,
       SUM(stockout_flag) AS stockout_records
FROM inventory_records
GROUP BY category
ORDER BY revenue DESC;

-- 3. Top SKUs by units sold
SELECT sku, product_name, category,
       SUM(units_sold) AS units_sold,
       ROUND(SUM(revenue), 2) AS revenue
FROM inventory_records
GROUP BY sku, product_name, category
ORDER BY units_sold DESC
LIMIT 10;

-- 4. Store performance
SELECT store,
       SUM(units_sold) AS units_sold,
       ROUND(SUM(revenue), 2) AS revenue,
       SUM(stockout_flag) AS stockout_records
FROM inventory_records
GROUP BY store
ORDER BY revenue DESC;
