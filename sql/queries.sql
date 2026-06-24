-- MotorLens analytical queries (window functions + CTEs)
-- Run against the motorlens database after loading data:
--   docker compose exec db psql -U motorlens -d motorlens -f /sql/queries.sql

-- 1. Rank brands by average listing price
WITH brand_stats AS (
    SELECT
        v.make,
        AVG(l.price)      AS avg_price,
        COUNT(*)          AS n_listings
    FROM listings l
    JOIN vehicles v ON v.id = l.vehicle_id
    GROUP BY v.make
)
SELECT
    make,
    ROUND(avg_price, 2)                                AS avg_price,
    n_listings,
    RANK()       OVER (ORDER BY avg_price DESC)        AS price_rank,
    ROUND(PERCENT_RANK() OVER (ORDER BY avg_price), 3) AS price_percentile
FROM brand_stats
ORDER BY price_rank;


-- 2. Rolling 3-month average price per brand
WITH monthly AS (
    SELECT
        v.make,
        date_trunc('month', l.listing_date)::date AS month,
        AVG(l.price) AS avg_price
    FROM listings l
    JOIN vehicles v ON v.id = l.vehicle_id
    GROUP BY v.make, date_trunc('month', l.listing_date)
)
SELECT
    make,
    month,
    ROUND(avg_price, 2) AS monthly_avg,
    ROUND(AVG(avg_price) OVER (
        PARTITION BY make
        ORDER BY month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ), 2) AS rolling_3mo_avg
FROM monthly
ORDER BY make, month;


-- 3. Percent difference between listing price and predicted price
--    (latest prediction per vehicle, compared against its listings)
WITH latest_pred AS (
    SELECT DISTINCT ON (vehicle_id)
        vehicle_id,
        predicted_price,
        created_at
    FROM predictions
    ORDER BY vehicle_id, created_at DESC
)
SELECT
    v.make,
    v.model,
    v.year,
    l.price                          AS listing_price,
    p.predicted_price,
    ROUND(100.0 * (l.price - p.predicted_price) / p.predicted_price, 1)
        AS pct_over_predicted,
    CASE
        WHEN l.price < p.predicted_price * 0.9 THEN 'underpriced'
        WHEN l.price > p.predicted_price * 1.1 THEN 'overpriced'
        ELSE 'fair'
    END AS verdict
FROM listings l
JOIN vehicles v     ON v.id = l.vehicle_id
JOIN latest_pred p  ON p.vehicle_id = l.vehicle_id
ORDER BY ABS(l.price - p.predicted_price) DESC;
