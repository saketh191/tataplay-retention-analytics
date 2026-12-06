-- 1. Active and churned subscriber counts and rates
SELECT
    churned,
    COUNT(*) AS subscriber_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM subscribers), 2) AS pct
FROM subscribers
GROUP BY churned
ORDER BY churned;

-- 2. Successful recharge revenue and frequency by current plan
SELECT
    p.plan_name,
    p.monthly_price_inr,
    COUNT(r.recharge_id) AS successful_recharges,
    ROUND(COALESCE(SUM(r.amount_inr), 0), 2) AS total_revenue_inr
FROM plans AS p
LEFT JOIN recharges AS r
    ON p.plan_id = r.plan_id AND r.status = 'success'
GROUP BY p.plan_id, p.plan_name, p.monthly_price_inr
ORDER BY total_revenue_inr DESC;

-- 3. Subscribers with no successful recharge in the last 30 days of the data snapshot
SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months,
    MAX(r.recharge_date) AS last_recharge_date,
    ROUND(COALESCE(SUM(CASE WHEN r.status = 'success' THEN r.amount_inr ELSE 0 END), 0), 2)
        AS lifetime_successful_spend_inr
FROM subscribers AS s
LEFT JOIN recharges AS r ON s.subscriber_id = r.subscriber_id
GROUP BY s.subscriber_id, s.city, s.tenure_months
HAVING MAX(CASE WHEN r.status = 'success' THEN r.recharge_date END) IS NULL
    OR julianday('2026-03-31') - julianday(MAX(CASE WHEN r.status = 'success' THEN r.recharge_date END)) > 30
ORDER BY lifetime_successful_spend_inr DESC;
