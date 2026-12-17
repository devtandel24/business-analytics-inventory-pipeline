-- Schema for the December 2026 portfolio rebuild.
-- The local rebuild loads synthetic records into SQLite.

CREATE TABLE IF NOT EXISTS inventory_records (
    record_date TEXT NOT NULL,
    store TEXT NOT NULL,
    sku TEXT NOT NULL,
    product_name TEXT,
    category TEXT,
    units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
    inventory_on_hand INTEGER NOT NULL CHECK (inventory_on_hand >= 0),
    reorder_point INTEGER NOT NULL CHECK (reorder_point >= 0),
    safety_stock INTEGER NOT NULL CHECK (safety_stock >= 0),
    lead_time_days INTEGER NOT NULL CHECK (lead_time_days > 0),
    unit_cost REAL NOT NULL CHECK (unit_cost >= 0),
    unit_price REAL NOT NULL CHECK (unit_price >= 0),
    revenue REAL NOT NULL CHECK (revenue >= 0),
    stockout_flag INTEGER NOT NULL CHECK (stockout_flag IN (0, 1)),
    PRIMARY KEY (record_date, store, sku)
);

CREATE INDEX IF NOT EXISTS idx_inventory_date ON inventory_records(record_date);
CREATE INDEX IF NOT EXISTS idx_inventory_sku ON inventory_records(sku);
CREATE INDEX IF NOT EXISTS idx_inventory_store ON inventory_records(store);
