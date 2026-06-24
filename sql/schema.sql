-- MotorLens schema
-- Mounted into the postgres container via docker-entrypoint-initdb.d,
-- so it runs automatically on first startup.

CREATE TABLE IF NOT EXISTS vehicles (
    id            SERIAL PRIMARY KEY,
    make          TEXT NOT NULL,
    model         TEXT NOT NULL,
    year          INT  NOT NULL CHECK (year BETWEEN 1900 AND 2100),
    fuel_type     TEXT NOT NULL,
    transmission  TEXT NOT NULL,
    UNIQUE (make, model, year, fuel_type, transmission)
);

CREATE TABLE IF NOT EXISTS listings (
    id            SERIAL PRIMARY KEY,
    vehicle_id    INT NOT NULL REFERENCES vehicles(id) ON DELETE CASCADE,
    mileage       INT NOT NULL CHECK (mileage >= 0),
    price         NUMERIC(10, 2) NOT NULL CHECK (price > 0),
    listing_date  DATE NOT NULL DEFAULT CURRENT_DATE
);

CREATE TABLE IF NOT EXISTS predictions (
    id               SERIAL PRIMARY KEY,
    vehicle_id       INT NOT NULL REFERENCES vehicles(id) ON DELETE CASCADE,
    mileage          INT NOT NULL CHECK (mileage >= 0),
    predicted_price  NUMERIC(10, 2) NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_listings_vehicle  ON listings(vehicle_id);
CREATE INDEX IF NOT EXISTS idx_listings_date     ON listings(listing_date);
CREATE INDEX IF NOT EXISTS idx_predictions_time  ON predictions(created_at DESC);
