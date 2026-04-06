"""Generate training, test, and demo data for the property value regression model."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# Price per sqft by zip code (contrived but regionally realistic)
ZIP_CONFIG = {
    "10001": {"base_ppsf": 900, "city": "NYC"},
    "90210": {"base_ppsf": 800, "city": "Beverly Hills"},
    "98101": {"base_ppsf": 520, "city": "Seattle"},
    "97201": {"base_ppsf": 380, "city": "Portland"},
    "60601": {"base_ppsf": 340, "city": "Chicago"},
    "33101": {"base_ppsf": 420, "city": "Miami"},
    "30301": {"base_ppsf": 190, "city": "Atlanta"},
    "77001": {"base_ppsf": 155, "city": "Houston"},
    "85001": {"base_ppsf": 175, "city": "Phoenix"},
    "55401": {"base_ppsf": 215, "city": "Minneapolis"},
}

ZIPS = list(ZIP_CONFIG.keys())


def generate_price(zip_code, sqft, year_built):
    """Compute property value with realistic formula + noise."""
    ppsf = ZIP_CONFIG[zip_code]["base_ppsf"]
    # Newer homes get a modest premium (up to +20% for 2020 vs 1960)
    age_multiplier = 1.0 + 0.003 * max(0, year_built - 1960)
    # Very large homes get slight per-sqft discount (diminishing returns)
    size_multiplier = 1.0 - 0.00003 * max(0, sqft - 2000)
    base_price = ppsf * age_multiplier * size_multiplier * sqft
    noise = rng.normal(0, base_price * 0.07)
    return max(50_000, round(base_price + noise, -2))


def generate_dataset(n: int) -> pd.DataFrame:
    zip_codes = rng.choice(ZIPS, size=n)
    sqft = rng.integers(500, 4500, size=n)
    year_built = rng.integers(1950, 2024, size=n)
    prices = [
        generate_price(z, s, y)
        for z, s, y in zip(zip_codes, sqft, year_built)
    ]
    return pd.DataFrame(
        {
            "zip_code": zip_codes,
            "square_footage": sqft,
            "year_built": year_built,
            "price": prices,
        }
    )


def generate_demo() -> pd.DataFrame:
    """A small, hand-crafted demo set covering diverse cases."""
    rows = [
        ("10001", 850,  2015),
        ("90210", 3200, 1985),
        ("98101", 1400, 2005),
        ("60601", 1100, 1972),
        ("77001", 2200, 2000),
        ("33101", 1600, 2010),
        ("30301", 1800, 1998),
        ("85001", 2500, 2018),
        ("55401", 1300, 1965),
        ("97201", 950,  2020),
    ]
    data = [
        {
            "zip_code": z,
            "square_footage": s,
            "year_built": y,
        }
        for z, s, y in rows
    ]
    return pd.DataFrame(data)


if __name__ == "__main__":
    import os

    os.makedirs("data", exist_ok=True)

    train_df = generate_dataset(250)
    test_df = generate_dataset(60)
    demo_df = generate_demo()

    train_df.to_csv("data/training.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    demo_df.to_csv("data/demo.csv", index=False)

    print(f"training.csv : {len(train_df)} rows")
    print(f"test.csv     : {len(test_df)} rows")
    print(f"demo.csv     : {len(demo_df)} rows (no price column)")
    print("Data files written to data/")
