"""
Stock Data Fetcher
Downloads historical stock data from yfinance API with error handling and caching.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Union, List
import os
import time
import logging

logger = logging.getLogger(__name__)


class StockDataFetcher:
    """
    Fetches stock data from yfinance API with robust error handling.

    Features:
    - Automatic retries with exponential backoff
    - Data validation and quality checks
    - Local caching for faster retrieval
    - Batch downloading for multiple tickers
    """

    def __init__(self, cache_dir: str = "data/raw", max_retries: int = 3):
        """
        Initialize the data fetcher.

        Args:
            cache_dir: Directory to cache downloaded data
            max_retries: Maximum number of retry attempts for failed downloads
        """
        self.cache_dir = cache_dir
        self.max_retries = max_retries

        # Create cache directory if it doesn't exist
        os.makedirs(cache_dir, exist_ok=True)

        logger.info(f"StockDataFetcher initialized with cache_dir={cache_dir}")

    def fetch(
        self,
        ticker: str,
        start_date: Union[str, datetime] = None,
        end_date: Union[str, datetime] = None,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch historical stock data for a single ticker.

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL')
            start_date: Start date for data (default: 5 years ago)
            end_date: End date for data (default: today)
            use_cache: Whether to use cached data if available

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume, Adj Close

        Raises:
            ValueError: If ticker is invalid or data cannot be fetched
        """
        ticker = ticker.upper().strip()

        # Set default dates
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=5*365)  # 5 years ago

        # Convert to datetime if strings
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date)
        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date)

        logger.info(f"Fetching {ticker} from {start_date.date()} to {end_date.date()}")

        # Check cache
        cache_file = os.path.join(
            self.cache_dir,
            f"{ticker}_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.csv"
        )

        if use_cache and os.path.exists(cache_file):
            logger.info(f"Loading from cache: {cache_file}")
            try:
                df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                return df
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}. Fetching fresh data.")

        # Fetch data with retries
        for attempt in range(self.max_retries):
            try:
                stock = yf.Ticker(ticker)
                df = stock.history(start=start_date, end=end_date)

                if df.empty:
                    raise ValueError(f"No data found for ticker '{ticker}'. Check if it's valid.")

                # Validate data
                df = self._validate_and_clean(df, ticker)

                # Cache data
                if use_cache:
                    df.to_csv(cache_file)
                    logger.info(f"Cached data to {cache_file}")

                logger.info(f"Successfully fetched {len(df)} days of data for {ticker}")
                return df

            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to fetch data for {ticker} after {self.max_retries} attempts")
                    raise ValueError(f"Could not fetch data for ticker '{ticker}': {e}")

    def fetch_multiple(
        self,
        tickers: List[str],
        start_date: Union[str, datetime] = None,
        end_date: Union[str, datetime] = None,
        use_cache: bool = True
    ) -> dict:
        """
        Fetch historical data for multiple tickers.

        Args:
            tickers: List of ticker symbols
            start_date: Start date for data
            end_date: End date for data
            use_cache: Whether to use cached data

        Returns:
            Dictionary mapping ticker -> DataFrame
        """
        logger.info(f"Fetching data for {len(tickers)} tickers")

        results = {}
        for ticker in tickers:
            try:
                df = self.fetch(ticker, start_date, end_date, use_cache)
                results[ticker] = df
            except Exception as e:
                logger.error(f"Failed to fetch {ticker}: {e}")
                continue

        logger.info(f"Successfully fetched {len(results)} out of {len(tickers)} tickers")
        return results

    def fetch_recent(
        self,
        ticker: str,
        days: int = 60,
        use_cache: bool = False
    ) -> pd.DataFrame:
        """
        Fetch most recent N days of data.

        Args:
            ticker: Stock ticker symbol
            days: Number of recent days to fetch
            use_cache: Whether to use cache (default: False for fresh data)

        Returns:
            DataFrame with recent stock data
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days + 10)  # Extra days for safety

        df = self.fetch(ticker, start_date, end_date, use_cache=use_cache)
        return df.tail(days)

    def get_latest_price(self, ticker: str) -> float:
        """
        Get the most recent closing price for a stock.

        Args:
            ticker: Stock ticker symbol

        Returns:
            Latest closing price
        """
        df = self.fetch_recent(ticker, days=1, use_cache=False)
        return df['Close'].iloc[-1]

    def _validate_and_clean(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """
        Validate and clean the fetched data.

        Args:
            df: Raw DataFrame from yfinance
            ticker: Stock ticker for logging

        Returns:
            Cleaned DataFrame
        """
        initial_rows = len(df)

        # Check for required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns for {ticker}: {missing_cols}")

        # Remove rows with all NaN values
        df = df.dropna(how='all')

        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # Sort by date
        df = df.sort_index()

        # Remove duplicates
        df = df[~df.index.duplicated(keep='first')]

        # Forward fill small gaps (up to 5 days)
        df = df.ffill(limit=5)

        # Remove remaining NaN rows
        df = df.dropna()

        # Validate price logic: High >= Low, High >= Close, Low <= Close
        invalid_rows = (df['High'] < df['Low']) | (df['High'] < df['Close']) | (df['Low'] > df['Close'])
        if invalid_rows.any():
            logger.warning(f"Found {invalid_rows.sum()} rows with invalid price relationships. Removing.")
            df = df[~invalid_rows]

        # Remove extreme outliers (price changes > 50% in one day, likely errors)
        pct_change = df['Close'].pct_change().abs()
        outliers = pct_change > 0.5
        if outliers.any():
            logger.warning(f"Found {outliers.sum()} outlier rows (>50% price change). Removing.")
            df = df[~outliers]

        # Check if too much data was removed
        final_rows = len(df)
        removed_pct = (1 - final_rows / initial_rows) * 100
        if removed_pct > 10:
            logger.warning(f"Removed {removed_pct:.1f}% of data during cleaning")

        logger.info(f"Data validation complete. {final_rows} rows remaining.")
        return df

    def get_ticker_info(self, ticker: str) -> dict:
        """
        Get basic information about a stock ticker.

        Args:
            ticker: Stock ticker symbol

        Returns:
            Dictionary with ticker information
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            return {
                'ticker': ticker,
                'name': info.get('longName', 'N/A'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 0),
                'currency': info.get('currency', 'USD')
            }
        except Exception as e:
            logger.error(f"Failed to get info for {ticker}: {e}")
            return {'ticker': ticker, 'error': str(e)}

    def clear_cache(self, ticker: Optional[str] = None):
        """
        Clear cached data files.

        Args:
            ticker: Specific ticker to clear (None = clear all)
        """
        if ticker is None:
            # Clear all cache files
            for file in os.listdir(self.cache_dir):
                if file.endswith('.csv'):
                    os.remove(os.path.join(self.cache_dir, file))
            logger.info("Cleared all cached data")
        else:
            # Clear specific ticker
            ticker = ticker.upper()
            for file in os.listdir(self.cache_dir):
                if file.startswith(ticker) and file.endswith('.csv'):
                    os.remove(os.path.join(self.cache_dir, file))
            logger.info(f"Cleared cached data for {ticker}")


# Example usage
if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)

    # Create fetcher
    fetcher = StockDataFetcher()

    # Fetch data for Apple
    print("Fetching AAPL data...")
    data = fetcher.fetch('AAPL', start_date='2020-01-01')
    print(f"Fetched {len(data)} days of data")
    print(data.head())
    print(f"\nLatest price: ${fetcher.get_latest_price('AAPL'):.2f}")

    # Fetch multiple tickers
    print("\nFetching multiple tickers...")
    tickers = ['AAPL', 'GOOGL', 'MSFT']
    data_dict = fetcher.fetch_multiple(tickers, start_date='2023-01-01')
    for ticker, df in data_dict.items():
        print(f"{ticker}: {len(df)} days")
