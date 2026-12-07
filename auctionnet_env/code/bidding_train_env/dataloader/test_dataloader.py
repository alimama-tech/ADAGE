# Adapted from AuctionNet's Apache-2.0-licensed evaluation data loader.
# Modified for ADAGE to add reduced-column loading and Parquet caching.
# See NOTICE for source and attribution details.

import os
import tempfile
import time
import logging
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

# Only the columns needed for evaluation
_REQUIRED_COLUMNS = [
    'deliveryPeriodIndex', 'advertiserNumber', 'advertiserCategoryIndex',
    'budget', 'CPAConstraint', 'timeStepIndex',
    'pValue', 'pValueSigma', 'leastWinningCost'
]


class TestDataLoader:
    def __init__(self, file_path="./data/log.csv"):
        self.file_path = os.fspath(file_path)
        self.parquet_cache_path = f"{self.file_path}.parquet"
        raw_data = self._load_data()
        self.keys, self.test_dict = self._build_preprocessed_dict(raw_data)
        del raw_data

    def _load_data(self):
        """Load data with Parquet cache for fast subsequent reads."""
        start_time = time.time()

        parquet_path = None
        if self.file_path.lower().endswith(".parquet"):
            parquet_path = self.file_path
        elif os.path.isfile(self.parquet_cache_path) and (
            not os.path.isfile(self.file_path)
            or os.path.getmtime(self.parquet_cache_path) >= os.path.getmtime(self.file_path)
        ):
            parquet_path = self.parquet_cache_path
        elif not os.path.isfile(self.file_path) and os.path.basename(self.file_path) == "period-x.csv":
            # Preserve the original cache-only layout used by the default configs.
            legacy_cache = os.path.join(os.path.dirname(self.file_path), "raw_data.parquet")
            if os.path.isfile(legacy_cache):
                parquet_path = legacy_cache

        if parquet_path:
            logger.info(f"Loading Parquet from {parquet_path} ...")
            dataframe = pd.read_parquet(parquet_path, columns=_REQUIRED_COLUMNS)
        else:
            logger.info(f"Reading CSV from {self.file_path} (first load, will cache as Parquet) ...")
            dataframe = pd.read_csv(self.file_path, usecols=_REQUIRED_COLUMNS)
            # Downcast float64 columns to float32 to reduce memory
            float_columns = dataframe.select_dtypes(include=['float64']).columns
            dataframe[float_columns] = dataframe[float_columns].astype(np.float32)
            # Publish only a complete cache when several budget jobs share a CSV.
            with tempfile.NamedTemporaryFile(
                dir=os.path.dirname(os.path.abspath(self.parquet_cache_path)),
                suffix=".parquet",
                delete=False,
            ) as cache:
                temp_path = cache.name
            try:
                dataframe.to_parquet(temp_path, index=False)
                os.replace(temp_path, self.parquet_cache_path)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
            logger.info(f"Parquet cache saved to {self.parquet_cache_path}")

        elapsed = time.time() - start_time
        logger.info(f"Data loaded: {len(dataframe)} rows in {elapsed:.1f}s")
        return dataframe

    def _build_preprocessed_dict(self, dataframe):
        """Pre-group and pre-aggregate all data to avoid repeated groupby in mock_data."""
        start_time = time.time()
        logger.info("Building preprocessed test data dict ...")

        dataframe = dataframe.sort_values('timeStepIndex')
        grouped = dataframe.groupby(['deliveryPeriodIndex', 'advertiserNumber'])

        data_dict = {}
        for key, group in grouped:
            budget = group['budget'].iloc[0]
            cpa = group['CPAConstraint'].iloc[0]
            category = group['advertiserCategoryIndex'].iloc[0]

            # Vectorized groupby: collect arrays per timeStep in one pass
            timestep_grouped = group.groupby('timeStepIndex', sort=True)
            pValues = [values.values for _, values in timestep_grouped['pValue']]
            pValueSigmas = [values.values for _, values in timestep_grouped['pValueSigma']]
            leastWinningCosts = [values.values for _, values in timestep_grouped['leastWinningCost']]

            data_dict[key] = {
                'num_timeStepIndex': len(pValues),
                'pValues': pValues,
                'pValueSigmas': pValueSigmas,
                'leastWinningCosts': leastWinningCosts,
                'budget': budget,
                'cpa': cpa,
                'category': category,
            }

        elapsed = time.time() - start_time
        logger.info(f"Preprocessed {len(data_dict)} advertiser groups in {elapsed:.1f}s")
        return list(data_dict.keys()), data_dict

    def mock_data(self, key):
        """Return pre-computed data for a given (deliveryPeriodIndex, advertiserNumber) key."""
        entry = self.test_dict[key]
        return (
            entry['num_timeStepIndex'],
            entry['pValues'],
            entry['pValueSigmas'],
            entry['leastWinningCosts'],
            entry['budget'],
            entry['cpa'],
            entry['category'],
        )
