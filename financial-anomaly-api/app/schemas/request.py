from pydantic import BaseModel
from typing import List

class TransactionRequest(BaseModel):
    amount: float
    amount_zscore: float
    txn_per_hour: float
    merchant_usage: float
    category_usage: float
    device_changed: int
    location_changed: int
