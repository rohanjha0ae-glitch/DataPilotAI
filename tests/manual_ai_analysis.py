
import pandas as pd

from src.profiler import profile_dataset
from src.ai_engine import analyze_dataset

# Small synthetic test dataset
df = pd.DataFrame({
    "product": ["Laptop", "Mouse", "Keyboard", "Laptop"],
    "quantity": [2, 5, None, 3],
    "price": [50000, 500, 1500, 50000],
    "status": ["Delivered", "Pending", "Delivered", "Pending"]
})

profile = profile_dataset(df)

question = "Identify the data quality issues in this dataset."

answer = analyze_dataset(df, profile, question)

print("\nDATA PILOT AI ANALYSIS\n")
print(answer)
